"""Run the paired five-view transfer panel with a 210-second occupied deadline."""

import argparse
from collections import Counter
from pathlib import Path
import random
import subprocess
import time
from unittest.mock import patch

import numpy as np

import run_tco_fixed_camera_local as gpu
import run_tco_frontier_confirmation as confirmation
import run_tco_ten_fresh_fixed as historical
import score_tco_fixed_camera as scoring
from run_tco_final_ln_local import utc
from tco_final_ln_protocol import ROOT, read, seal, sha
from weekly_pod_guard import read_quota

STUDY = "tco_ten_transfer_210_v1"
DEADLINE = 210
TEARDOWN_RESERVE = 30
SEED = 7
ARMS = ("Full10", "PackedStorage10")
SCRIPT = Path(__file__).resolve()
RUNTIME_SOURCE = historical.REGISTER


def paths(cohort):
    study = f"{STUDY}_{cohort}"
    return (study, ROOT / "manifests" / f"{study}.json",
            ROOT / "reports" / study, ROOT / "results" / study)


def register(args, manifest):
    if args.rooms is None or args.packets is None:
        raise ValueError("Registration needs --rooms and --packets")
    rooms = read(args.rooms)
    if isinstance(rooms, dict):
        rooms = rooms["rooms"]
    if len(rooms) != 5 or len({room.get("site_group", room["room"]) for room in rooms}) != 5:
        raise ValueError("Expected exactly five distinct site groups per dataset")
    if len({room["dataset"] for room in rooms}) != 1:
        raise ValueError("The panel must use a single dataset")
    jobs = []
    for index, room in enumerate(rooms):
        for arm in ARMS if index % 2 == 0 else ARMS[::-1]:
            jobs.append(dict(room, id=f'transfer_{room["slug"]}_{SEED}_{arm}', cohort=args.cohort,
                             phase="transfer", batch="fresh", profile="clean", arm=arm,
                             seed=SEED, steps=10))
    historical_registration = read(RUNTIME_SOURCE)
    pins = dict(historical_registration["pins"])
    for file in (SCRIPT, RUNTIME_SOURCE):
        pins[file.relative_to(ROOT).as_posix()] = sha(file)
    record = dict(study=paths(args.cohort)[0], jobs=jobs, runtime=historical_registration["runtime"],
                  pins=pins, packets=args.packets.resolve().as_posix(), rooms_sha256=sha(args.rooms),
                  evaluation=dict(watchdog_seconds=DEADLINE, max_attempts=1, retry_statuses=[]),
                  readout="Supplied calibration with each arm's final depth scale. Report native separately.",
                  order="Original frozen room order, seed 7 for both arms, alternating arm order.",
                  reservation_seconds=TEARDOWN_RESERVE, rental_compute_usd=0)
    verify_packets(record)
    seal(manifest, record)


def verify_packets(record):
    for job in record["jobs"][::2]:
        for role, signature in (("model", "input_file_sha256"), ("reference", "reference_file_sha256")):
            path = Path(record["packets"]) / role / f'{job["slug"]}.npz'
            if sha(path) != job[signature]:
                raise ValueError(f"Registered packet changed: {path}")
            with np.load(path, allow_pickle=False) as packet:
                if role == "model":
                    if set(packet.files) != {"images", "extrs", "intrs"}:
                        raise ValueError(f"Model must receive only images and calibration: {path}")
                    if packet["images"].shape != (5, 3, *job["raster"]):
                        raise ValueError(f"Expected registered five-view raster: {path}")


def bounded_launch(job, record):
    original_output, original_run = subprocess.check_output, subprocess.run
    started = time.monotonic()
    attached = False

    def check_output(argv, *args, **kwargs):
        if not attached and list(argv[:len(gpu.DOCKER)]) == gpu.DOCKER and "create" in argv:
            available = max(0.001, DEADLINE - TEARDOWN_RESERVE - (time.monotonic() - started))
            kwargs["timeout"] = min(kwargs.get("timeout", available), available)
        return original_output(argv, *args, **kwargs)

    def run(argv, *args, **kwargs):
        nonlocal attached
        if list(argv[:len(gpu.DOCKER) + 2]) == gpu.DOCKER + ["start", "--attach"]:
            available = DEADLINE - TEARDOWN_RESERVE - (time.monotonic() - started)
            if available <= 0:
                raise subprocess.TimeoutExpired(argv, DEADLINE)
            attached = True
            kwargs['timeout'] = available
        return original_run(argv, *args, **kwargs)

    worker = ROOT / confirmation.WORKERS[job["arm"]]
    with patch.object(subprocess, "check_output", check_output), patch.object(subprocess, "run", run):
        with patch.object(gpu, "WORKER", worker):
            status = gpu.launch(job, record)
    occupied = time.monotonic() - started
    directory = gpu.attempts(job)[-1]
    seal(directory / "occupied.json", dict(id=job["id"], status=status, deadline_seconds=DEADLINE,
         occupied_seconds=occupied, delivered=status == "completed" and occupied <= DEADLINE))
    return status


def run_panel(record, limit):
    verify_packets(record)
    with confirmation.host_lock():
        runtime = gpu.verify_runtime(record)
        for job in record["jobs"]:
            if limit == 0 or (gpu.PRIVATE / "PAUSE").exists():
                break
            if gpu.terminal_rows(job):
                continue
            quota = read_quota()
            if quota["remaining_percent"] <= 1:
                break
            state = confirmation.observe_quiet()
            seal(gpu.PRIVATE / "quiet" / f'{job["id"]}.json',
                 dict(state=state, quota=quota, checkpoint=runtime["checkpoint_sha256"], utc=utc()))
            status = bounded_launch(job, record)
            if status not in ("completed", "oom", "timeout"):
                raise RuntimeError(f"Unexpected GPU run failure for {job['id']}: {status}")
            limit -= 1


def model_rows(record, require_finished=False):
    rows = []
    for job in record["jobs"]:
        candidates = gpu.attempts(job)
        if not candidates or not (candidates[-1] / "occupied.json").is_file():
            if require_finished:
                raise ValueError(f"Prediction seal requires the complete predeclared panel: {job['id']}")
            rows.append(dict(job, status="active" if candidates else "pending"))
            continue
        (directory, terminal), = gpu.terminal_rows(job)
        occupied = read(directory / "occupied.json")
        status = terminal["status"] if terminal["status"] != "completed" or occupied["delivered"] else "late"
        row = dict(job, status=status, occupied_seconds=occupied["occupied_seconds"],
                   terminal_sha256=sha(directory / "terminal.json"),
                   occupied_sha256=sha(directory / "occupied.json"),
                   attempt_path=directory.relative_to(gpu.PRIVATE / "cases").as_posix())
        if status == "completed":
            receipt = confirmation.validate_case(job, directory, terminal)
            for key in ("cold_seconds", "scene_seconds", "supplied_scene_seconds", "peak_allocated",
                        "peak_reserved", "supplied_peak_allocated", "supplied_peak_reserved",
                        "allocation_retries", "oom_count", "view_permutations", "completed_adam_updates",
                        "predictions_sha256", "readouts_sha256"):
                row[key] = receipt[key]
            row["receipt_sha256"] = terminal["complete_sha256"]
        rows.append(row)
    return rows


def score(record, public):
    rows = model_rows(record, require_finished=True)
    for first, second in zip(rows[::2], rows[1::2]):
        if first["status"] == second["status"] == "completed":
            if first["view_permutations"] != second["view_permutations"]:
                raise ValueError(f"Divergent view schedule in {first['room']}")
    model_seal = public / "model_predictions.json"
    seal(model_seal, dict(registration_sha256=sha(gpu.MANIFEST), rows=rows))
    tasks = [dict(job=job, path=row["attempt_path"], receipt_sha256=row["receipt_sha256"])
             for job, row in zip(record["jobs"], rows) if row["status"] == "completed"]
    if tasks:
        with patch.multiple(scoring, PRIVATE=gpu.PRIVATE, PUBLIC=public,
                            STUDY=gpu.STUDY, PREP=gpu.FRESH_PREP, FRESH_PREP=gpu.FRESH_PREP):
            scoring.launch(tasks, False)
    for row in rows:
        if row["status"] != "completed":
            continue
        scored = read(gpu.PRIVATE / "scores" / "first" / (row["id"] + ".json"))
        if scored["receipt_sha256"] != row["receipt_sha256"]:
            raise ValueError(f"Geometry linked to a different model receipt: {row['id']}")
        row["geometry"] = {result["readout"]: {k: result[k] for k in
                           ("accuracy_mm", "completeness_mm", "valid_points", "protocol")}
                           for result in scored["rows"] if result["readout"] in ("native", "supplied")}
    seal(public / "rows.json", dict(predictions_manifest_sha256=sha(model_seal), rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run", "status", "score"))
    parser.add_argument("cohort", choices=("7scenes", "eth3d"))
    parser.add_argument("--rooms", type=Path)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    study, manifest, private, public = paths(args.cohort)
    if args.action == "register":
        register(args, manifest)
        return
    record = read(manifest)
    with patch.multiple(gpu, STUDY=study, MANIFEST=manifest, PRIVATE=private,
                        FRESH_PREP=Path(record["packets"])):
        if args.action == "run":
            run_panel(record, args.limit)
        elif args.action == "score":
            score(record, public)
        else:
            rows = model_rows(record)
            print(dict(Counter(row["status"] for row in rows)))
            for row in rows:
                print(row["room"], row["arm"], row["status"], row.get("occupied_seconds"))


if __name__ == "__main__":
    main()

