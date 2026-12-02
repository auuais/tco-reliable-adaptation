"""Register, execute, escrow and score the fresh effective LoRA averaging panel."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import run_tco_ten_transfer_210 as transfer
import run_tco_frontier_confirmation as confirmation
import run_tco_fixed_camera_local as gpu
import score_tco_fixed_camera as scoring
from tco_final_ln_protocol import ROOT, read, seal, sha

STUDY = "tco_five_view_avg_lora_v1"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = ROOT / "reports" / STUDY
REGISTER = ROOT / "manifests" / (STUDY + ".json")
INTAKE = PUBLIC / "fresh_packets.json"
PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
PREDICTIONS = PUBLIC / "model_predictions.json"
PACKED = "PackedStorage10"
WORKERS = {
    "control": confirmation.WORKERS[PACKED],
    "average": "scripts/run_tco_packed_effective_average_model.py",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def jobs_for(rooms):
    groups = {name: [r for r in rooms if r["dataset"] == name]
              for name in ("arkitscenes", "hypersim")}
    require(len(rooms) == 4 and all(len(values) == 2 for values in groups.values()),
            "Expected two independent sites per dataset")
    ordered_sites = [room for pair in zip(*groups.values()) for room in pair]
    require(len({(room["dataset"], room["site_group"]) for room in rooms}) == 4,
            "Expected four distinct publisher site groups")
    jobs = []
    for repeat in (1, 2):
        for seed_index, seed in enumerate((7, 77)):
            for site_index, room in enumerate(ordered_sites):
                arms = tuple(WORKERS)
                if (repeat + seed_index + site_index) % 2 == 0:
                    arms = arms[::-1]
                for method in arms:
                    job = dict(room, id=f'avg_{room["slug"]}_{seed}_r{repeat}_{method}',
                               cohort=room["dataset"], phase="average", batch="fresh",
                               profile="clean", seed=seed, repeat=repeat, method=method,
                               arm=PACKED, steps=10)
                    if method == "average":
                        job["effective_lora_average"] = True
                    jobs.append(job)
    return jobs


def register():
    require(not REGISTER.exists() and not PREDICTIONS.exists() and not (PRIVATE / "cases").exists(),
            "Registration must precede all outcomes")
    historical = read(transfer.RUNTIME_SOURCE)
    files = [
        Path(__file__).resolve(), Path(transfer.__file__), transfer.RUNTIME_SOURCE,
        PUBLIC / "protocol.md", ROOT / "scripts/report_tco_five_view_avg_lora.py",
        INTAKE, *(ROOT / worker for worker in WORKERS.values()),
    ]
    pins = {**historical["pins"], **{f.relative_to(ROOT).as_posix(): sha(f) for f in files}}
    record = dict(study=STUDY, registered_utc=datetime.now(timezone.utc).isoformat(),
                  jobs=jobs_for(read(INTAKE)["rooms"]), packets=PREP.as_posix(), workers=WORKERS,
                  runtime=historical["runtime"], pins=pins,
                  evaluation=dict(watchdog_seconds=210, max_attempts=1, retry_statuses=[]),
                  rental_compute_usd=0)
    transfer.verify_packets(record)
    seal(REGISTER, record)
    print("Registered 32 RTX 3080 attempts", sha(REGISTER), flush=True)


def verify(record):
    require(record["jobs"] == jobs_for(read(INTAKE)["rooms"]) and record["workers"] == WORKERS
            and record["evaluation"] == dict(watchdog_seconds=210, max_attempts=1, retry_statuses=[]),
            "Registered job roster or policy changed")
    transfer.verify_packets(record)
    return gpu.verify_runtime(record)


def run(record):
    require(not PREDICTIONS.exists(), "Prediction escrow is already sealed")
    with confirmation.host_lock():
        runtime = verify(record)
        for job in record["jobs"]:
            if (PRIVATE / "PAUSE").exists():
                break
            if gpu.terminal_rows(job):
                continue
            worker = WORKERS[job["method"]]
            state = confirmation.observe_quiet()
            seal(PRIVATE / "quiet" / (job["id"] + ".json"),
                 dict(state=state, registration_sha256=sha(REGISTER),
                      checkpoint_sha256=runtime["checkpoint_sha256"], worker_sha256=sha(ROOT / worker)))
            with patch.dict(confirmation.WORKERS, {PACKED: worker}):
                result = transfer.bounded_launch(job, record)
            if result not in ("completed", "timeout", "oom"):
                raise RuntimeError(f"Unexpected attempt failure {result} for {job['id']}")


def escrow(record):
    rows = transfer.model_rows(record, require_finished=True)
    schedules = {}
    for row in rows:
        attempt = PRIVATE / "cases" / row["attempt_path"]
        start = read(attempt / "start.json")
        worker = WORKERS[row["method"]]
        require(start["registration_sha256"] == sha(REGISTER) and start["worker_sha256"] == sha(ROOT / worker),
                f"Changed launch provenance for {row['id']}")
        row["start_sha256"] = sha(attempt / "start.json")
        row["quiet_sha256"] = sha(PRIVATE / "quiet" / (row["id"] + ".json"))
        if row["status"] != "completed":
            continue
        receipt = read(attempt / "model" / "complete.json")
        row["effective_lora_average_receipt"] = receipt.get("effective_lora_average_receipt")
        average = row["effective_lora_average_receipt"]
        require(bool(average) == (row["method"] == "average"),
                f"Unexpected averaged readout provenance for {row['id']}")
        if average:
            expected = dict(post_adam_steps=[6, 7, 8, 9, 10], layers=192, training_rank=4,
                            readout_rank=20, snapshot_factor_dtype="float32", readout_autocast="bfloat16",
                            retained_factor_bytes=60 * 1024 ** 2, final_decoder_calls_per_layer=1)
            require(average == expected,
                    f"Unexpected snapshot or readout contract for {row['id']}")
        identity = row["room"], row["seed"]
        schedule = row["view_permutations"]
        require(schedule == schedules.setdefault(identity, schedule),
                f"Seeded view schedule changed for {row['id']}")
        require(max(row["peak_allocated"], row["supplied_peak_allocated"]) <= 8960 * 1024 ** 2,
                f"Per-process live cap exceeded for {row['id']}")
    signed = dict(registration_sha256=sha(REGISTER), rows=rows)
    if PREDICTIONS.exists():
        require(read(PREDICTIONS) == signed, "Prediction escrow differs from the bounds or receipts")
    else:
        require(not (PRIVATE / "scores").exists(), "Scores cannot predate prediction escrow")
        seal(PREDICTIONS, signed)
    return rows


def score(record):
    verify(record)
    rows = escrow(record)
    tasks = [dict(job=job, path=row["attempt_path"], receipt_sha256=row["receipt_sha256"])
             for job, row in zip(record["jobs"], rows) if row["status"] == "completed"]
    if tasks:
        with patch.multiple(scoring, PRIVATE=PRIVATE, PUBLIC=PUBLIC, STUDY=STUDY, PREP=PREP, FRESH_PREP=PREP):
            scoring.launch(tasks, False)
    for row in rows:
        if row["status"] != "completed":
            continue
        path = PRIVATE / "scores" / "first" / (row["id"] + ".json")
        scored = read(path)
        require(scored["receipt_sha256"] == row["receipt_sha256"], "Scored receipt differs from escrow")
        row["score_sha256"] = sha(path)
        row["geometry"] = {result["readout"]: {key: result[key] for key in
                           ("accuracy_mm", "completeness_mm", "valid_points", "protocol")}
                           for result in scored["rows"] if result["readout"] in ("native", "supplied")}
    seal(PUBLIC / "rows.json", dict(predictions_sha256=sha(PREDICTIONS), rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "run", "status", "escrow", "score"))
    stage = parser.parse_args().stage
    if stage == "register":
        register()
        return
    record = read(REGISTER)
    with patch.multiple(gpu, STUDY=STUDY, MANIFEST=REGISTER, PRIVATE=PRIVATE, FRESH_PREP=PREP):
        if stage == "run":
            run(record)
        elif stage == "score":
            score(record)
        elif stage == "escrow":
            verify(record)
            escrow(record)
        else:
            print(dict(Counter(row["status"] for row in transfer.model_rows(record))), flush=True)


if __name__ == "__main__":
    main()
