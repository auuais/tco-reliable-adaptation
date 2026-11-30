"""Apply live local admission control and seal measured occupancy for the fixed ten-step study."""

import argparse
import json
import math
from threading import Event, Thread
from unittest.mock import patch

import run_tco_ten_fresh_fixed as fixed
from run_tco_final_ln_local import utc
from weekly_pod_guard import read_quota


PAUSE = fixed.PRIVATE / "PAUSE"
RESERVE = 1
fresh = fixed.fresh
gpu = fixed.gpu
need = fixed.old.need
read = fixed.read
seal = fixed.seal
sha = fixed.sha


def quota_snapshot():
    try:
        reading = read_quota()
        status = dict(reading, at_reserve=reading["remaining_percent"] <= RESERVE, utc=utc())
    except (OSError, RuntimeError, ValueError) as exc:
        status = dict(at_reserve=True, utc=utc(), error=str(exc))
    if status["at_reserve"]:
        try:
            with PAUSE.open("x", encoding="utf-8") as stream:
                json.dump(status, stream)
                stream.write("\n")
        except FileExistsError:
            pass
        print("Paused admissions", json.dumps(status, sort_keys=True), flush=True)
    return status


def inspect_case(job, registration, directory, terminal):
    occupied_path = fixed.PRIVATE / "occupied" / (job["id"] + ".json")
    occupied = read(occupied_path)
    start = read(directory / "start.json")
    deadline = registration["evaluation"]["watchdog_seconds"]
    worker = fixed.ROOT / fixed.old.WORKERS[job["arm"]]
    identifier = job["id"]
    seconds = occupied["occupied_seconds"]
    need(terminal["attempt"] == 1 and occupied["id"] == identifier and occupied["status"] == terminal["status"]
         and math.isfinite(seconds) and seconds > 0 and start["timeout_seconds"] == deadline
         and start["worker_sha256"] == sha(worker) and start["registration_sha256"] == sha(fixed.REGISTER)
         and occupied["overrun_seconds"] == max(0, seconds - deadline)
         and occupied["delivered_within_600s"] == (terminal["status"] == "completed" and seconds <= deadline),
         "Invalid deadline or provenance receipt: " + identifier)
    attach = occupied["attach"]
    need(len(attach) == 1 and 0 < attach[0]["timeout_seconds"] <= deadline - occupied["cleanup_reserve_seconds"],
         "No signed attachment or invalid allowance: " + identifier)
    outcome = dict(occupied, sha256=sha(occupied_path))
    if terminal["status"] != "completed":
        return outcome, None

    receipt = fresh.validate_case(job, directory, terminal)
    cap_bytes = registration["runtime"]["cap_mib"] * 2**20
    need((receipt["rank"], receipt["alpha"], receipt["lora_lr"]) == (4, 16, 0.0003)
         and receipt["runtime"] == registration["runtime"]["worker_runtime"]
         and receipt["cap_bytes"] == cap_bytes
         and all(0 < receipt[prefix + "peak_allocated"] <= min(cap_bytes, receipt[prefix + "peak_reserved"])
                 for prefix in ("", "supplied_"))
         and all(math.isfinite(receipt[key]) and receipt[key] > 0
                 for key in ("scene_seconds", "supplied_scene_seconds", "cold_seconds")),
         "Invalid model settings or allocation: " + identifier)
    return outcome, receipt


def print_outcome(job, registration):
    (directory, terminal), = gpu.terminal_rows(job)
    occupied, receipt = inspect_case(job, registration, directory, terminal)
    summary = dict(id=job["id"], status=terminal["status"], process_attempt=terminal["attempt"],
                   terminal_wall_seconds=terminal["wall_seconds"], occupied_seconds=occupied["occupied_seconds"],
                   overrun_seconds=occupied["overrun_seconds"], delivered_within_600s=occupied["delivered_within_600s"])
    if receipt is not None:
        for key in ("completed_adam_updates", "scene_seconds", "supplied_scene_seconds", "cold_seconds",
                    "peak_allocated", "peak_reserved", "supplied_peak_allocated", "supplied_peak_reserved",
                    "allocation_retries", "oom_count"):
            summary[key] = receipt[key]
    print(json.dumps(summary, sort_keys=True), flush=True)
    return receipt


def check_first_pair(registration):
    full, packed = [print_outcome(job, registration) for job in registration["jobs"][:2]]
    if full is not None and packed is not None:
        need(full["view_permutations"] == packed["view_permutations"], "First-pair source schedules differ")


def run(registration, runtime, limit):
    def watch_active(done):
        while not done.wait(45):
            if quota_snapshot()["at_reserve"]:
                return

    with fresh.host_lock():
        need(not fresh.GLOBAL_SEAL.exists() and not (fixed.PRIVATE / "scores").exists(),
             "The fresh model queue is closed after prediction sealing")
        if limit > 2:
            check_first_pair(registration)
        for job in registration["jobs"]:
            if PAUSE.exists() or limit == 0:
                break
            if gpu.terminal_rows(job):
                continue
            state = fresh.observe_quiet()
            quota = quota_snapshot()
            if quota["at_reserve"] or PAUSE.exists():
                break
            worker = fixed.ROOT / fixed.old.WORKERS[job["arm"]]
            seal(fixed.PRIVATE / "quiet" / (job["id"] + "_1.json"),
                 dict(checked=True, **state, checkpoint_sha256=runtime["checkpoint_sha256"],
                      worker_sha256=sha(worker), roster_sha256=sha(fixed.REGISTER), quota=quota))
            done = Event()
            watcher = Thread(target=watch_active, args=(done,), daemon=True)
            watcher.start()
            try:
                with patch.object(gpu, "WORKER", worker):
                    status = fixed.bounded_launch(job, registration)
            finally:
                done.set()
                watcher.join()
            need(status in ("completed", "timeout", "oom"), "Inspect unexpected attempt: " + job["id"])
            print_outcome(job, registration)
            limit -= 1


def collect_with_occupancy(registration):
    original_rows = gpu.terminal_rows
    outcomes = {}

    def delivery_rows(job):
        attempts = original_rows(job)
        need(len(attempts) == 1, "Sealing requires one terminal attempt: " + job["id"])
        (directory, terminal), = attempts
        outcome, receipt = inspect_case(job, registration, directory, terminal)
        if receipt is not None and not outcome["delivered_within_600s"]:
            outcome["late_output"] = {key: receipt[key] for key in ("predictions_sha256", "readouts_sha256")}
            outcome["late_output"]["receipt_sha256"] = terminal["complete_sha256"]
            terminal = dict(terminal, status="deadline_overrun")
        outcomes[job["id"]] = outcome
        return [(directory, terminal)]

    with patch.object(gpu, "terminal_rows", delivery_rows):
        manifest = collect_predictions(registration)
    for case in manifest["cases"]:
        case["occupied"] = outcomes[case["id"]]
    return manifest


collect_predictions = fresh.collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "first-pair", "seal", "score"))
    parser.add_argument("--lead-go", action="store_true")
    parser.add_argument("--limit", type=int, default=72)
    args = parser.parse_args()
    if args.action == "run" and (not args.lead_go or args.limit <= 0):
        parser.error("run requires --lead-go and a positive limit")

    registration, runtime = fixed.verify()
    fixed.old.committed(fixed.REGISTER, fixed.CODE, *[fixed.ROOT / p for p in registration["pins"]])
    with fixed.workspace(), patch.object(fresh, "collect", collect_with_occupancy):
        if args.action == "run":
            run(registration, runtime, args.limit)
        elif args.action == "first-pair":
            check_first_pair(registration)
        elif args.action == "seal":
            fresh.seal_predictions(registration)
        elif not PAUSE.exists() and not quota_snapshot()["at_reserve"]:
            fresh.score(registration)


if __name__ == "__main__":
    main()
