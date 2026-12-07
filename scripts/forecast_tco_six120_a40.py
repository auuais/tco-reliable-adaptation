"""Verify the pilot receipts and project the remaining occupied GPU time."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time

from run_tco_six120_a40_queue import atomic
from stage_tco_six120_a40 import read


def arm_key(job):
    return job["dataset"], job["arm"], job["lr"]


def inspect(root, deadline):
    manifest = read(root / "manifest.json")
    pilot = [job for job in manifest["jobs"] if job["pilot"] and job["cohort"] == "primary"]
    groups = defaultdict(list)
    observed = defaultdict(float)
    received = []
    problems = []
    status = Counter()
    terminal_jobs = set()
    completed = set()
    for job in manifest["jobs"]:
        directory = root / "jobs" / job["job_id"]
        attempts = sorted(directory.glob("*/attempt.json"))
        for path in attempts:
            attempt = read(path)
            succeeded = attempt["status"] == "completed"
            status[attempt["status"]] += 1
            if job in pilot:
                observed[arm_key(job)] += attempt["occupied_seconds"]
                transfer = read(path.parent / "transfer.json")
                received.append((transfer["bytes"], transfer["download_verify_seconds"]))
            if succeeded:
                completed.add(job["job_id"])
                terminal_jobs.add(job["job_id"])
                if job in pilot:
                    receipt = read(path.parent / "complete.json")
                    if receipt["input_sha256"] != job["input_sha256"]:
                        problems.append(f"Input mismatch: {job['job_id']}")
                    expected_shape = [5, *job["raster"], 3]
                    if receipt["pointcloud_shape"] != expected_shape:
                        problems.append(f"Point array shape mismatch: {job['job_id']}")
                    if receipt["gpu"] != "NVIDIA A40" or receipt["cap_bytes"] is not None:
                        problems.append(f"A40 admission mismatch: {job['job_id']}")
                    expected_backward = {"frozen": None, "strict_native": "ordinary", "packed_storage": "source_storage"}
                    if receipt["depth_backward"] != expected_backward[job["execution_profile"]]:
                        problems.append(f"Backward profile mismatch: {job['job_id']}")
                    if job["steps"]:
                        groups[job["slug"]].append(receipt)
            elif int(path.parent.name) == 2:
                terminal_jobs.add(job["job_id"])

    for slug, runs in groups.items():
        initial = {run["lora_initial_sha256"] for run in runs}
        if len(initial) != 1:
            problems.append(f"LoRA initialization differs for {slug}")
        for site in ("before", "after"):
            rng = {tuple(sorted(run[f"lora_rng_{site}_sha256"].items())) for run in runs}
            if len(rng) != 1:
                problems.append(f"LoRA RNG differs {site} setup for {slug}")
        longest = max(runs, key=lambda run: len(run["view_permutations"]))["view_permutations"]
        if any(run["view_permutations"] != longest[:len(run["view_permutations"])] for run in runs):
            problems.append(f"View permutations differ for {slug}")
    pilot_terminal = sum(job["job_id"] in terminal_jobs for job in pilot)
    pilot_completed = sum(job["job_id"] in completed for job in pilot)
    default_arm = {"FrozenVGGT": 20, "TCO10": 35, "PackedStorage10": 31, "TCO40": 68, "PackedStorage40": 64}
    by_cohort = defaultdict(float)
    bytes_by_cohort = defaultdict(int)
    for job in manifest["jobs"]:
        if job["job_id"] not in terminal_jobs:
            by_cohort[job["cohort"]] += observed.get(arm_key(job), default_arm[job["arm"]])
            height, width = job["raster"]
            bytes_by_cohort[job["cohort"]] += 5 * height * width * 3 * 4 * (2 if job["steps"] == 0 else 1) + 25000
    actual_seconds = sum(observed.values())
    remaining = sum(by_cohort.values())
    throughput = sum(size for size, _ in received) / max(0.001, sum(seconds for _, seconds in received))
    transfer_hours = sum(bytes_by_cohort.values()) / throughput / 3600 if throughput else None
    primary_transfer_hours = bytes_by_cohort["primary"] / throughput / 3600 if throughput else 0
    projected_wall_hours = max(remaining / 3600, transfer_hours or 0)
    record = {
        "pilot_terminal": pilot_terminal, "pilot_completed": pilot_completed, "pilot_expected": len(pilot),
        "observed_pilot_occupied_seconds": actual_seconds, "validation_problems": problems,
        "download_megabytes_per_second": throughput / 1e6,
        "observed_pilot_download_bytes": sum(size for size, _ in received),
        "projected_remaining_worker_hours_by_cohort": {key: value / 3600 for key, value in by_cohort.items()},
        "projected_remaining_worker_hours": remaining / 3600,
        "projected_remaining_transfer_hours": transfer_hours,
        "projected_wall_hours": projected_wall_hours,
        "projected_primary_wall_hours": max(by_cohort["primary"] / 3600, primary_transfer_hours),
        "projected_with_ten_percent_margin_worker_hours": 1.10 * projected_wall_hours,
        "hours_until_work_deadline": (deadline - time.time()) / 3600,
        "terminal_jobs": len(terminal_jobs), "completed_jobs": len(completed),
        "attempts_by_status": dict(status),
    }
    atomic(root / "forecast.json", record)
    return record


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("deadline", type=float)
    args = parser.parse_args()
    print(json.dumps(inspect(args.root, args.deadline), indent=2))
