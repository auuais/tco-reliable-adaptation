"""Admit and CPU-score separately billed A40 recovery outcomes."""

import argparse
from pathlib import Path

from run_tco_camera_reliability_raster import REGISTER, SCRATCH, packet_root, progress
from score_tco_camera_reliability_raster import OUT, collect, report, run_cpu, task_path
from tco_final_ln_protocol import read, sha
from tco_six120_protocol import require


DEVICE = "NVIDIA A40"
CLOUD = SCRATCH / "cloud_recovery"


def cloud_rows(record):
    anchor, = (entry for entry in record["originals"]
               if entry["cohort"] == "fresh" and entry["job"]["method"] == "TCO40"
               and entry["attempts"][-1]["status"] == "completed")
    rows = []
    for entry in (anchor, *record["recovery"]):
        job, window = entry["job"], entry["window"]
        is_anchor = entry is anchor
        original = entry.get("original_id", job["id"])
        row = dict(source="a40_anchor" if is_anchor else "a40_recovery", cohort=entry["cohort"],
                   original_id=original, device=DEVICE, job=job, status="pending", attempts=[])
        directory = CLOUD / job["id"]
        outcome_path = directory / "attempt.json"
        rows.append(row)
        if not outcome_path.is_file():
            continue
        attempt = read(outcome_path)
        expected = dict(id=job["id"], cohort=entry["cohort"], original=original, packet=job["input_file_sha256"],
                        anchor=is_anchor, hardware=DEVICE, allocation_cap_mib=8960)
        require(all(attempt.get(key) == value for key, value in expected.items())
                and attempt["status"] in ("completed", "timeout", "worker_error")
                and attempt["elapsed_seconds"] >= 0,
                f"Unregistered A40 terminal receipt: {outcome_path}")
        packet = packet_root(entry)
        require(sha(packet / window["model_path"]) == expected["packet"], f"Local packet changed: {job['id']}")
        row.update(status=attempt["status"], attempts=[dict(
            attempt, **progress(directory), occupied_seconds=attempt["elapsed_seconds"],
            terminal_sha256=sha(outcome_path),
        )])
        if row["status"] != "completed":
            continue
        receipt_path = directory / "model" / "complete.json"
        receipt = read(receipt_path)
        require(all(receipt.get(key) == value for key, value in job.items())
                and receipt["runtime"]["gpu"] == DEVICE and receipt["cap_mib"] == 8960
                and receipt["rental_compute_usd"] is None and receipt["billing_scope"] == "separate RunPod session receipt"
                and receipt["completed_adam_updates"] == job["steps"]
                and receipt["active_counts"] == [384] * job["steps"]
                and sha(directory / "model" / "prediction.npz") == receipt["predictions_sha256"]
                and sha(directory / "model" / "readouts.npz") == receipt["readouts_sha256"],
                f"Invalid A40 model receipt: {receipt_path}")
        if job["steps"] == 40:
            require(receipt["depth_backward"] == "ordinary" and receipt["camera_head_calls"] == 42
                    and receipt["adam_state_counts"] == {"prefix_40": 192, "suffix_40": 192},
                    f"A40 TCO40 optimizer differs: {job['id']}")
        row["score_task"] = dict(
            device=DEVICE, job=job, window=window, receipt_sha256=sha(receipt_path),
            packet_root=packet.relative_to(SCRATCH.parent).as_posix(),
            case=directory.relative_to(SCRATCH.parent).as_posix(),
            cache_key="a40_" + job["id"],
        )
    if any(row["status"] == "completed" for row in rows[1:]):
        require(rows[0]["status"] == "completed", "A40 geometry requires a matching completed anchor")
    return rows


def merged_rows(record):
    local = [row for row in collect(record, "recovery")
             if row["source"] != "recovery" or row["status"] != "pending"]
    return local + cloud_rows(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--co-schedule", action="store_true")
    parser.add_argument("--only-cloud", action="store_true",
                        help="Score transferred A40 cases while a separate CPU process scores the local anchors")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    record = read(REGISTER)
    rows = merged_rows(record)
    pending = [row["score_task"] for row in rows if "score_task" in row
               and (not args.only_cloud or row["source"].startswith("a40_"))
               and not (OUT / task_path(row["score_task"]).name).is_file()]
    pending = pending[:args.limit]
    if pending:
        run_cpu(pending, args.workers, [], args.co_schedule)
    report(merged_rows(record), "recovery")


if __name__ == "__main__":
    main()
