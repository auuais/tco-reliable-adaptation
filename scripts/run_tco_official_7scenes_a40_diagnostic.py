"""Schedule the separate A40 7-Scenes storage-factor and first-gradient experiment."""
import argparse
import fcntl
import os
from pathlib import Path
import time
from unittest.mock import patch

import run_tco_official_7scenes_cloud as benchmark
from run_profiled_d0 import ROOT, read, sha


REPORT = ROOT / "reports/tco_official_7scenes_a40_diagnostic_v1"
WORKER = ROOT / "scripts/run_tco_official_7scenes_a40_diagnostic_model.py"
TRAJECTORY = ROOT / "scripts/tco_official_a40_trajectory.py"
DIAGNOSTIC_SECONDS = 35 * 60
FACTORIAL = (
    ("ProjectionFP32_TapeNative", False, False),
    ("ProjectionBF16_TapeNative", True, False),
    ("ProjectionFP32_TapeSource", False, True),
    ("ProjectionBF16_TapeSource", True, True),
)
BASELINE, PACKED = ("RepeatTCO10", False, False), ("RepeatPackedStorage10", True, True)
REPLAY = ("ReplayNativeGradient10", False, False)
POSTHOC = "office/seq-06"
EVIDENCE = {"trajectory_sha256": "trajectory.json", "camera_depth_sha256": "camera_depth.npz",
            "first_adam_sha256": "first_adam.npz", "gradient_replay_sha256": "gradient_replay.json"}


def diagnostic_jobs():
    templates = {job["sequence"]: job for pair in benchmark.pairs("all") for job in pair
                 if job["arm"] == "TCO10" and job["sequence"] in (*benchmark.PILOT, POSTHOC)}
    office, stairs = benchmark.PILOT

    def spec(sequence, factor, role):
        arm, projection_bf16, source_tape = factor
        instrumented = role == "instrumented"
        gradient_replay = role == "gradient_replay"
        if instrumented:
            arm = f"Instrumented_{arm}"
        return dict(templates[sequence], id=f"{sequence.replace('/', '-')}-{arm}", arm=arm,
                    diagnostic_role=role, projection_bf16=projection_bf16, source_tape=source_tape,
                    restore_direct=factor not in (BASELINE, REPLAY), instrumented=instrumented,
                    gradient_replay=gradient_replay,
                    selection_scope="posthoc_largest_10_step_error_increase" if sequence == POSTHOC else "pilot")

    clean = FACTORIAL[0], PACKED, FACTORIAL[1], FACTORIAL[2], BASELINE, FACTORIAL[3]
    for first, second in zip(clean, reversed(clean)):
        for sequence, factor in ((office, first), (stairs, second)):
            role = "main_repeat" if factor in (BASELINE, PACKED) else "factorial"
            yield spec(sequence, factor, role)
    for first, second in zip(reversed(FACTORIAL), FACTORIAL):
        yield spec(stairs, first, "instrumented")
        yield spec(office, second, "instrumented")
    for factor in (BASELINE, FACTORIAL[1], PACKED, FACTORIAL[2]):
        yield spec(POSTHOC, factor, "main_repeat" if factor in (BASELINE, PACKED) else "factorial")
    for factor in (FACTORIAL[0], FACTORIAL[3]):
        yield spec(POSTHOC, factor, "instrumented")
    yield spec(office, REPLAY, "gradient_replay")


def artifacts(job, target):
    complete = target / "complete.json"
    record = read(complete)
    point_hash = sha(target / "prediction.npz")
    expected_paths = {"compressed": job["steps"]} if job["source_tape"] else {}
    if (any(record[key] != value for key, value in job.items())
            or record["completed_adam_updates"] != job["steps"] or record["optimizer_tensors"] != 384
            or record["depth_storage_path_counts"] != expected_paths
            or record["direct_parameter_restore"] != job["restore_direct"]
            or bool(record["packing"]) != job["projection_bf16"]
            or record["predictions_sha256"] != point_hash
            or record["lora_rng_sha256"] != sha(target / "lora_rng.json")
            or record["gpu"] != "NVIDIA A40" or record["autocast_dtype"] != "bfloat16"
            or record["cap_bytes"] is not None or record["cap_fraction"] != 1.0):
        raise ValueError("Diagnostic point export or execution receipt fails qualification")
    expected_evidence = set(EVIDENCE) - {"gradient_replay_sha256"} if job["instrumented"] else set()
    if job["gradient_replay"]:
        expected_evidence.add("gradient_replay_sha256")
    if (expected_evidence != set(record).intersection(EVIDENCE)
            or any(record[key] != sha(target / EVIDENCE[key]) for key in expected_evidence)):
        raise ValueError("Diagnostic evidence is incomplete or differs from its receipt")
    return sha(complete), point_hash


def queue(args):
    main_report = benchmark.REPORT
    REPORT.mkdir(parents=True, exist_ok=True)
    with (main_report / ".gpu-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in ("all", "strict"):
            if any(benchmark.receipt_status(job) is None for pair in benchmark.pairs(stage) for job in pair):
                raise RuntimeError("Complete the main and strict-control queues before diagnostics")
        packets = benchmark.pin_run(args.checkpoint, args.run_id)
        jobs = list(diagnostic_jobs())
        registration = REPORT / "gpu_registration.json"
        identity = dict(run_id=args.run_id, main_registration_sha256=sha(main_report / "gpu_registration.json"),
                        software_files={file.name: sha(file) for file in (Path(__file__), WORKER, TRAJECTORY)},
                        diagnostic_gpu_seconds=DIAGNOSTIC_SECONDS, jobs=jobs)
        if registration.exists():
            admitted = read(registration)
            if any(admitted[key] != value for key, value in identity.items()):
                raise ValueError("Diagnostic registration drifted")
        else:
            admitted = dict(identity, deadline_epoch=min(args.deadline_epoch, time.time() + DIAGNOSTIC_SECONDS))
            benchmark.atomic_receipt(registration, admitted)
        args.deadline_epoch = min(args.deadline_epoch, admitted["deadline_epoch"])
        with patch.object(benchmark, "REPORT", REPORT), patch.object(benchmark, "WORKER", WORKER), \
                patch.object(benchmark, "artifacts", artifacts):
            for job in jobs:
                if time.time() + benchmark.CASE_LIMIT >= args.deadline_epoch or (REPORT / "PAUSE").exists():
                    return
                benchmark.launch(job, packets[job["sequence"]], "attempt01", args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-id", default=os.environ.get("RUNPOD_POD_ID"))
    parser.add_argument("--deadline-epoch", type=float, required=True)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    if not args.run_id:
        parser.error("Provide --run-id when RUNPOD_POD_ID is unavailable")
    queue(args)


if __name__ == "__main__":
    main()
