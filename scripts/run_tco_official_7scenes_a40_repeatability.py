"""Append clean exact repeats and strict ten-step controls after attribution."""
import argparse
import fcntl
import os
from pathlib import Path
import time
from unittest.mock import patch

import run_tco_official_7scenes_a40_diagnostic as diagnostic
import run_tco_official_7scenes_cloud as benchmark
from run_profiled_d0 import ROOT, read, sha


REPORT = ROOT / "reports/tco_official_7scenes_a40_repeatability_v1"
RECORDINGS = ("office/seq-06", "office/seq-07", "stairs/seq-01")


def matchups():
    original = {pair[0]["sequence"]: sorted(pair, key=lambda job: job["arm"] != "TCO10")
                for pair in benchmark.pairs("all") if pair[0]["steps"] == 10}
    repeats = []
    for repeat, recordings in ((2, RECORDINGS), (3, RECORDINGS[::-1])):
        for sequence in recordings:
            jobs = []
            for job in original[sequence]:
                packed = job["arm"] == "PackedStorage10"
                arm = f"Repeat{repeat}{job['arm']}"
                jobs.append(dict(job, id=f"{sequence.replace('/', '-')}-{arm}", arm=arm,
                                 repeat_index=repeat, diagnostic_role="repeatability_main",
                                 projection_bf16=packed, source_tape=packed, restore_direct=packed,
                                 instrumented=False, gradient_replay=False,
                                 selection_scope="posthoc_repeatability_confirmation"))
            baseline_first = (RECORDINGS.index(sequence) + repeat) % 2 == 0
            repeats.append(tuple(jobs if baseline_first else jobs[::-1]))
    strict = [dict(original[sequence][0], id=f"{sequence.replace('/', '-')}-StrictTCO10", arm="StrictTCO10",
                   execution_profile="strict_native", repeat_index=1, diagnostic_role="strict_native_confirmation",
                   projection_bf16=False, source_tape=False, restore_direct=False,
                   instrumented=False, gradient_replay=False,
                   selection_scope="posthoc_repeatability_confirmation") for sequence in RECORDINGS]
    return repeats, strict


def strict_worker():
    """Derive the strict10 worker from the pinned strict40 worker's arm guard alone."""
    path = REPORT / "registered_strict_model.py"
    original = benchmark.WORKER.read_text(encoding="utf-8")
    guard = 'job["execution_profile"] == "strict_native" and job["arm"] == "TCO40"'
    if original.count(guard) != 1:
        raise ValueError("The pinned strict model guard differs")
    effective = original.replace(guard, guard.replace('"TCO40"', '"StrictTCO10"'))
    if path.exists():
        if path.read_text(encoding="utf-8") != effective:
            raise ValueError("Strict ten-update worker changed")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(effective)
    return path


def verify_original(job, source, target):
    if not (target / "complete.json").exists():
        return
    original = read(source / "complete.json")
    repeat = read(target / "complete.json")
    for key in benchmark.MATCHED_FIELDS:
        if original[key] != repeat[key]:
            raise ValueError(f"Repeated {key} differs from the original for {job['id']}")


def queue(args):
    main_report = benchmark.REPORT
    REPORT.mkdir(parents=True, exist_ok=True)
    with (main_report / ".gpu-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.object(benchmark, "REPORT", diagnostic.REPORT):
            if any(benchmark.receipt_status(job) is None for job in diagnostic.diagnostic_jobs()):
                raise RuntimeError("Finish the original diagnostic queue before its repeatability confirmation")
        previous = diagnostic.REPORT / "gpu_registration.json"
        args.deadline_epoch = min(args.deadline_epoch, read(previous)["deadline_epoch"])
        packets = benchmark.pin_run(args.checkpoint, args.run_id)
        strict_path = strict_worker()
        repeats, strict = matchups()
        original_dirs = {}
        for matchup in (*repeats, strict):
            for job in matchup:
                arm = "PackedStorage10" if job["source_tape"] else "TCO10"
                source = dict(job, arm=arm, execution_profile="common_retained_taps")
                original_dirs[job["id"]] = benchmark.target_for(source, "attempt01")
        registration = REPORT / "gpu_registration.json"
        admitted = dict(run_id=args.run_id, main_registration_sha256=sha(main_report / "gpu_registration.json"),
                        original_diagnostic_registration_sha256=sha(previous), deadline_epoch=args.deadline_epoch,
                        software_files={path.name: sha(path) for path in
                                        (Path(__file__), diagnostic.WORKER, benchmark.WORKER, strict_path)},
                        matched_pairs=repeats, strict_jobs=strict)
        # JSON stores sequence pairs as arrays.
        admitted["matched_pairs"] = [list(pair) for pair in repeats]
        if registration.exists():
            if read(registration) != admitted:
                raise ValueError("Appended repeatability registration changed")
        else:
            benchmark.atomic_receipt(registration, admitted)
        os.environ["PYTHONPATH"] = str(ROOT / "scripts")
        with patch.object(benchmark, "REPORT", REPORT):
            for pair in repeats:
                with patch.object(benchmark, "WORKER", diagnostic.WORKER), \
                        patch.object(benchmark, "artifacts", diagnostic.artifacts):
                    for job in pair:
                        if time.time() + benchmark.CASE_LIMIT >= args.deadline_epoch:
                            return
                        benchmark.launch(job, packets[job["sequence"]], "attempt01", args)
                        verify_original(job, original_dirs[job["id"]], benchmark.target_for(job, "attempt01"))
                    benchmark.verify_pair(pair, "attempt01")
            with patch.object(benchmark, "WORKER", strict_path):
                for job in strict:
                    if time.time() + benchmark.CASE_LIMIT >= args.deadline_epoch:
                        return
                    benchmark.launch(job, packets[job["sequence"]], "attempt01", args)
                    verify_original(job, original_dirs[job["id"]], benchmark.target_for(job, "attempt01"))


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
