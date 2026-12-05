"""Run the supplemental backward-only KITTI captures after the primary queue."""
import argparse
from pathlib import Path
from unittest.mock import patch

import run_tco_kitti_update_profile as main_profile
import run_tco_six120 as local
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_six120_protocol import require


STUDY = "tco_kitti_update_operators_v1"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = Path("E:/ResearchData/TCO/runs") / STUDY
WORKER = "scripts/tco_kitti_update_operator_worker.py"
LAUNCHER = Path(__file__).relative_to(ROOT).as_posix()


def registration():
    primary = read(main_profile.REGISTER)
    source = main_profile.PUBLIC / "rows.json"
    completed = read(main_profile.PUBLIC / "queue_complete.json")
    require(completed["rows_sha256"] == sha(source) and completed["study_sha256"] == sha(main_profile.REGISTER),
            "Primary profiling queue must finish and seal its rows first")
    rows = read(source)["rows"]
    controls = [row for row in rows if row["window_ordinal"] == 1 and row["steps"] == 10
                and row["profile"] == "clean" and row["status"] == "completed"]
    require({row["method"] for row in controls} == set(main_profile.METHODS) and len(controls) == 2,
            "Incomplete clean controls for the supplemental pair")
    pins = primary["pins"] | {name: sha(ROOT / name) for name in (WORKER, LAUNCHER)}
    source_jobs = [job for job in primary["jobs"] if job["window_ordinal"] == 1 and job["steps"] == 10
                   and job["profile"] == "trace"]
    jobs = [dict(job, id=job["id"].replace("kprof_", "kop_", 1), launch_ordinal=i,
                 model_worker_sha256=pins[WORKER]) for i, job in enumerate(source_jobs, 1)]
    require(len(jobs) == 2, "Expected one supplemental job per method")
    record = dict(study=STUDY, jobs=jobs, pins=pins, runtime=primary["runtime"], packets=primary["packets"],
                  original_shard=primary["original_shard"], primary_rows_sha256=sha(source),
                  primary_registration_sha256=sha(main_profile.REGISTER), rental_compute_usd=0)
    return record, {row["method"]: row for row in controls}


def collect(job, clean, record):
    terminal, status = local.terminal_for(job)
    directory = local.attempt_dir(job)
    row = dict(id=job["id"], method=job["method"], status=status)
    if terminal is not None:
        row["terminal"] = terminal
    if status != "completed":
        return row
    receipt = local.frontier.validate_case(job, directory, terminal)
    start_path = directory / "start.json"
    start = read(start_path)
    require(start["registration_sha256"] == sha(REGISTER) and start["worker_sha256"] == record["pins"][WORKER]
            and receipt["runtime"] == record["runtime"]["worker_runtime"], "Supplement runtime identity changed")
    evidence_path = directory / "model" / "backward_operators.json"
    evidence = read(evidence_path)
    require(evidence["complete_sha256"] == terminal["complete_sha256"]
            and evidence["model_worker_sha256"] == job["model_worker_sha256"]
            and evidence["status"] in ("captured", "unsupported"), "Operator trace identity changed")
    checks = {key: clean[key] == receipt[key] for key in (
        "view_permutations", "losses", "output_sha256", "readouts_array_sha256", "depth_storage_path_counts")}
    seal(PUBLIC / f"{job['method']}.json", evidence)
    return dict(row, controls_match=checks, clean_receipt_sha256=clean["receipt_sha256"],
                diagnostic_sha256=sha(evidence_path), start_sha256=sha(start_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "collect"))
    args = parser.parse_args()
    with local.frontier.host_lock():
        record, controls = registration()
        seal(REGISTER, record)
        workers = {job["deployment"]: WORKER for job in record["jobs"]}
        shard = Path(record["original_shard"]["path"])
        with patch.multiple(local, REGISTER=REGISTER, STUDY=STUDY, PRIVATE=PRIVATE, WORKERS=workers,
                            shard_path=lambda _: shard):
            if args.action == "run":
                local.frontier.observe_quiet()
                runtime = local.runtime_check(record)
                for job in record["jobs"]:
                    _, status = local.terminal_for(job)
                    if status in ("active", "cleanup_required"):
                        local.recover(job)
                        _, status = local.terminal_for(job)
                    if status == "pending":
                        _, cleanup_error = local.run_attempt(job, record, runtime)
                        require(not cleanup_error, f"Check GPU cleanup for {job['id']}")
            rows = [collect(job, controls[job["method"]], record) for job in record["jobs"]]
            main_profile.update_public(PUBLIC / "rows.json", dict(rows=rows, registration_sha256=sha(REGISTER)))
            print("Operator captures", [(row["method"], row["status"]) for row in rows], flush=True)


if __name__ == "__main__":
    main()
