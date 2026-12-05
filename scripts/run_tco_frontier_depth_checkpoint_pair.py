"""Run the gated packed depth checkpoint against fresh source-storage twins."""
import argparse
from pathlib import Path
from unittest.mock import patch

import run_tco_six120 as local
import tco_frontier_depth_checkpoint_stage as original
from run_tco_kitti_update_profile import update_public
from score_tco_frontier_low_cpu import launch_low_cpu
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_six120_protocol import pin, require


STUDY = "tco_frontier_depth_checkpoint_paired_v1"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = Path("E:/ResearchData/TCO/runs") / STUDY
CHECKPOINT = "PackedDepthCheckpoint10"
STORAGE = "PackedStorage10"
WORKERS = {CHECKPOINT: "scripts/run_tco_frontier_depth_checkpoint.py",
           STORAGE: "scripts/run_tco_frontier_depth_storage_model.py"}


def registration():
    baseline = original.verify()
    source_storage = original.storage.verify()
    gate_path = original.storage.PUBLIC / "pilot_decision.json"
    original.committed(gate_path)
    gate = read(gate_path)
    require(gate["registration_sha256"] == sha(original.storage.REGISTER)
            and gate["methods"][STORAGE]["advance"] and not gate["methods"]["Storage10"]["advance"],
            "Storage promotion gate differs from the registered packed-only comparison")
    fixture = read(original.FIXTURE)
    require(fixture["qualified"] and "8" in fixture["fixture"]["chunks"], "Missing native checkpoint fixture")
    jobs = []
    for room, order in (("courtyard", (CHECKPOINT, STORAGE)), ("office/seq-02", (STORAGE, CHECKPOINT))):
        checkpoint, = [job for job in baseline["jobs"] if job["room"] == room and job["arm"] == CHECKPOINT]
        storage, = [job for job in source_storage["jobs"] if job["room"] == room and job["arm"] == STORAGE
                    and job["batch"] == "pilot"]
        require({k: v for k, v in checkpoint.items() if k not in ("id", "arm")} ==
                {k: v for k, v in storage.items() if k not in ("id", "arm")}, f"Unmatched inputs: {room}")
        for job in (checkpoint, storage):
            for mode, suffix in (("model", "input"), ("reference", "reference")):
                path = original.first.PACKETS / mode / (job["slug"] + ".npz")
                require(sha(path) == job[f"{suffix}_file_sha256"], f"Archived packet changed: {path}")
        historical = original.PRIVATE / "cases" / checkpoint["id"]
        require(not list(historical.glob("attempt*")), f"A registered checkpoint was previously attempted: {room}")
        for arm in order:
            source = checkpoint if arm == CHECKPOINT else storage
            identifier = source["id"] if arm == CHECKPOINT else f'dckpair_{source["slug"]}_17_{STORAGE}'
            jobs.append(dict(source, id=identifier, deployment=arm, launch_ordinal=len(jobs) + 1))
    inputs = [Path(__file__), ROOT / "scripts/run_tco_six120.py", ROOT / "scripts/score_tco_frontier_low_cpu.py"]
    pins = source_storage["pins"] | baseline["pins"] | {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs}
    return dict(study=STUDY, jobs=jobs, original_registration=pin(original.REGISTER),
                storage_registration=pin(original.storage.REGISTER), gate=pin(gate_path),
                qualification=pin(original.storage.QUAL), checkpoint_fixture=pin(original.FIXTURE),
                runtime=baseline["runtime"], pins=pins, packets=original.first.PACKETS.as_posix(),
                operational_limit_seconds=local.BUDGET_SECONDS, teardown_reserve_seconds=local.CLEANUP_SECONDS,
                historical_watchdog_seconds=baseline["evaluation"]["watchdog_seconds"],
                order="Counterbalance arms by room. Hold the host lock. No retries; score after all attempts.",
                rental_compute_usd=0)


def collect(job, record):
    terminal, status = local.terminal_for(job)
    directory = local.attempt_dir(job)
    row = dict(job, status=status)
    if terminal is None:
        return row
    start = read(directory / "start.json")
    require(start["registration_sha256"] == sha(REGISTER)
            and start["dataset_manifest_sha256"] == record["original_registration"]["sha256"]
            and start["worker_sha256"] == record["pins"][WORKERS[job["arm"]]], "Launch binding differs")
    row.update(terminal=terminal, terminal_sha256=sha(directory / "terminal.json"),
               start_sha256=sha(directory / "start.json"), occupied_seconds=terminal["occupied_seconds"],
               attempt_path=directory.relative_to(PRIVATE / "cases").as_posix(),
               receipt_sha256=terminal.get("complete_sha256"))
    if status != "completed":
        failure_path = directory / "model" / "failed.json"
        if failure_path.exists():
            row["worker_failure"] = read(failure_path)
        return row
    model = local.frontier.validate_case(job, directory, terminal)
    require(model["runtime"] == record["runtime"]["worker_runtime"]
            and (model["rank"], model["alpha"], model["lora_lr"]) == (4, 16, .0003)
            and model["adam_state_counts"] == {"prefix_10": 192, "suffix_10": 192}
            and model["camera_head_calls"] == 12 and model["provided_renderer_calls"] == 0
            and model["diagnostic_camera_calls"] == 0, "Wrong full-scope model")
    if job["arm"] == CHECKPOINT:
        require(model["depth_checkpoint_scopes"].get("depth.recompute[0:5]") == 10, "Incomplete recomputation")
    return dict(row, **{k: v for k, v in model.items() if k not in row})


def run(record):
    with patch.multiple(local, REGISTER=REGISTER, STUDY=STUDY, PRIVATE=PRIVATE, WORKERS=WORKERS,
                        shard_path=lambda _: original.REGISTER):
        local.frontier.observe_quiet()
        runtime = local.runtime_check(record)
        for job in record["jobs"]:
            _, status = local.terminal_for(job)
            if status in ("active", "cleanup_required"):
                local.recover(job)
                _, status = local.terminal_for(job)
            if status == "pending":
                status, cleanup_error = local.run_attempt(job, record, runtime)
                require(not cleanup_error, f"Inspect owned Docker cleanup: {job['id']}")
            rows = [collect(item, record) for item in record["jobs"]]
            update_public(PUBLIC / "rows.json", dict(study_sha256=sha(REGISTER), complete=False, rows=rows))
            require(status not in ("method_error", "infrastructure_error"), f"Investigate worker failure: {job['id']}")

    for room in ("courtyard", "office/seq-02"):
        a, b = [row for row in rows if row["room"] == room]
        require(not (a["status"] == b["status"] == "completed") or a["view_permutations"] == b["view_permutations"],
                f"Paired time-control view order differs: {room}")
    tasks = [dict(job=job, path=row["attempt_path"], receipt_sha256=row["receipt_sha256"])
             for job, row in zip(record["jobs"], rows, strict=True) if row["status"] == "completed"]
    if tasks:
        launch_low_cpu(tasks, False, private=PRIVATE, prepared=Path(record["packets"]))
    for row in rows:
        if row["status"] == "completed":
            path = PRIVATE / "scores" / "first" / (row["id"] + ".json")
            metric = read(path)
            require(metric["receipt_sha256"] == row["receipt_sha256"], "Wrong score binding")
            row.update(scores=metric["rows"], score_sha256=sha(path))
    snapshot = dict(study_sha256=sha(REGISTER), complete=True, rows=rows)
    update_public(PUBLIC / "rows.json", snapshot)
    seal(PUBLIC / "queue_complete.json", dict(study_sha256=sha(REGISTER), rows_sha256=sha(PUBLIC / "rows.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    args = parser.parse_args()
    with local.frontier.host_lock():
        record = registration()
        if args.action == "register":
            require(not (PRIVATE / "cases").exists(), "Cannot register after model launches")
            seal(REGISTER, record)
            print("REGISTERED", sha(REGISTER), flush=True)
        else:
            require(read(REGISTER) == record, "Prospective session changed")
            run(record)


if __name__ == "__main__":
    main()
