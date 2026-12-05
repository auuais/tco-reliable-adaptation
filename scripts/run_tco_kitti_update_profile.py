"""Freeze and run fresh paired KITTI update profiles on the local RTX 3080."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import run_tco_six120 as local
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_six120_protocol import REGISTER as ORIGINAL
from tco_six120_protocol import checked_file, pin, require


STUDY = "tco_kitti_update_profile_v1"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = Path("E:/ResearchData/TCO/runs") / STUDY
WORKER = "scripts/tco_kitti_update_profile_worker.py"
DATASET = "kitti"
HORIZONS = (10, 20, 40)
METHODS = ("NativeTCO", "PackedStorage")
PROFILES = ("clean", "trace")
WINDOW_FIELDS = ("slug", "room", "site_group", "frames", "source_frames", "raster",
                 "input_file_sha256", "input_sha256", "model_rgb_sha256")


def registration():
    original = local.read_study()
    shard_path = local.shard_path(DATASET)
    enrollment = ORIGINAL.with_suffix("") / "all_dataset_manifest_pins.json"
    require(checked_file(read(enrollment)["datasets"][DATASET]["shard"]) == shard_path,
            "KITTI shard differs from the original frozen enrollment")
    shard = local.read_shard(DATASET)
    windows = [{key: window[key] for key in WINDOW_FIELDS} | {"window_ordinal": ordinal}
               for ordinal, (window, _) in enumerate(shard["schedule"][:3], 1)]
    require(len({window["site_group"] for window in windows}) == 3, "Expected three physical sites")
    for window in windows:
        path = Path(shard["packets"]) / "model" / (window["slug"] + ".npz")
        require(sha(path) == window["input_file_sha256"], f"KITTI packet changed: {path}")
    dependencies = [WORKER, Path(__file__).relative_to(ROOT).as_posix(),
                    "scripts/tco_frontier_40step_worker.py",
                    "scripts/run_tco_frontier_confirmation.py",
                    "scripts/run_tco_final_ln_local.py"]
    dependencies.extend(path.relative_to(ROOT).as_posix()
                        for path in sorted((ROOT / "scripts").glob("tco_kitti_update_profile_*.py"))
                        if path.relative_to(ROOT).as_posix() != WORKER)
    worker_sha = sha(ROOT / WORKER)
    jobs = []
    for window in windows:
        offset = window["window_ordinal"] - 1
        horizon_order = HORIZONS[offset:] + HORIZONS[:offset]
        for horizon_position, steps in enumerate(horizon_order, 1):
            arms = METHODS[::-1] if (offset + HORIZONS.index(steps)) % 2 else METHODS
            for arm_position, method in enumerate(arms, 1):
                profiles = PROFILES[::-1] if (offset + HORIZONS.index(steps) + METHODS.index(method)) % 2 else PROFILES
                for profile_position, profile in enumerate(profiles, 1):
                    deployment = f"{method}{steps}"
                    jobs.append(dict(window, id=f"kprof_{window['room']}_{deployment}_{profile}",
                                     dataset=DATASET, cohort=DATASET, batch="fresh", phase="resource",
                                     deployment=deployment, method=method,
                                     arm=deployment.replace("NativeTCO", "Full"),
                                     profile=profile, seed=local.SEED, model_worker_sha256=worker_sha,
                                     steps=steps, readout_update=steps, launch_ordinal=len(jobs) + 1,
                                     horizon_position=horizon_position, within_block_position=arm_position,
                                     profile_position=profile_position))
    require(len({job["id"] for job in jobs}) == 36, "Expected 36 distinct fresh profiles")
    return dict(study=STUDY, dataset=DATASET, original_study=pin(ORIGINAL),
                original_enrollment=pin(enrollment), original_shard=pin(shard_path),
                packets=shard["packets"], windows=windows, jobs=jobs, seed=local.SEED,
                cap_mib=8960, occupied_limit_seconds=local.BUDGET_SECONDS,
                teardown_reserve_seconds=local.CLEANUP_SECONDS, rental_compute_usd=0,
                rank=4, alpha=16, lora_lr=.0003, active_tensors=384,
                runtime=original["runtime"],
                pins=original["pins"] | {name: sha(ROOT / name) for name in dependencies},
                selection="Use the first three ordinals of the original seeded KITTI schedule.",
                order="Cyclic horizon order across windows; alternate method and clean/trace order by "
                      "window and canonical horizon, offsetting profile order by method.",
                evaluation="One fresh serial offline process per registered job. Preserve all outcomes. "
                           "Clean jobs supply the native endpoint estimates and diagnostic jobs supply stage attribution.",
                timing="Use the established native scene and supplied-camera alternate readout boundaries. "
                       "Occupied time begins before Docker create and ends at removal; reserve 30 seconds for teardown.")


def update_public(path, record):
    """Replace only the live snapshot; individual receipts and the final seal are immutable."""
    temporary = path.with_suffix(".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def collect_job(job, record):
    terminal, status = local.terminal_for(job)
    row = dict(job, status=status)
    directory = local.attempt_dir(job)
    start_path = directory / "start.json"
    if not start_path.exists():
        return row
    start = read(start_path)
    require(start["registration_sha256"] == sha(REGISTER) and
            start["dataset_manifest_sha256"] == record["original_shard"]["sha256"] and
            start["worker_sha256"] == record["pins"][WORKER] and start["rental_compute_usd"] == 0,
            f"Wrong launch binding: {job['id']}")
    row.update(start_sha256=sha(start_path), started_utc=start["utc"], host_cuda_before=start["quiet"]["gpu_snapshot"],
               attempt_path=directory.relative_to(PRIVATE).as_posix())
    if terminal is None:
        return row
    row.update(terminal_sha256=sha(directory / "terminal.json"), terminal=terminal,
               occupied_seconds=terminal["occupied_seconds"], receipt_sha256=terminal.get("complete_sha256"),
               attach_seconds=terminal.get("attach_seconds"), teardown_seconds=terminal.get("teardown_seconds"),
               failure_stage=None if status == "completed" else terminal["phase"])
    if status != "completed":
        failure = directory / "model" / "failed.json"
        if failure.exists():
            row.update(worker_failure=read(failure), worker_failure_sha256=sha(failure))
        return row
    receipt = local.frontier.validate_case(job, directory, terminal)
    steps = job["steps"]
    require(receipt["runtime"] == record["runtime"]["worker_runtime"] and
            (receipt["rank"], receipt["alpha"], receipt["lora_lr"]) == (4, 16, .0003) and
            receipt["camera_head_calls"] == steps + 2 and receipt["provided_renderer_calls"] == 0 and
            receipt["diagnostic_camera_calls"] == 0 and len(receipt["losses"]) == steps and
            receipt["adam_state_counts"] == {f"prefix_{steps}": 192, f"suffix_{steps}": 192} and
            receipt["policy_arm"] == "Full10" and all(value == 0 for value in receipt["cache"].values()),
            f"Unexpected method or optimizer path: {job['id']}")
    packed = job["method"] == "PackedStorage"
    tapes = receipt["depth_storage_tapes"]
    require(receipt["direct_parameter_restore"] is packed and len(tapes) == (job["steps"] if packed else 0) and
            receipt["depth_backward"] == ("source_storage" if packed else "ordinary") and
            receipt["packed_projections"] == (dict(frozen_linear_elements=604422144,
                                                   packed_projection_modules=192,
                                                   persistent_weight_bytes_saved=1208844288,
                                                   fp32_factors_reinitialized=384) if packed else {}) and
            all(tape["native_views"] == 5 and tape["path"] in ("compressed", "dense_fallback", "zero") and
                (tape["path"] != "compressed" or
                 (tape["actual"] == [tape["forecast"]] and tape.get("native_unpacks", 0) > 0)) for tape in tapes),
            f"Unexpected storage path: {job['id']}")
    update_profile = receipt.pop("update_profile", None)
    require(job["profile"] == "clean" or update_profile is not None, f"Missing diagnostic record: {job['id']}")
    if update_profile is not None:
        relative = Path("traces") / f"{job['id']}.json"
        seal(PUBLIC / relative, update_profile)
        row.update(trace_path=relative.as_posix(), trace_sha256=sha(PUBLIC / relative))
    row.update(receipt)
    return row


def validate_matching(rows):
    prior_by_window = {}
    prior_by_cell = {}
    for row in rows:
        if row["status"] != "completed":
            continue
        prior = prior_by_window.setdefault(row["slug"], row)
        shared_steps = min(prior["steps"], row["steps"])
        require(prior["view_permutations"][:shared_steps] == row["view_permutations"][:shared_steps],
                f"View schedules differ: {row['id']}")
        if row["steps"] > prior["steps"]:
            prior_by_window[row["slug"]] = row
        key = (row["slug"], row["deployment"])
        if key in prior_by_cell:
            other = prior_by_cell[key]
            row["trace_clean_checks"] = other["trace_clean_checks"] = dict(
                matched_view_permutations=True, matched_losses=row["losses"] == other["losses"],
                matched_native_prediction_arrays=row["output_sha256"] == other["output_sha256"],
                matched_readout_arrays=row["readouts_array_sha256"] == other["readouts_array_sha256"])
        prior_by_cell[key] = row


def publish(rows):
    validate_matching(rows)
    complete = all(row["status"] in local.STATUS for row in rows)
    snapshot = dict(study_sha256=sha(REGISTER), complete=complete, rows=rows)
    update_public(PUBLIC / "rows.json", snapshot)
    if complete:
        seal(PUBLIC / "queue_complete.json", dict(study_sha256=sha(REGISTER), rows_sha256=sha(PUBLIC / "rows.json"),
                                                  counts=dict(Counter(row["status"] for row in rows))))
    qualified = PUBLIC / "first_live_pair_qualification.json"
    if not qualified.exists():
        groups = {}
        for row in rows:
            if row["status"] == "completed":
                groups.setdefault((row["slug"], row["steps"]), []).append(row)
        for (slug, steps), pair in groups.items():
            if len(pair) == 4:
                seal(qualified, dict(study_sha256=sha(REGISTER), slug=slug, steps=steps,
                                     matched_permutations=steps,
                                     receipts={row["id"]: row["receipt_sha256"] for row in pair},
                                     trace_clean_checks={row["deployment"]: row["trace_clean_checks"] for row in pair}))
                print(local.utc(), "QUALIFIED FIRST LIVE PAIR", slug, steps, flush=True)
                break


def run(record, collect_only):
    workers = {job["deployment"]: WORKER for job in record["jobs"]}
    with patch.multiple(local, REGISTER=REGISTER, STUDY=STUDY, PRIVATE=PRIVATE, WORKERS=workers,
                        shard_path=lambda _: Path(record["original_shard"]["path"])):
        rows = [collect_job(job, record) for job in record["jobs"]]
        publish(rows)
        if collect_only:
            return
        local.frontier.observe_quiet()
        runtime = local.runtime_check(record)
        for index, job in enumerate(record["jobs"]):
            if (PRIVATE / "PAUSE").exists():
                break
            _, status = local.terminal_for(job)
            if status in ("active", "cleanup_required"):
                local.recover(job)
                rows[index] = collect_job(job, record)
                publish(rows)
                _, status = local.terminal_for(job)
            if status != "pending":
                continue
            status, cleanup_error = local.run_attempt(job, record, runtime)
            rows[index] = collect_job(job, record)
            publish(rows)
            require(not cleanup_error and status not in ("method_error", "infrastructure_error"),
                    f"Inspect {job['id']} before continuing: {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run", "collect"))
    args = parser.parse_args()
    with local.frontier.host_lock():
        record = registration()
        if args.action == "register":
            require(not (PRIVATE / "cases").exists(), "Cannot register after local attempts exist")
            seal(REGISTER, record)
            stamp = PUBLIC / "registration_receipt.json"
            if not stamp.exists():
                seal(stamp, dict(registered_utc=local.utc(), study_sha256=sha(REGISTER), scheduled_jobs=36))
            print("REGISTERED", sha(REGISTER), flush=True)
        else:
            require(read(REGISTER) == record and
                    read(PUBLIC / "registration_receipt.json")["study_sha256"] == sha(REGISTER),
                    "Registration source or design changed")
            run(record, args.action == "collect")


if __name__ == "__main__":
    main()
