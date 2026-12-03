"""Run and score the frozen local 120-window paired forty-update study."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import run_tco_six120 as runner
from run_tco_six120_queue import ORDER
import score_tco_six120 as scoring
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_six120_protocol import REGISTER as ORIGINAL
from tco_six120_protocol import checked_file, pin, require


STUDY = "tco_six120_forty_v1"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = Path("E:/ResearchData/TCO/runs") / STUDY
ELIGIBILITY = PUBLIC / "retry" / "eligibility.json"
WORKER = "scripts/tco_frontier_40step_worker.py"
ARMS = ("PackedStorage40", "NativeTCO40")


def register():
    study = runner.read_study()
    enrollment = ORIGINAL.with_suffix("") / "all_dataset_manifest_pins.json"
    roster = read(enrollment)["datasets"]
    require(set(roster) == set(ORDER) == set(runner.dataset_selectors(study)), "Original roster differs")
    groups = {}
    for dataset_index, name in enumerate(ORDER):
        original_shard = roster[name]["shard"]
        require(checked_file(original_shard) == runner.shard_path(name), f"Original shard path differs: {name}")
        shard = runner.read_shard(name)
        schedule = [[room, list(ARMS if (dataset_index + index) % 2 == 0 else ARMS[::-1])]
                    for index, (room, _) in enumerate(shard["schedule"])]
        require(len({room["slug"] for room, _ in schedule}) == len(schedule) == 20, f"Invalid case count: {name}")
        groups[name] = dict(schedule=schedule, packets=shard["packets"], gt_protocol=shard["gt_protocol"],
                            original_shard=original_shard)
    extra = (WORKER, Path(__file__).relative_to(ROOT).as_posix(), "scripts/run_tco_six120_queue.py")
    return dict(study=STUDY, original_study=pin(ORIGINAL), original_enrollment=pin(enrollment),
                groups=groups, dataset_dispatch_order=list(ORDER), private_root=PRIVATE.as_posix(),
                case_count=120, first_attempt_count=240, seed=runner.SEED, steps=40, readout_update=40,
                runtime=study["runtime"], pins=study["pins"] | {item: sha(ROOT / item) for item in extra},
                occupied_limit_seconds=runner.BUDGET_SECONDS, teardown_reserve_seconds=runner.CLEANUP_SECONDS,
                cap_mib=8960, rental_compute_usd=0,
                arm_order="Alternate arms by frozen window ordinal and dataset index; ten per position per dataset",
                retry_policy="After all first passes, repeat both arms once in reversed order only if either first "
                             "attempt has model status timeout. Preserve all initial attempts. No replacements.")


def jobs(dataset, group, phase, eligible):
    for ordinal, (window, order) in enumerate(group["schedule"], 1):
        if phase == "retry":
            if window["slug"] not in eligible:
                continue
            order = order[::-1]
        for position, deployment in enumerate(order, 1):
            policy = "Full40" if deployment == "NativeTCO40" else deployment
            yield dict(window, id=f'six120forty_{dataset}_{window["slug"]}_{deployment}_{phase}',
                       dataset=dataset, cohort=dataset, batch="fresh", phase="resource", profile="clean",
                       arm=policy, method=deployment, deployment=deployment, seed=runner.SEED,
                       model_worker_sha256=sha(ROOT / WORKER), steps=40, readout_update=40,
                       window_ordinal=ordinal, within_block_position=position, pass_name=phase)


def verify_completed(job, directory, terminal):
    receipt = runner.frontier.validate_case(job, directory, terminal)
    require(receipt["steps"] == receipt["readout_update"] == receipt["completed_adam_updates"] == 40,
            f"Effective horizon mismatch: {job['id']}")
    packed = job["deployment"] == "PackedStorage40"
    require(receipt["direct_parameter_restore"] is packed and
            receipt["depth_backward"] == ("source_storage" if packed else "ordinary") and
            receipt["adam_state_counts"] == {"prefix_40": 192, "suffix_40": 192} and
            receipt["camera_head_calls"] == 42 and receipt["provided_renderer_calls"] == 0 and
            receipt["diagnostic_camera_calls"] == 0 and receipt["policy_arm"] == "Full10",
            f"Native model path or optimizer mismatch: {job['id']}")
    tapes, projections = receipt["depth_storage_tapes"], receipt["packed_projections"]
    require(len(tapes) == (40 if packed else 0), f"Depth tape count differs: {job['id']}")
    require(projections == (dict(frozen_linear_elements=604422144, packed_projection_modules=192,
                                 persistent_weight_bytes_saved=1208844288, fp32_factors_reinitialized=384)
                            if packed else {}), f"Actual packing mismatch: {job['id']}")
    require(all(tape["native_views"] == 5 and tape["path"] in ("compressed", "dense_fallback", "zero") and
                (tape["path"] != "compressed" or
                 (tape["actual"] == [tape["forecast"]] and tape.get("native_unpacks", 0) > 0))
                for tape in tapes), f"Packed depth observations differ: {job['id']}")
    return receipt


def run_group(dataset, group, phase, eligible, runtime):
    work = PRIVATE / phase
    output = PUBLIC / ("retry" if phase == "retry" else "") / dataset
    scoped = REGISTER.with_suffix("") / phase / f"{dataset}.json"
    seal(scoped, dict(group, phase=phase, eligible=eligible, study_sha256=sha(REGISTER)))
    scheduled = list(jobs(dataset, group, phase, eligible))
    deploy_workers = dict.fromkeys(ARMS, WORKER)
    with patch.multiple(runner, REGISTER=REGISTER, STUDY=STUDY, PRIVATE=work,
                        WORKERS=deploy_workers, shard_path=lambda _: scoped,
                        jobs_for=lambda _dataset, _schedule: iter(scheduled)):
        pair = []
        for job in scheduled:
            if (PRIVATE / "PAUSE").exists():
                return False
            terminal, status = runner.terminal_for(job)
            if status in ("active", "cleanup_required"):
                runner.recover(job)
                terminal, status = runner.terminal_for(job)
            if status == "pending":
                status, cleanup_error = runner.run_attempt(job, group, runtime)
                require(not cleanup_error, f"Cleanup failed: {job['id']}")
                terminal, status = runner.terminal_for(job)
            if status == "completed":
                directory = runner.attempt_dir(job)
                receipt = verify_completed(job, directory, terminal)
                pair.append((receipt, pin(directory / "model" / "complete.json")))
            if job["within_block_position"] == 2:
                if len(pair) == 2:
                    require(pair[0][0]["view_permutations"] == pair[1][0]["view_permutations"],
                            f"Paired optimizer source permutations differ: {job['slug']}")
                    qualification = PUBLIC / "first_live_pair_qualification.json"
                    if phase == "first" and not qualification.exists():
                        seal(qualification, dict(study_sha256=sha(REGISTER), dataset=dataset, slug=job["slug"],
                                                 seed=job["seed"], matched_permutations=40,
                                                 receipts={receipt["deployment"]: source for receipt, source in pair}))
                        print(runner.utc(), "QUALIFIED FIRST LIVE PAIR", job["slug"], flush=True)
                pair.clear()
            if status == "method_error":
                raise RuntimeError(f"Investigate worker error before continuing: {job['id']}")
            if status == "infrastructure_error" and terminal["phase"] != "interrupted":
                raise RuntimeError(f"Investigate infrastructure error before continuing: {job['id']}")

        prediction = runner.collect(dict(group, dataset=dataset), require_finished=True)
        for job, row in zip(scheduled, prediction["rows"], strict=True):
            if row["status"] == "completed":
                receipt = read(runner.attempt_dir(job) / "model" / "complete.json")
                for key in ("policy_arm", "cap_mib", "camera_head_calls", "depth_backward", "packed_projections",
                            "direct_parameter_restore", "depth_storage_path_counts", "adam_state_counts"):
                    row[key] = receipt[key]

    predictions = output / "predictions.json"
    seal(predictions, prediction)
    score_dir = work / "scores" / dataset
    tasks = [row for row in prediction["rows"] if row["status"] == "completed"]
    with patch.multiple(scoring, PRIVATE=work, STUDY=STUDY):
        scoring.launch(dataset, tasks, predictions, Path(group["packets"]), score_dir)
    rows = []
    for row in prediction["rows"]:
        if row["status"] != "completed":
            rows.append(dict(row, score_status="prediction_missing"))
            continue
        path = score_dir / f'{row["id"]}.json'
        metric = read(path)
        require(metric["id"] == row["id"] and metric["model_receipt_sha256"] == row["receipt_sha256"],
                f"Score pin differs: {path}")
        rows.append(dict(row, score_status=metric["status"], score_sha256=sha(path),
                         geometry=metric.get("geometry"), score_error=metric.get("error")))
    seal(output / "rows.json", dict(study_sha256=sha(REGISTER), dataset=dataset, predictions_sha256=sha(predictions),
                                   dataset_manifest_sha256=sha(scoped), rows=rows))
    print(runner.utc(), "SEALED", phase, dataset, dict(Counter(row["score_status"] for row in rows)), flush=True)
    return True


def retry_eligibility():
    groups = {}
    for dataset in ORDER:
        path = PUBLIC / dataset / "rows.json"
        rows = read(path)["rows"]
        require(len(rows) == 40, f"Incomplete first pass: {dataset}")
        timeouts = {}
        for row in rows:
            if row["status"] == "timeout":
                timeouts.setdefault(row["slug"], []).append(row["deployment"])
        groups[dataset] = dict(first_rows=pin(path), timeout_arms=timeouts)
    return dict(study_sha256=sha(REGISTER), groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    args = parser.parse_args()
    with runner.frontier.host_lock():
        registration = register()
        if args.action == "register":
            seal(REGISTER, registration)
            print("REGISTERED", REGISTER, sha(REGISTER), flush=True)
            return
        require(read(REGISTER) == registration, "Registration differs from the frozen local study")
        runner.frontier.observe_quiet()
        with patch.object(runner, "REGISTER", REGISTER):
            runtime = runner.runtime_check(registration)
        for dataset in ORDER:
            if not run_group(dataset, registration["groups"][dataset], "first", {}, runtime):
                return
        eligibility = retry_eligibility()
        seal(ELIGIBILITY, eligibility)
        for dataset in ORDER:
            eligible = eligibility["groups"][dataset]["timeout_arms"]
            if not run_group(dataset, registration["groups"][dataset], "retry", eligible, runtime):
                return
        seal(PUBLIC / "queue_complete.json", dict(study_sha256=sha(REGISTER), eligibility_sha256=sha(ELIGIBILITY),
                                                 first_attempt_count=240, retry_attempt_count=2 * sum(
                                                     len(group["timeout_arms"]) for group in eligibility["groups"].values())))


if __name__ == "__main__":
    main()
