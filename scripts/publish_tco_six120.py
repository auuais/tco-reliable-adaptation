"""Verify a sealed cohort and export its release-safe metric and receipt fields."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
STUDY = Path("manifests/tco_six120_v1.json")
RESULTS = Path("results/tco_six120_v1")
PUBLIC = RESULTS / "public"
RECOVERY = RESULTS / "supplemental_recovery"
DATASETS = ("kitti", "argoverse2", "arkitscenes", "scenenn", "sun3d", "tum_rgbd")
METHODS = {"Full10", "PackedStorage10", "AdaptiveStep8"}
STUDY_FIELDS = (
    "study", "registered_utc", "workers", "runtime", "seed", "order_seed", "windows_per_dataset",
    "allocation_cap_mib", "watchdog_seconds", "teardown_reserve_seconds", "rental_compute_usd",
    "evaluation", "order", "timings", "scoring", "analysis",
)
WINDOW_FIELDS = (
    "slug", "site_group", "recording", "frames", "raster", "input_sha256", "reference_sha256",
    "input_file_sha256", "reference_file_sha256", "processed_rgb_sha256", "valid_reference_points_per_view",
)
ROW_FIELDS = (
    "dataset", "slug", "site_group", "recording", "dataset_manifest_sha256", "id",
    "deployment", "window_ordinal", "within_block_position", "status", "score_status",
    "seed", "raster", "input_sha256", "reference_sha256", "input_file_sha256",
    "reference_file_sha256", "predictions_sha256", "start_sha256", "terminal_sha256",
    "receipt_sha256", "score_sha256", "gate_prediction_sha256", "valid_reference_points_per_view",
    "completed_adam_updates", "readout_update", "allocation_retries", "oom_count",
    "cold_seconds", "scene_seconds", "occupied_seconds", "supplied_scene_seconds",
    "peak_allocated", "peak_reserved", "supplied_peak_allocated", "supplied_peak_reserved",
)


def read(path):
    payload = (ROOT / path).read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def select(row, fields):
    return {field: row[field] for field in fields if field in row}


def write_public(path, result):
    payload = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path = ROOT / PUBLIC / path
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Published record already differs from source at {path.name}")
        return
    path.write_bytes(payload)


def registration():
    directory = STUDY.with_suffix("")
    study, study_sha = read(STUDY)
    roster, roster_sha = read(directory / "all_dataset_manifest_pins.json")
    tum, tum_sha = read(directory / "tum_user_amendment.json")
    intake, intake_sha = read(directory / "arkitscenes_intake_amendment.json")
    if (any(record["study_sha256"] != study_sha for record in (roster, tum, intake))
            or roster["tum_amendment_sha256"] != tum_sha or set(roster["datasets"]) != set(DATASETS)):
        raise ValueError("The six-dataset roster or its amendments differ from the frozen study")
    datasets = {}
    for name, entry in roster["datasets"].items():
        shard, shard_sha = read(directory / f"{name}.json")
        if shard_sha != entry["shard"]["sha256"] or shard["study_sha256"] != study_sha or shard["dataset"] != name:
            raise ValueError(f"Invalid frozen window shard for {name}")
        datasets[name] = {
            **select(entry, ("windows", "launches", "recordings", "physical_site_groups", "position_counts", "raw_rgb_unique")),
            **select(shard, ("registered_utc", "gt_protocol")),
            "manifest_sha256": shard_sha,
            "release_sha256": shard["release"]["sha256"],
            "schedule": [[select(window, WINDOW_FIELDS), methods] for window, methods in shard["schedule"]],
        }
    code = {}
    for script, record in tum["code"].items():
        archive = directory / "registered_source_v1" / Path(script).name
        old = hashlib.sha256((ROOT / archive).read_bytes()).hexdigest()
        new = hashlib.sha256((ROOT / script).read_bytes()).hexdigest()
        if old != record["original"]["sha256"] or new != record["amended_sha256"] or old != study["pins"][script]:
            raise ValueError(f"Protocol source no longer matches its original or amended pin for {script}")
        code[script] = {"archived_source": archive.as_posix(), "original_sha256": old, "amended_sha256": new}
    return {
        "original_sha256": {"study": study_sha, "roster": roster_sha, "tum_amendment": tum_sha, "arkitscenes_intake": intake_sha},
        "study": select(study, STUDY_FIELDS),
        "registered_dependency_sha256": study["pins"],
        "roster": select(roster, ("finalized_utc", "launches", "windows", "distinct_raw_and_resized_rgb_views")),
        "tum_amendment": {**select(tum, ("amended_utc", "dataset", "eligibility", "inference")), "code": code},
        "arkitscenes_intake": select(intake, (
            "amended_utc", "original_attempt_occupied_seconds", "original_attempt_status", "original_frames",
            "revised_frames", "frame_overlap", "included_in_planned_denominator", "scored_original_geometry",
            "shared_physical_sites", "rationale",
        )),
        "datasets": datasets,
    }


def public_row(row):
    out = select(row, ROW_FIELDS)
    if row.get("geometry"):
        out["geometry"] = {
            camera: select(row["geometry"][camera], ("accuracy_mm", "completeness_mm", "emitted_points", "valid_points"))
            for camera in ("supplied", "native") if camera in row["geometry"]
        }
    if row.get("decision"):
        out["decision"] = select(row["decision"], ("stop_at_8", "reason", "score", "threshold", "supported_pairs"))
    if row.get("gate_timings"):
        out["gate_timings"] = select(row["gate_timings"], ("total_seconds",))
    return out


def cohort(dataset):
    study, study_sha = read(STUDY)
    roster, roster_sha = read(STUDY.with_suffix("") / "all_dataset_manifest_pins.json")
    manifest, manifest_sha = read(STUDY.with_suffix("") / (dataset + ".json"))
    predictions, predictions_sha = read(RESULTS / dataset / "predictions.json")
    rows, rows_sha = read(RESULTS / dataset / "rows.json")
    expected = [(window["slug"], method) for window, methods in manifest["schedule"] for method in methods]
    expected_count = study["windows_per_dataset"] * len(METHODS)
    if (
        roster["study_sha256"] != study_sha
        or roster["datasets"][dataset]["shard"]["sha256"] != manifest_sha
        or any(record["study_sha256"] != study_sha for record in (manifest, predictions, rows))
        or any(record["dataset"] != dataset for record in (manifest, predictions, rows))
        or any(record["dataset_manifest_sha256"] != manifest_sha for record in (predictions, rows))
        or rows["predictions_sha256"] != predictions_sha
        or len(expected) != expected_count
        or len(set(expected)) != expected_count
        or set(method for _, method in expected) != METHODS
    ):
        raise ValueError(f"Broken registration or seal for {dataset}")
    for record in (predictions, rows):
        observed = [(row["slug"], row["deployment"]) for row in record["rows"]]
        if observed != expected:
            raise ValueError(f"Outcome order differs from the registered schedule for {dataset}")
    if [r["id"] for r in predictions["rows"]] != [r["id"] for r in rows["rows"]]:
        raise ValueError(f"Score and prediction rows differ for {dataset}")
    return {
        "dataset": dataset,
        "source_support_protocol": manifest["gt_protocol"],
        "original_sha256": {
            "study": study_sha, "roster": roster_sha, "dataset_manifest": manifest_sha,
            "predictions": predictions_sha, "rows": rows_sha,
        },
        "rows": [public_row(row) for row in rows["rows"]],
    }


def verify_recovery_dispatch():
    directory = STUDY.with_suffix("")
    path = directory / "supplemental_recovery_dispatch_amendment.json"
    if not (ROOT / path).is_file():
        return
    dispatch, _ = read(path)
    executor, executor_sha = read(directory / "supplemental_recovery_executor.json")
    _, protocol_sha = read(directory / "supplemental_recovery_protocol.json")
    if (dispatch["executor_sha256"] != executor_sha or dispatch["protocol_sha256"] != protocol_sha
            or executor["protocol_sha256"] != protocol_sha or dispatch["first_recovery_attempt_started"]):
        raise ValueError("Supplemental dispatch differs from the frozen recovery protocol")
    pins = {
        "scripts/run_tco_six120_recovery_ordered.py": dispatch["code_sha256"],
        "scripts/run_tco_six120_recovery.py": executor["code_sha256"],
        "scripts/run_tco_six120_queue.py": executor["queue_sha256"],
    }
    for path, expected in pins.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Supplemental recovery source differs from its frozen byte hash: {path}")


def check_aggregate(summary, protocol):
    if (
        summary["study_sha256"] != protocol["original_sha256"]["study"]
        or summary["tum_amendment_sha256"] != protocol["original_sha256"]["tum_amendment"]
        or summary["unavailable_datasets"]
        or set(summary["datasets"]) != set(DATASETS)
        or summary["planned_window_count"] != protocol["roster"]["windows"]
        or summary["planned_deployments"] != protocol["roster"]["launches"]
        or not summary["cross_dataset_comparisons"]
    ):
        raise ValueError("Aggregate is incomplete or its registration differs from the release")
    for name, stats in summary["datasets"].items():
        output, _ = read(PUBLIC / f"{name}.json")
        if stats["scores_sha256"] != output["original_sha256"]["rows"]:
            raise ValueError(f"Aggregate differs from released score provenance for {name}")


def export_aggregate():
    summary, summary_sha = read(RESULTS / "summary.json")
    protocol, _ = read(PUBLIC / "registration.json")
    check_aggregate(summary, protocol)
    report = (ROOT / RESULTS / "report.md").read_bytes()
    summary["arkitscenes_intake_amendment"] = protocol["arkitscenes_intake"]
    summary["original_sha256"] = {"summary": summary_sha, "report": hashlib.sha256(report).hexdigest()}
    path = ROOT / PUBLIC / "report.md"
    if path.exists() and path.read_bytes() != report:
        raise ValueError("Released first-pass report differs from the sealed report")
    write_public("summary.json", summary)
    path.write_bytes(report)


def check_recovery_plan(plan, protocol):
    directory = STUDY.with_suffix("")
    _, protocol_sha = read(directory / "supplemental_recovery_protocol.json")
    _, executor_sha = read(directory / "supplemental_recovery_executor.json")
    if (plan["first_study_sha256"] != protocol["original_sha256"]["study"]
            or plan["protocol_sha256"] != protocol_sha or plan["executor_sha256"] != executor_sha
            or set(plan["groups"]) != set(DATASETS)):
        raise ValueError("Recovery schedule differs from the frozen protocol")
    for name, group in plan["groups"].items():
        source, _ = read(PUBLIC / f"{name}.json")
        eligibility, eligibility_sha = read(RESULTS / name / "recovery_eligibility.json")
        failures = {}
        for row in source["rows"]:
            if row["status"] != "completed":
                failures.setdefault(row["slug"], {})[row["deployment"]] = row["status"]
        expected = [[window["slug"], methods[1:] + methods[:1]]
                    for window, methods in protocol["datasets"][name]["schedule"] if window["slug"] in failures]
        if (group["schedule"] != expected or group["failures"] != failures
                or failures != eligibility["eligible_first_pass_failures"]
                or group["eligibility_sha256"] != eligibility_sha
                or group["first_predictions_sha256"] != eligibility["prediction_sha256"]
                or group["first_predictions_sha256"] != source["original_sha256"]["predictions"]
                or group["original_shard_sha256"] != source["original_sha256"]["dataset_manifest"]):
            raise ValueError(f"Recovery eligibility or registered rotation differs for {name}")


def export_recovery_plan():
    source, sha = read(STUDY.with_suffix("") / "supplemental_recovery_schedule.json")
    protocol, _ = read(PUBLIC / "registration.json")
    plan = select(source, ("first_study_sha256", "protocol_sha256", "executor_sha256"))
    plan["original_schedule_sha256"] = sha
    plan["groups"] = {
        name: {
            "failures": group["failures"],
            "schedule": [[window["slug"], methods] for window, methods in group["schedule"]],
            **{f"{key}_sha256": group[key]["sha256"] for key in ("original_shard", "eligibility", "first_predictions")},
        }
        for name, group in source["groups"].items()
    }
    check_recovery_plan(plan, protocol)
    write_public("recovery_schedule.json", plan)


def check_recovery_outcomes(dataset, output, plan):
    group = plan["groups"][dataset]
    roster = [(slug, method) for slug, methods in group["schedule"] for method in methods]
    original, _ = read(PUBLIC / f"{dataset}.json")
    first = {(row["slug"], row["deployment"]): row for row in original["rows"]}
    rows = output["rows"]
    if (output["dataset"] != dataset or output["original_sha256"]["schedule"] != plan["original_schedule_sha256"]
            or not roster or [(row["slug"], row["deployment"]) for row in rows] != roster):
        raise ValueError(f"Recovery outcomes differ from the frozen schedule for {dataset}")
    for key, row in zip(roster, rows, strict=True):
        prior = first[key]
        fields = ("input_sha256", "input_file_sha256", "reference_sha256", "reference_file_sha256", "seed", "raster")
        if row["id"] != prior["id"] + "_recovery" or any(row[field] != prior[field] for field in fields):
            raise ValueError(f"Recovery input or original deployment identity changed for {key}")


def export_recovery_cohort(dataset):
    plan, _ = read(PUBLIC / "recovery_schedule.json")
    path = RECOVERY / dataset
    predictions, predictions_sha = read(path / "predictions.json")
    scores, scores_sha = read(path / "rows.json")
    shard, shard_sha = read(STUDY.with_suffix("") / "supplemental_recovery" / f"{dataset}.json")
    schedule_sha = plan["original_schedule_sha256"]
    if (scores["schedule_sha256"] != schedule_sha or predictions["study_sha256"] != schedule_sha
            or shard["recovery_manifest_sha256"] != schedule_sha or predictions["dataset_manifest_sha256"] != shard_sha
            or scores["predictions_sha256"] != predictions_sha or predictions["dataset"] != dataset
            or [row["id"] for row in scores["rows"]] != [row["id"] for row in predictions["rows"]]):
        raise ValueError(f"Recovery scores do not link to the frozen prediction and input seals for {dataset}")
    output = {
        "dataset": dataset,
        "original_sha256": {"schedule": schedule_sha, "shard": shard_sha, "predictions": predictions_sha, "rows": scores_sha},
        "rows": [public_row(row) for row in scores["rows"]],
    }
    check_recovery_outcomes(dataset, output, plan)
    write_public(f"recovery/{dataset}.json", output)
    print(f"Verified and exported {len(output['rows'])} scheduled recovery outcomes for {dataset}")


def check_recovery_summary(summary, plan, aggregate):
    if (summary["schedule_sha256"] != plan["original_schedule_sha256"]
            or summary["first_attempt_report_sha256"] != aggregate["original_sha256"]["report"]
            or set(summary["summary"]) != set(DATASETS)):
        raise ValueError("Recovery summary does not link to the original report and recovery schedule")
    for name, cohort in summary["summary"].items():
        schedule = plan["groups"][name]["schedule"]
        if cohort["eligible_windows"] != len(schedule) or [w["slug"] for w in cohort["windows"]] != [slug for slug, _ in schedule]:
            raise ValueError(f"Recovery summary omits or reorders registered windows for {name}")
        if not schedule:
            if cohort["all_three_scored"] or cohort["model_outcomes"] or cohort["observed_occupied_seconds"]:
                raise ValueError(f"Empty recovery cohort has reported outcomes for {name}")
            continue
        output, _ = read(PUBLIC / "recovery" / f"{name}.json")
        check_recovery_outcomes(name, output, plan)
        rows = {(row["slug"], row["deployment"]): row for row in output["rows"]}
        failures = plan["groups"][name]["failures"]
        scored_triplets = 0
        for window in cohort["windows"]:
            original_failure = failures[window["slug"]]
            recovered = [method for method in original_failure if rows[window["slug"], method]["score_status"] == "scored"]
            full = all(rows[window["slug"], method]["score_status"] == "scored" for method in METHODS)
            if (window["first_missing_methods"] != original_failure or window["recovered_geometry"] != recovered
                    or window["all_three_scored"] != full):
                raise ValueError(f"Recovery summary misstates recovery scope or coverage for {window['slug']}")
            scored_triplets += full
            for method in METHODS:
                row = rows[window["slug"], method]
                if window["model_status"][method] != row["status"] or window["score_status"][method] != row["score_status"]:
                    raise ValueError(f"Recovery summary changes outcomes for {window['slug']}/{method}")
        occupied = math.fsum(row.get("occupied_seconds") or 0 for row in rows.values())
        if (cohort["all_three_scored"] != scored_triplets
                or Counter(row["status"] for row in rows.values()) != cohort["model_outcomes"]
                or not math.isclose(occupied, cohort["observed_occupied_seconds"], abs_tol=1e-9)):
            raise ValueError(f"Recovery summary changed aggregate coverage or runtime for {name}")


def export_recovery_summary():
    source, sha = read(RECOVERY / "summary.json")
    plan, _ = read(PUBLIC / "recovery_schedule.json")
    aggregate, _ = read(PUBLIC / "summary.json")
    output = select(source, ("schedule_sha256", "summary"))
    output["first_attempt_report_sha256"] = source["first_attempt_report"]["sha256"]
    output["original_summary_sha256"] = sha
    check_recovery_summary(output, plan, aggregate)
    write_public("recovery/summary.json", output)


def verify_public(dataset=None):
    protocol, _ = read(PUBLIC / "registration.json")
    records = protocol["datasets"]
    expected_count = protocol["study"]["windows_per_dataset"]
    if set(records) != set(DATASETS) or sum(record["windows"] for record in records.values()) != protocol["roster"]["windows"]:
        raise ValueError("Released window roster is incomplete")
    for script, hashes in protocol["tum_amendment"]["code"].items():
        for path, key in ((script, "amended_sha256"), (hashes["archived_source"], "original_sha256")):
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != hashes[key]:
                raise ValueError(f"Released source differs from its frozen byte hash: {path}")
    count = 0
    for name in (dataset,) if dataset else DATASETS:
        record = records[name]
        path = PUBLIC / f"{name}.json"
        if len(record["schedule"]) != expected_count or any(set(methods) != METHODS for _, methods in record["schedule"]):
            raise ValueError(f"Wrong released schedule for {name}")
        if not dataset and not (ROOT / path).is_file():
            continue
        output, _ = read(path)
        hashes = output["original_sha256"]
        expected = [(window["slug"], method) for window, methods in record["schedule"] for method in methods]
        observed = [(row["slug"], row["deployment"]) for row in output["rows"]]
        if (output["dataset"] != name or hashes["study"] != protocol["original_sha256"]["study"]
                or hashes["roster"] != protocol["original_sha256"]["roster"]
                or hashes["dataset_manifest"] != record["manifest_sha256"] or expected != observed
                or not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes.values())):
            raise ValueError(f"Released outcomes disagree with the frozen roster and linkage for {name}")
        count += len(observed)
    if not count:
        raise ValueError("No released cohorts to verify")
    verify_recovery_dispatch()
    if (ROOT / PUBLIC / "summary.json").is_file():
        summary, _ = read(PUBLIC / "summary.json")
        check_aggregate(summary, protocol)
        if hashlib.sha256((ROOT / PUBLIC / "report.md").read_bytes()).hexdigest() != summary["original_sha256"]["report"]:
            raise ValueError("Released aggregate report bytes differ from their sealed SHA-256")
    recovery_count = 0
    if (ROOT / PUBLIC / "recovery_schedule.json").is_file():
        plan, _ = read(PUBLIC / "recovery_schedule.json")
        check_recovery_plan(plan, protocol)
        for name in DATASETS:
            path = PUBLIC / "recovery" / f"{name}.json"
            if (ROOT / path).is_file():
                output, _ = read(path)
                check_recovery_outcomes(name, output, plan)
                recovery_count += len(output["rows"])
        if (ROOT / PUBLIC / "recovery/summary.json").is_file():
            recovery, _ = read(PUBLIC / "recovery/summary.json")
            aggregate, _ = read(PUBLIC / "summary.json")
            check_recovery_summary(recovery, plan, aggregate)
    print(f"Verified the public schedule and linkage for {count} first-pass and {recovery_count} recovery outcomes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=DATASETS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--registration", action="store_true", help="Export the frozen window roster")
    mode.add_argument("--aggregate", action="store_true", help="Export the final first-pass aggregate")
    mode.add_argument("--recovery-plan", action="store_true", help="Export the supplemental recovery schedule")
    mode.add_argument("--recovery", action="store_true", help="Export a supplemental recovery cohort")
    mode.add_argument("--recovery-summary", action="store_true", help="Export the complete supplemental recovery summary")
    mode.add_argument("--verify-public", action="store_true", help="Check the public release without local packets")
    args = parser.parse_args()
    if args.verify_public:
        verify_public(args.dataset)
        return
    if args.registration:
        if args.dataset:
            parser.error("registration covers all six datasets")
        write_public("registration.json", registration())
        return
    if args.aggregate:
        if args.dataset:
            parser.error("the first-pass aggregate covers all six datasets")
        export_aggregate()
        return
    if args.recovery_plan:
        if args.dataset:
            parser.error("the supplemental recovery plan covers all six datasets")
        export_recovery_plan()
        return
    if args.recovery_summary:
        if args.dataset:
            parser.error("the supplemental recovery summary covers the full schedule")
        export_recovery_summary()
        return
    if args.recovery:
        if not args.dataset:
            parser.error("select a cohort for supplemental recovery export")
        export_recovery_cohort(args.dataset)
        return
    if not args.dataset:
        parser.error("select a cohort or choose an export or verification option")
    result = cohort(args.dataset)
    write_public(f"{args.dataset}.json", result)
    print(f"Verified and exported {len(result['rows'])} scheduled outcomes for {args.dataset}")


if __name__ == "__main__":
    main()
