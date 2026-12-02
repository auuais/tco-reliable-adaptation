"""Run the frozen supplemental pass without changing first-attempt evidence."""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import time
from unittest.mock import patch

import run_tco_six120 as main_run
import score_tco_six120 as scoring
from run_tco_final_ln_local import utc
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_six120_protocol import (METHODS, NUMBER_OF_DATASETS, PRIVATE, PUBLIC, REGISTER, STUDY, jobs_for, pin, require)


STUDY_DIR = REGISTER.with_suffix("")
PROTOCOL = STUDY_DIR / "supplemental_recovery_protocol.json"
EXECUTOR = STUDY_DIR / "supplemental_recovery_executor.json"
MANIFEST = STUDY_DIR / "supplemental_recovery_schedule.json"
OUTPUT = PUBLIC / "supplemental_recovery"
WORK = PRIVATE / "supplemental_recovery"
LABEL = f"{STUDY}-recovery"


def recovery_jobs(dataset, schedule):
    for job in jobs_for(dataset, schedule):
        yield dict(job, id=job["id"] + "_recovery", pass_name="supplemental_recovery")


@contextmanager
def workspace():
    with patch.multiple(main_run, STUDY=LABEL, REGISTER=MANIFEST, PRIVATE=WORK, PUBLIC=OUTPUT,
                        shard_path=lambda dataset: STUDY_DIR / "supplemental_recovery" / (dataset + ".json"),
                        jobs_for=recovery_jobs):
        yield


def frozen_schedule(study):
    selectors = main_run.dataset_selectors(study)
    require(len(selectors) == NUMBER_OF_DATASETS, "Six datasets must finish the first attempt")
    groups = {}
    for dataset in selectors:
        shard = main_run.read_shard(dataset)
        source = PUBLIC / dataset / "predictions.json"
        eligible_file = source.with_name("recovery_eligibility.json")
        eligible = read(eligible_file)
        predictions = read(source)
        require(eligible["prediction_sha256"] == sha(source) and eligible["optional_recovery_protocol_sha256"] == sha(PROTOCOL)
                and predictions["dataset_manifest_sha256"] == sha(main_run.shard_path(dataset)), f"Bad seal for {dataset}")
        failures = {}
        for row in predictions["rows"]:
            if row["status"] != "completed":
                failures.setdefault(row["slug"], {}).update({row["deployment"]: row["status"]})
        require(failures == eligible["eligible_first_pass_failures"], f"Eligibility changed: {dataset}")
        schedule = [[row, methods[1:] + methods[:1]] for row, methods in shard["schedule"] if row["slug"] in failures]
        groups[dataset] = dict(first_predictions=pin(source), eligibility=pin(eligible_file), failures=failures,
                               original_shard=pin(main_run.shard_path(dataset)), packets=shard["packets"],
                               gt_protocol=shard["gt_protocol"], dataset=dataset, schedule=schedule)
    record = dict(first_study_sha256=sha(REGISTER), protocol_sha256=sha(PROTOCOL), executor_sha256=sha(EXECUTOR), groups=groups)
    seal(MANIFEST, record)
    return groups


def scored_rows(dataset, predictions, prepared):
    data = read(predictions)
    tasks = [row for row in data["rows"] if row["status"] == "completed"]
    score_dir = WORK / "scores" / dataset
    with main_run.frontier.host_lock(), patch.multiple(scoring, PRIVATE=WORK, STUDY=LABEL):
        scoring.launch(dataset, tasks, predictions, Path(prepared), score_dir)
    rows = []
    for row in data["rows"]:
        if row["status"] != "completed":
            rows.append(dict(row, score_status="prediction_missing"))
            continue
        file = score_dir / f'{row["id"]}.json'
        score = read(file)
        require(score["id"] == row["id"] and score["model_receipt_sha256"] == row["receipt_sha256"],
                f"Supplemental score differs from receipt: {file}")
        rows.append(dict(row, score_status=score["status"], score_sha256=sha(file), geometry=score.get("geometry"),
                         score_error=score.get("error")))
    seal(predictions.with_name("rows.json"), dict(schedule_sha256=sha(MANIFEST), predictions_sha256=sha(predictions), rows=rows))
    return rows


def run_dataset(study, dataset, shard):
    with workspace():
        # Honor the primary pause between datasets. The recovery namespace
        # has its own PAUSE for a boundary within a dataset.
        if (PRIVATE / "PAUSE").exists():
            return None
        seal(main_run.shard_path(dataset), dict(shard, recovery_manifest_sha256=sha(MANIFEST)))
        main_run.launch_shard(study, shard, None)
        completed = main_run.collect(shard, require_finished=True)
    predictions = OUTPUT / dataset / "predictions.json"
    seal(predictions, completed)
    return scored_rows(dataset, predictions, shard["packets"])


def summarize(groups, rows_by_dataset):
    summary = {}
    for dataset, shard in groups.items():
        rows = rows_by_dataset[dataset]
        windows = []
        for window, _ in shard["schedule"]:
            slug = window["slug"]
            cases = {r["deployment"]: r for r in rows if r["slug"] == slug}
            require(set(cases) == set(METHODS), f"Supplemental cohort lacks one or more scheduled outcomes: {slug}")
            first_failed = shard["failures"][slug]
            recovered = [method for method in first_failed if cases[method]["score_status"] == "scored"]
            windows.append(dict(slug=slug, room=window["room"], physical_site=str(window["site_group"]),
                                first_missing_methods=first_failed, recovered_geometry=recovered,
                                model_status={method: row["status"] for method, row in cases.items()},
                                score_status={method: row["score_status"] for method, row in cases.items()},
                                all_three_scored=all(row["score_status"] == "scored" for row in cases.values())))
        summary[dataset] = dict(eligible_windows=len(windows), all_three_scored=sum(w["all_three_scored"] for w in windows),
                                model_outcomes=dict(Counter(row["status"] for row in rows)),
                                observed_occupied_seconds=sum((row.get("occupied_seconds") or 0) for row in rows),
                                windows=windows)
    seal(OUTPUT / "summary.json", dict(schedule_sha256=sha(MANIFEST), first_attempt_report=pin(PUBLIC / "report.md"), summary=summary))
    print(utc(), "Supplemental recovery done", OUTPUT / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-first-pass", action="store_true")
    args = parser.parse_args()
    require(read(EXECUTOR)["code_sha256"] == sha(Path(__file__)) and read(EXECUTOR)["protocol_sha256"] == sha(PROTOCOL),
            "Supplemental executor differs from the pre-score registration")
    while args.wait_for_first_pass and not (PUBLIC / "report.md").is_file():
        if (PRIVATE / "PAUSE").exists():
            return
        time.sleep(45)
    require((PUBLIC / "report.md").is_file(), "Seal the first-attempt study report before supplemental recovery")
    study = main_run.read_study()
    groups = frozen_schedule(study)
    rows_by_dataset = {}
    for dataset, shard in groups.items():
        if (PRIVATE / "PAUSE").exists():
            return
        if not shard["schedule"]:
            rows_by_dataset[dataset] = []
            continue
        output = OUTPUT / dataset / "rows.json"
        rows_by_dataset[dataset] = read(output)["rows"] if output.is_file() else run_dataset(study, dataset, shard)
        if rows_by_dataset[dataset] is None:
            return
    summarize(groups, rows_by_dataset)


if __name__ == "__main__":
    main()
