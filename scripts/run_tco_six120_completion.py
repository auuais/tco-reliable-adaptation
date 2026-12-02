"""Dispatch user-requested same-window completion attempts in a separate namespace."""

from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import run_tco_six120 as primary
from run_tco_six120_queue import ORDER
import run_tco_six120_recovery as supplemental
from run_tco_final_ln_local import utc
from tco_final_ln_protocol import read, seal, sha
from tco_six120_protocol import METHODS, PRIVATE, PUBLIC, REGISTER, STUDY, jobs_for, pin, require


STUDY_DIR = REGISTER.with_suffix("")
PROTOCOL = STUDY_DIR / "completion_only_protocol.json"
MANIFEST = STUDY_DIR / "completion_only_schedule.json"
WORK = PRIVATE / "completion_only"
OUTPUT = PUBLIC / "completion_only"
LABEL = f"{STUDY}-completion"


def completion_jobs(dataset, schedule):
    for job in jobs_for(dataset, schedule):
        yield dict(job, id=job["id"] + "_completion", pass_name="completion_only")


def delivery(path):
    windows = defaultdict(dict)
    for row in read(path)["rows"]:
        require(row["deployment"] not in windows[row["slug"]], f"Duplicate method in {path}")
        windows[row["slug"]][row["deployment"]] = row["score_status"]
    require(all(set(block) == set(METHODS) for block in windows.values()), f"Unmatched original block in {path}")
    return windows


def scored(block):
    return set(block) == set(METHODS) and all(status == "scored" for status in block.values())


def freeze(study):
    official = supplemental.OUTPUT / "summary.json"
    prior = read(official)
    require(prior["schedule_sha256"] == sha(supplemental.MANIFEST)
            and prior["first_attempt_report"]["sha256"] == sha(PUBLIC / "report.md"),
            "Prior benchmark reports have not sealed consistently")
    require(set(primary.dataset_selectors(study)) == set(ORDER) == set(prior["summary"]), "Incomplete original roster")
    groups = {}
    for name in ORDER:
        shard = primary.read_shard(name)
        source = PUBLIC / name / "rows.json"
        repeated = supplemental.OUTPUT / name / "rows.json"
        first = delivery(source)
        second = delivery(repeated) if repeated.is_file() else {}
        require(len(first) == len(shard["schedule"]) and set(second) <= set(first), f"Prior windows changed: {name}")
        eligible = {}
        order = []
        for row, methods in shard["schedule"]:
            slug = row["slug"]
            if not (scored(first[slug]) or scored(second.get(slug, {}))):
                eligible[slug] = dict(first=first[slug], official_recovery=second.get(slug))
                order.append([row, methods[2:] + methods[:2]])
        groups[name] = dict(dataset=name, schedule=order, prior_delivery=eligible, initial_rows=pin(source),
                            official_recovery_rows=pin(repeated) if repeated.is_file() else None,
                            original_shard=pin(primary.shard_path(name)), packets=shard["packets"], gt_protocol=shard["gt_protocol"])
    seal(MANIFEST, dict(study_sha256=sha(REGISTER), completion_protocol_sha256=sha(PROTOCOL),
                        first_attempt_report=pin(PUBLIC / "report.md"), official_recovery_summary=pin(official),
                        dataset_dispatch_order=list(ORDER), groups=groups))
    return groups


def run_dataset(study, dataset, shard):
    scoped_manifest = STUDY_DIR / "completion_only" / (dataset + ".json")
    seal(scoped_manifest, dict(shard, completion_manifest_sha256=sha(MANIFEST)))
    with patch.multiple(primary, REGISTER=MANIFEST, PRIVATE=WORK, PUBLIC=OUTPUT, STUDY=LABEL,
                        shard_path=lambda _: scoped_manifest, jobs_for=completion_jobs):
        primary.launch_shard(study, shard, None)
        prediction_rows = primary.collect(shard, require_finished=True)
    predicted = OUTPUT / dataset / "predictions.json"
    seal(predicted, prediction_rows)
    with patch.multiple(supplemental, MANIFEST=MANIFEST, WORK=WORK, OUTPUT=OUTPUT, LABEL=LABEL):
        supplemental.scored_rows(dataset, predicted, shard["packets"])


def summarize(groups):
    outcomes = {}
    for name, shard in groups.items():
        output = OUTPUT / name / "rows.json"
        scored_windows = delivery(output) if output.is_file() else {}
        require(set(scored_windows) == set(shard["prior_delivery"]), f"Completion results differ from residual roster: {name}")
        cases = []
        for room, _ in shard["schedule"]:
            slug = room["slug"]
            cases.append(dict(slug=slug, room=room["room"], site_group=str(room["site_group"]),
                              selection=shard["prior_delivery"][slug], completion_results=scored_windows[slug],
                              all_three_scored=scored(scored_windows[slug])))
        counts = Counter(row["all_three_scored"] for row in cases)
        outcomes[name] = dict(eligible_windows=len(cases), all_three_scored=counts[True], still_incomplete=counts[False],
                              rows=pin(output) if output.is_file() else None, windows=cases)
    seal(OUTPUT / "summary.json", dict(schedule_sha256=sha(MANIFEST), first_attempt_study_sha256=sha(REGISTER),
                                      official_recovery_summary_sha256=sha(supplemental.OUTPUT / "summary.json"),
                                      completion_only=True, rental_compute_usd=0, summary=outcomes))
    print(utc(), "Completion-only output", OUTPUT / "summary.json", flush=True)


def main():
    protocol = read(PROTOCOL)
    require(protocol["code_sha256"] == sha(Path(__file__)) and protocol["study_sha256"] == sha(REGISTER)
            and protocol["official_recovery_protocol_sha256"] == sha(supplemental.PROTOCOL), "Completion protocol differs")
    study = primary.read_study()
    groups = freeze(study)
    for name, shard in groups.items():
        if (PRIVATE / "PAUSE").exists():
            return
        if shard["schedule"] and not (OUTPUT / name / "rows.json").is_file():
            run_dataset(study, name, shard)
    summarize(groups)


if __name__ == "__main__":
    main()
