"""Execute the separately registered completion-only sensitivity after the primary audit."""

import argparse
from pathlib import Path
from time import sleep
from unittest.mock import patch

import run_tco_six120_forty as primary
from report_tco_six120_forty import (DATASETS, GEOMETRY, account, calculate, cohort_values, endpoint_table, index,
                                    load_study, pair, read_rows, require, window_counts)
from tco_final_ln_protocol import read, seal, sha


ROOT = primary.ROOT
STUDY = "tco_six120_forty_v1_completion_only"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
PHASE = "completion"
PUBLIC = primary.PUBLIC / "completion_only"
EXECUTION = PUBLIC / "eligibility.json"
PRIVATE = primary.PRIVATE / "completion_only"
PRIMARY_COMPLETE = primary.PUBLIC / "public" / "complete.json"


def earliest(phases, state):
    matched = {}
    for blocks in phases:
        for slug, block in blocks.items():
            if slug not in matched and pair(block, state):
                matched[slug] = block
    return matched


def eligible_windows(data):
    scored = earliest((data["first"], data["retry"]), "score_status")
    return [window["slug"] for window, _ in data["group"]["schedule"] if window["slug"] not in scored]


def verify_primary_complete():
    record = read(PRIMARY_COMPLETE)
    require(record["queue_complete_sha256"] == sha(primary.PUBLIC / "queue_complete.json"),
            "Primary queue completion seal changed")
    outputs = {"report.md", "summary.json", "independent_first_scored_pair.json", "independent_final_audit.json"}
    require(set(record["outputs"]) == outputs and
            all(sha(PRIMARY_COMPLETE.with_name(name)) == digest for name, digest in record["outputs"].items()),
            "Primary public report or independent audit seal differs")
    audit = read(PRIMARY_COMPLETE.with_name("independent_final_audit.json"))
    require(audit["all_attempt_receipts_verified"] and audit["equal_dataset_and_site_weighting_verified"],
            "Primary independent audit has not completed")


def completion_jobs(dataset, group, phase, eligible):
    # Pinned job constructor retains the original 1-based window and dispatch ordinals.
    require(phase == PHASE, "Wrong completion-only phase")
    return (job for job in ORIGINAL_JOBS(dataset, group, phase, {}) if job["slug"] in eligible)


ORIGINAL_JOBS = primary.jobs


def run_pending(manifest, datasets, eligibility):
    if not any(eligibility.values()) or (PUBLIC / "public" / "complete.json").is_file():
        return True
    original_runner = primary.runner
    with original_runner.frontier.host_lock():
        original_runner.frontier.observe_quiet()
        with patch.object(original_runner, "REGISTER", primary.REGISTER):
            runtime = original_runner.runtime_check(manifest)
        with patch.multiple(primary, REGISTER=REGISTER, PUBLIC=PUBLIC, PRIVATE=PRIVATE, STUDY=STUDY,
                            jobs=completion_jobs):
            for name in manifest["dataset_dispatch_order"]:
                if eligibility[name] and not primary.run_group(name, datasets[name]["group"], PHASE,
                                                                eligibility[name], runtime):
                    return False
    return True


def cohort(phases):
    geometry = cohort_values(earliest(phases, "score_status"))
    resources = cohort_values(earliest(phases, "status"))
    return {name: geometry[name] if name in GEOMETRY else result for name, result in resources.items()}


def analyze(manifest, datasets, eligibility):
    per_dataset = {}
    baseline, through = [], []
    for name in DATASETS:
        data, selected = datasets[name], eligibility[name]
        roster = data["group"]["schedule"]
        schedule = [(window, order) for window, order in roster if window["slug"] in selected]
        rows, digest = read_rows(PUBLIC / name / "rows.json", sha(REGISTER), name, PHASE,
                                 REGISTER.with_suffix("") / PHASE / f"{name}.json")
        require(len(rows) == 2 * len(schedule) and (not schedule or digest), f"Completion-only scores pending for {name}")
        ordinals = {window["slug"]: ordinal for ordinal, (window, _) in enumerate(roster, 1)}
        added = index(schedule, name, rows, ordinals=ordinals, seed=manifest["seed"])
        primary_passes = (data["first"], data["retry"])
        phases = (*primary_passes, added)
        before = earliest(primary_passes, "score_status")
        after = earliest(phases, "score_status")
        before_measures, after_measures = cohort(primary_passes), cohort(phases)
        baseline.append(before_measures)
        through.append(after_measures)
        per_dataset[name] = dict(primary_scored_pairs=len(before), through_scored_pairs=len(after),
                                 through_completed_pairs=len(earliest(phases, "status")),
                                 selected_windows=selected, recovered_windows=[slug for slug in selected if slug in after],
                                 missing_windows=[slug for slug in selected if slug not in after],
                                 completion_counts=window_counts(schedule, added), attempts=account(schedule, added),
                                 rows_sha256=digest, primary_effects=calculate([before_measures], detailed=True),
                                 through_effects=calculate([after_measures], detailed=True))
    return dict(protocol_sha256=sha(REGISTER), eligibility_sha256=sha(EXECUTION),
                primary_public_complete_sha256=sha(PRIMARY_COMPLETE), datasets=per_dataset,
                primary_equal_dataset=calculate(baseline, detailed=False),
                through_equal_dataset=calculate(through, detailed=False))


def narrative(summary):
    lines = ["# Optional completion-only sensitivity", "",
             "The registered primary result includes the first pass and its single symmetric timeout retry. This "
             "optional pass revisited both deployments, in original order, once for each window without two scores "
             "in the same primary pass. It used the identical frozen 40-update configuration, packets, allocator "
             "cap and occupied time limit. Rental compute cost was $0.", "",
             "For geometry, the earliest pass with both scores supplies the pair. For paired resources, the earliest "
             "pass with both models completed supplies the pair. The equal-dataset comparison weights windows "
             "within recordings, recordings within physical sites, and sites within datasets. Intervals resample "
             "physical sites within datasets. Positive changes indicate larger values for PackedStorage40. Coverage "
             "and effects depend on which windows completed and scored under the observed host conditions.", "",
             "| Dataset | Primary scored pairs | Optional windows | Through scored pairs | Still missing |",
             "|---|---:|---:|---:|---:|"]
    for name, data in summary["datasets"].items():
        lines.append(f"| {name} | {data['primary_scored_pairs']} | {len(data['selected_windows'])} | "
                     f"{data['through_scored_pairs']} | {len(data['missing_windows'])} |")
    lines += ["", "## Optional attempts and occupied time", "",
              "| Dataset | Method | Scheduled | Model outcomes | Occupied minutes | Failed occupied minutes |",
              "|---|---|---:|---|---:|---:|"]
    for name, data in summary["datasets"].items():
        for method, attempts in data["attempts"].items():
            outcomes = ", ".join(f"{state} {count}" for state, count in sorted(attempts["model_outcomes"].items())) or "—"
            lines.append(f"| {name} | {method} | {attempts['scheduled']} | {outcomes} | "
                         f"{attempts['summed_occupied_seconds'] / 60:.1f} | {attempts['failed_attempt_occupied_seconds'] / 60:.1f} |")
    for heading, key in (("Primary passes", "primary_equal_dataset"), ("Through optional pass", "through_equal_dataset")):
        lines += ["", f"## {heading}", "", *endpoint_table(summary[key], detailed=False)]
    for name, data in summary["datasets"].items():
        lines += ["", f"## {name} through the optional pass", "", *endpoint_table(data["through_effects"], detailed=True)]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Wait for the primary report and independent audit seal")
    args = parser.parse_args()
    protocol = read(REGISTER)
    require(protocol["primary_sha256"] == sha(primary.REGISTER) and
            protocol["primary_runner_sha256"] == sha(Path(primary.__file__)), "Pinned primary changed")
    if args.wait:
        print("Waiting for the primary independent verification seal before optional GPU dispatch", flush=True)
        while not PRIMARY_COMPLETE.is_file():
            sleep(30)
    verify_primary_complete()
    manifest, datasets, pins = load_study(primary.REGISTER, primary.PUBLIC, partial=False)
    eligibility = {name: eligible_windows(data) for name, data in datasets.items()}
    seal(EXECUTION, dict(**pins, completion_protocol_sha256=sha(REGISTER),
                         executor_sha256=sha(Path(__file__)),
                         primary_public_complete_sha256=sha(PRIMARY_COMPLETE),
                         groups={name: dict(eligible=eligibility[name], first_rows_sha256=data["first_sha"],
                                            retry_rows_sha256=data["retry_sha"])
                                 for name, data in datasets.items()}))
    print(f"Completion-only attempts scheduled: {2 * sum(map(len, eligibility.values()))}", flush=True)
    if not run_pending(manifest, datasets, eligibility):
        print("Completion-only pass paused", flush=True)
        return
    summary = analyze(manifest, datasets, eligibility)
    public = PUBLIC / "public"
    seal(public / "summary.json", summary)
    report = public / "report.md"
    text = narrative(summary)
    if report.is_file():
        require(report.read_text(encoding="utf-8") == text, "Sealed sensitivity report differs")
    else:
        with report.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    seal(public / "complete.json", {name: sha(public / name) for name in ("summary.json", "report.md")})
    print(report, flush=True)


if __name__ == "__main__":
    main()
