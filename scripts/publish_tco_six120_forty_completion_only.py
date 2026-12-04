"""Publish and independently verify the portable forty-update completion-only attempt ledger."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from time import sleep

from publish_tco_six120_forty import (ARMS, MANIFEST, PUBLIC, RESULTS, ROOT, STUDY, check_ledger, check_pass, cohort,
                                     pin, read, release_sealed_pass, require, sha)
from tco_final_ln_protocol import seal


PHASE = "completion"
PROTOCOL = ROOT / "manifests" / f"{STUDY}_completion_only.json"
OPTIONAL = RESULTS / "completion_only"
RELEASE = OPTIONAL / "public"
LEDGER = RELEASE / "attempts_and_selection.json"


def memberships(*phases):
    selected = defaultdict(dict)
    for state, target in (("status", "completed"), ("score_status", "scored")):
        endpoint = "resources_pass" if state == "status" else "geometry_pass"
        for phase, rows in phases:
            delivered = defaultdict(set)
            for row in rows:
                if row[state] == target:
                    delivered[row["slug"]].add(row["deployment"])
            for slug, arms in delivered.items():
                if arms == set(ARMS):
                    selected[slug].setdefault(endpoint, phase)
    return selected


def selections(schedule, first, retry, optional):
    prior = ("first", first), ("retry", retry)
    baseline = memberships(*prior)
    through = memberships(*prior, (PHASE, optional))
    keys = ("resources_pass", "geometry_pass")
    return {window["slug"]: {"primary": {key: baseline[window["slug"]].get(key) for key in keys},
                             "through_completion": {key: through[window["slug"]].get(key) for key in keys}}
            for window, _, _ in schedule}


def sources():
    registration, registration_sha = read(PUBLIC / "registration.json")
    primary_seal, primary_sha = read(PUBLIC / "complete.json")
    summary, summary_sha = read(RELEASE / "summary.json")
    optional_seal, optional_sha = read(RELEASE / "complete.json")
    report_sha = sha((RELEASE / "report.md").read_bytes())
    protocol, protocol_sha = read(PROTOCOL)
    require(protocol["primary_sha256"] == registration["full_registration_sha256"] and summary["protocol_sha256"] == protocol_sha
            and summary["primary_public_complete_sha256"] == primary_sha and set(primary_seal["outputs"]) >= {"summary.json", "report.md"}
            and optional_seal == {"summary.json": summary_sha, "report.md": report_sha}, "Public completion seals differ")
    return registration, summary, dict(registration_sha256=registration_sha, protocol_sha256=protocol_sha,
                                       primary_complete_sha256=primary_sha, optional_complete_sha256=optional_sha,
                                       summary_sha256=summary_sha, eligibility_sha256=summary["eligibility_sha256"])


def verify_attempt_totals(rows, summary):
    for method in ARMS:
        attempts = [row for row in rows if row["deployment"] == method]
        totals = summary[method]
        require(len(attempts) == totals["scheduled"] == totals["observed_occupied_attempts"] and totals["pending"] == 0
                and Counter(row["status"] for row in attempts) == totals["model_outcomes"]
                and Counter(row["score_status"] for row in attempts) == totals["score_outcomes"]
                and isclose(sum(row["occupied_seconds"] for row in attempts), totals["summed_occupied_seconds"])
                and isclose(sum(row["occupied_seconds"] for row in attempts if row["status"] != "completed"),
                            totals["failed_attempt_occupied_seconds"]), f"Optional attempt totals differ for {method}")


def record_for_dataset(dataset, registration, summary, pins, *, existing=None, private=None):
    base, base_sha = read(PUBLIC / f"{dataset}.json")
    check_ledger(base, registration, pins["registration_sha256"], dataset, complete=True)
    schedule = cohort(registration, dataset)
    first, retry = (base[phase]["attempts"] for phase in ("first", "retry"))
    prior = memberships(("first", first), ("retry", retry))
    selected = [(window, ordinal, order) for window, ordinal, order in schedule
                if "geometry_pass" not in prior.get(window["slug"], {})]
    eligible = [window["slug"] for window, _, _ in selected]
    require(eligible == summary["selected_windows"], f"Optional eligibility differs for {dataset}")
    if existing is not None:
        optional = existing["completion"]
    elif eligible:
        optional = release_sealed_pass(dataset, PHASE, OPTIONAL / dataset, PROTOCOL.with_suffix("") / PHASE / f"{dataset}.json",
                                       private, pins["protocol_sha256"])
    else:
        optional = None
    require(bool(optional) == bool(eligible), f"Optional attempts differ from eligibility for {dataset}")
    if optional is not None:
        check_pass(optional, selected, PHASE, dataset,
                   dict(registration, full_registration_sha256=pins["protocol_sha256"]))
        require(optional["rows_sha256"] == summary["rows_sha256"], f"Optional row pin differs for {dataset}")
    else:
        require(summary["rows_sha256"] is None, f"Ineligible cohort has a score seal for {dataset}")
    attempts = optional["attempts"] if optional else []
    verify_attempt_totals(attempts, summary["attempts"])
    chosen = selections(schedule, first, retry, attempts)
    require(sum(row["primary"]["geometry_pass"] is not None for row in chosen.values()) == summary["primary_scored_pairs"]
            and sum(row["through_completion"]["geometry_pass"] is not None for row in chosen.values()) == summary["through_scored_pairs"]
            and sum(row["through_completion"]["resources_pass"] is not None for row in chosen.values())
            == summary["through_completed_pairs"], f"Matched count differs from optional summary for {dataset}")
    require([slug for slug in eligible if chosen[slug]["through_completion"]["geometry_pass"] == PHASE]
            == summary["recovered_windows"] and [slug for slug in eligible if not chosen[slug]["through_completion"]["geometry_pass"]]
            == summary["missing_windows"], f"Matched windows differ from optional summary for {dataset}")
    return dict(primary_ledger_sha256=base_sha, eligible_windows=eligible, completion=optional, selections=chosen)


def build(existing=None):
    registration, summary, pins = sources()
    require(all(pin(value) for value in pins.values()), "Invalid public seal digest")
    order = registration["cohort"]["dataset_dispatch_order"]
    private = None
    if existing is None:
        manifest, manifest_sha = read(MANIFEST)
        eligibility, eligibility_sha = read(OPTIONAL / "eligibility.json")
        require(registration["full_registration_sha256"] == manifest_sha == eligibility["study_sha256"]
                and pins["eligibility_sha256"] == eligibility_sha and pins["protocol_sha256"] == eligibility["completion_protocol_sha256"]
                and pins["primary_complete_sha256"] == eligibility["primary_public_complete_sha256"], "Wrong optional eligibility seal")
        private = Path(manifest["private_root"]) / "completion_only" / PHASE
    records = {}
    for name in order:
        records[name] = record_for_dataset(name, registration, summary["datasets"][name], pins,
                                           existing=existing["datasets"][name] if existing else None, private=private)
        if existing is None:
            base, _ = read(PUBLIC / f"{name}.json")
            frozen = eligibility["groups"][name]
            require(frozen["eligible"] == records[name]["eligible_windows"] and
                    frozen["first_rows_sha256"] == base["first"]["rows_sha256"] and
                    (frozen["retry_rows_sha256"] == base["retry"]["rows_sha256"] or
                     (frozen["retry_rows_sha256"] is None and not base["retry"]["attempts"])),
                    f"Published primary inputs differ from optional eligibility for {name}")
    return dict(**pins, model_horizon_updates=40, datasets=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "verify"))
    parser.add_argument("--wait", action="store_true", help="Wait for both the optional seal and the primary public attempt ledgers")
    args = parser.parse_args()
    if args.wait:
        print("Waiting for the optional report seal and full primary public attempt ledgers", flush=True)
        while True:
            if (RELEASE / "complete.json").is_file():
                registration, _ = read(PUBLIC / "registration.json")
                paths = [PUBLIC / f"{name}.json" for name in registration["cohort"]["dataset_dispatch_order"]]
                if all(path.is_file() and "retry" in read(path)[0] for path in paths):
                    break
            sleep(30)
    if args.action == "publish":
        seal(LEDGER, build())
    record, ledger_sha = read(LEDGER)
    require(record == build(existing=record), "Public optional attempt ledger or selection differs")
    print(f"Verified {LEDGER.name} SHA-256 {ledger_sha}", flush=True)


if __name__ == "__main__":
    main()
