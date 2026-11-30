"""Independently reduce published fresh score and occupied-time receipts."""
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean, median

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "results/tco_ten_fresh_fixed_v1"
ARMS = ("Full10", "PackedStorage10")
FIELDS = (
    "accuracy_mm", "completeness_mm", "scene_seconds", "cold_seconds",
    "peak_allocated_bytes", "peak_reserved_bytes",
)
SEED = 20261129
DRAWS = 10_000


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def bootstrap(pairs, draws=DRAWS):
    """Use base-n addresses to reconstruct registered paired seed resamples."""
    rng = Random(SEED)
    sample = [
        [(room, rng.randrange(len(pairs[room]) ** len(pairs[room])))
         for room in (rng.randrange(len(pairs)) for _ in pairs)]
        for _ in range(draws)
    ]
    chosen = np.asarray(sample)
    sampled = np.empty((*chosen.shape[:2], pairs[0].shape[-1]), dtype=float)
    for room, values in enumerate(pairs):
        count = len(values)
        mask = chosen[:, :, 0] == room
        code = chosen[:, :, 1][mask, None]
        digits = (code // (count ** np.arange(count - 1, -1, -1))) % count
        medians = np.median(values[digits], axis=1)
        sampled[mask] = medians[:, 1] / medians[:, 0]
    return np.quantile(sampled.mean(axis=1), [.05, .95], axis=0)


def audit_endpoint(jobs, data, fields, published):
    expected = {}
    for job in jobs:
        site = f'{job["dataset"]}/{job["room"]}'
        expected.setdefault(site, {}).setdefault(job["seed"], {})[job["arm"]] = job["id"]
    covered, rooms, all_pairs = {}, [], []
    for site, seeds in sorted(expected.items()):
        covered[site] = []
        paired = []
        for seed, ids in sorted(seeds.items()):
            if all(ids[arm] in data for arm in ARMS):
                covered[site].append(seed)
                paired.append([[data[ids[arm]][field] for field in fields] for arm in ARMS])
        if not paired:
            continue
        array = np.asarray(paired, dtype=float)
        medians = np.median(array, axis=0)
        all_pairs.append(array)
        rooms.append(medians)
        for field, (full, packed) in zip(fields, medians.T):
            actual = published["per_room"][site][field]
            np.testing.assert_allclose([actual["control"], actual["candidate"], actual["ratio"]],
                                       [full, packed, packed / full], rtol=1e-12, atol=1e-12)
    pairs = sum(map(len, covered.values()))
    registered = sum(map(len, expected.values()))
    check(covered == published["observed_seeds"], "Observed seed lists differ")
    check((pairs, registered, pairs == registered) ==
          (published["observed_pairs"], published["registered_pairs"], published["full_cohort"]),
          "Paired coverage differs")
    if not rooms:
        check(not published["metrics"], "Metrics published for empty cohort")
        return
    full, packed = np.asarray(rooms).mean(axis=0)
    points = np.asarray([room[1] / room[0] for room in rooms]).mean(axis=0)
    lower, upper = bootstrap(all_pairs)
    for field, f, p, point, low, high in zip(fields, full, packed, points, lower, upper):
        actual = published["metrics"][field]
        keys = ("equal_room_control", "equal_room_candidate", "ratio", "lower_95", "upper_95", "percent_change")
        np.testing.assert_allclose([actual[k] for k in keys], [f, p, point, low, high, 100 * (point - 1)],
                                   rtol=1e-12, atol=1e-12, err_msg=field)


def audit_retry_free(jobs, data, published):
    sites = {}
    for job in jobs:
        row = data.get(job["id"])
        if row is not None and row["allocation_retries"] == 0:
            site = f'{job["dataset"]}/{job["room"]}'
            sites.setdefault(site, {}).setdefault(job["seed"], {})[job["arm"]] = row["scene_seconds"]
    ratios, count = [], 0
    for seeds in sites.values():
        paired = [arms for arms in seeds.values() if len(arms) == len(ARMS)]
        if paired:
            full, packed = (median(pair[arm] for pair in paired) for arm in ARMS)
            ratios.append(packed / full)
            count += len(paired)
    check((count, len(ratios)) == (published["paired_seeds"], published["sites"]), "Retry-free coverage differs")
    if ratios:
        np.testing.assert_allclose(mean(ratios), published["equal_site_ratio"], atol=1e-12, rtol=1e-12)
    else:
        check(published["equal_site_ratio"] is None, "Retry-free effect published for empty subset")


def audit_decision(cohort):
    scores = cohort["scores"]
    ready = scores["supplied"]["full_cohort"] and scores["native"]["full_cohort"] and all(cohort["rescores"].values())
    gates = {}
    for field in ("accuracy_mm", "completeness_mm", "scene_seconds", "peak_allocated_bytes"):
        if not ready:
            gates[field] = "incomplete"
        else:
            metric = scores["supplied"]["metrics"][field]
            if field.endswith("_mm"):
                gates[field] = ("point_miss" if metric["ratio"] > 1.05 else
                                "inconclusive" if metric["upper_95"] > 1.05 else "pass")
            else:
                gates[field] = "pass" if metric["ratio"] < 1 else "point_miss"
    state = next((state for state in ("incomplete", "point_miss", "inconclusive") if state in gates.values()), "pass")
    check(gates == cohort["gates"] and state == cohort["verdict"], "Registered gate or cohort decision differs")


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def main():
    register, registration_hash = load(ROOT / "manifests/tco_ten_fresh_fixed_v1.json")
    seal, seal_hash = load(PUBLIC / "sealed_model_predictions.json")
    ledger, ledger_hash = load(PUBLIC / "fresh_rows.json")
    verdict, _ = load(PUBLIC / "fresh_verdict.json")
    check((verdict["roster_sha256"], verdict["predictions_sha256"], verdict["row_sha256"])
          == (registration_hash, seal_hash, ledger_hash), "Published evidence hashes disagree")
    check((verdict["bootstrap_seed"], verdict["bootstrap_draws"]) == (SEED, DRAWS), "Bootstrap settings differ")
    cases = {case["id"]: case for case in seal["cases"]}
    check(len(cases) == len(seal["cases"]) == len(register["jobs"]) == 72
          and cases.keys() == {job["id"] for job in register["jobs"]}, "Sealed roster differs")
    by_endpoint = {"supplied": {}, "native": {}, "occupied": {}}
    for row in ledger["rows"]:
        case = cases[row["id"]]
        endpoint = row["readout"]
        check(case["status"] == row["status"], "Score status differs from sealed case")
        if case["status"] != "completed":
            continue
        for field, binding in (("model_receipt_sha256", "receipt_sha256"),
                               ("predictions_sha256", "predictions_sha256"), ("readouts_sha256", "readouts_sha256")):
            check(row[field] == case[binding], "Score artifact hash differs from sealed case")
        check(row["id"] not in by_endpoint[endpoint], "Duplicate completed score")
        by_endpoint[endpoint][row["id"]] = row
        if endpoint == "supplied" and case.get("occupied"):
            by_endpoint["occupied"][row["id"]] = case["occupied"]
    for key, cohort in verdict["cohorts"].items():
        jobs = [job for job in register["jobs"] if job["cohort"] == key]
        for endpoint, data in by_endpoint.items():
            fields = ("occupied_seconds",) if endpoint == "occupied" else FIELDS
            audit_endpoint(jobs, data, fields, cohort["scores"][endpoint])
            if endpoint != "occupied":
                audit_retry_free(jobs, data, cohort["retry_free_warm"][endpoint])
        for arm in ARMS:
            occupied = [cases[job["id"]] for job in jobs if job["arm"] == arm]
            counts = sum(case["status"] == "completed" and case["occupied"]["occupied_seconds"] <= 600
                         for case in occupied if case.get("occupied"))
            cost = cohort["cost"][arm]
            check(counts == cost["delivered_within_deadline"] and len(occupied) == cost["registered"],
                  "Deadline accounting differs")
            total = sum(case["occupied"]["occupied_seconds"] for case in occupied if case.get("occupied"))
            np.testing.assert_allclose(cost["occupied_seconds"], total, rtol=1e-12)
        audit_decision(cohort)
        print(f'{key}: verified metric estimates, paired bounds, seed coverage and deadline counts')
    check(verdict["two_dataset_pass"] == all(c["verdict"] == "pass" for c in verdict["cohorts"].values()),
          "Combined decision differs")


if __name__ == "__main__":
    main()
