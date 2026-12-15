"""Independently verify the released coordinate-invariance reconstruction ratios."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import geometric_mean


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_coordinate_invariance_v1"
PUBLIC = ROOT / "results" / STUDY
ORIGINS = ("original", "plus1")
READOUTS = ("native", "full_supplied_normalized")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match(expected, actual, label):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"Different fields at {label}")
        for key, value in expected.items():
            match(value, actual[key], f"{label}/{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Different lengths at {label}")
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            match(left, right, f"{label}/{index}")
    elif isinstance(expected, float):
        # The public release rounds percentage values to six decimal places.
        require(isinstance(actual, (int, float)) and math.isclose(expected, actual, rel_tol=0, abs_tol=5.1e-7),
                f"{label}: recomputed {expected}, published {actual}")
    else:
        require(type(expected) is type(actual) and expected == actual,
                f"{label}: recomputed {expected}, published {actual}")


def load_runs(fits, plan):
    sites, seeds, arms = plan["model_sites"], plan["seeds"], plan["arms"]
    repeat = plan["repeat"]
    primary = set(product(sites, seeds, ORIGINS, arms, (False,)))
    reruns = set(product(sites, (repeat["seed"],), (repeat["frame"],), repeat["arms"], (True,)))
    require(len(primary) == plan["primary_fits"] and len(reruns) == repeat["fits"], "Invalid registration counts")
    admitted, first_attempts, all_attempts = {}, Counter(), Counter()
    seen = set()
    for identifier, row in fits["runs"].items():
        site, seed, origin, arm, duplicate = key = tuple(row[k] for k in ("site", "seed", "origin", "arm", "repeat"))
        name = f"{site}_{seed}_{origin}_{arm}" + ("_repeat" if duplicate else "")
        require(identifier == name and key not in seen, f"Unexpected fit identity: {identifier}")
        seen.add(key)
        statuses = [attempt["status"] for attempt in row["attempts"]]
        all_attempts.update(statuses)
        first_attempts.update(statuses[:1])
        require(statuses.count("completed") == int("scores" in row), f"Completion mismatch: {identifier}")
        if "scores" in row:
            require(row["completed_adam_updates"] == plan["updates"], f"Incomplete adaptation: {identifier}")
            require(row["scores"]["native"] is not None, f"Native score missing: {identifier}")
            admitted[key] = row["scores"]
    require(seen == primary | reruns, "Published fit roster differs from registration")
    counts = dict(registered=len(seen), completed=len(admitted), first_attempt_by_status=dict(first_attempts),
                  attempts_by_status=dict(all_attempts))
    return admitted, counts


def ratios(candidate, reference, metrics):
    require(candidate["valid_points"] == reference["valid_points"], "Compared scores use different reference support")
    values = tuple(candidate[key] for key in metrics) + tuple(reference[key] for key in metrics)
    require(all(math.isfinite(value) and value > 0 for value in values), "Invalid reconstruction distance")
    return tuple(candidate[key] / reference[key] for key in metrics)


def pct(values):
    return [100 * (value - 1) for value in values]


def average(rows):
    return tuple(geometric_mean(column) for column in zip(*rows, strict=True))


def median_factor(column):
    ordered = sorted(max(value, 1 / value) for value in column)
    return geometric_mean(ordered[(len(ordered) - 1) // 2 : len(ordered) // 2 + 1])


def summarize(cases, leave_one_out=False):
    if not cases:
        return None
    by_site = {}
    for (site, _), values in cases.items():
        by_site.setdefault(site, []).append(values)
    means = {site: average(rows) for site, rows in by_site.items()}
    rows = list(cases.values())
    columns = list(zip(*rows, strict=True))
    result = dict(matched=len(cases), site_geomean_pct={site: pct(values) for site, values in means.items()},
                  equal_site_geomean_pct=pct(average(means.values())),
                  both_better=sum(max(row) < 1 for row in rows),
                  either_above_5pct=sum(max(row) > 1.05 for row in rows),
                  median_absolute_change_factor_pct=pct(median_factor(column) for column in columns),
                  largest_error_increase_pct=pct(max(column) for column in columns),
                  by_case=[dict(site=site, seed=seed, pct=pct(values)) for (site, seed), values in cases.items()])
    if leave_one_out:
        result["leave_one_site_out_geomean_pct"] = {
            site: pct(average(value for other, value in means.items() if other != site)) for site in means}
    return result


def enumerate_repeats(scores, sites, seeds, repeat_seed, metrics):
    pairs = {}
    for site, seed in product(sites, seeds):
        choices = (False, True) if seed == repeat_seed else (False,)
        for stable_repeat, stock_repeat in product(choices, repeat=2):
            candidate = scores.get((site, seed, "original", "stable", stable_repeat))
            reference = scores.get((site, seed, "original", "stock", stock_repeat))
            if candidate is None or reference is None:
                return None
            pairs[site, seed, stable_repeat, stock_repeat] = ratios(candidate, reference, metrics)

    # Each site has two independent binary decisions, one for each arm's seed-7 execution.
    outcomes = []
    for selection in product(product((False, True), repeat=2), repeat=len(sites)):
        site_means = []
        for site, (stable_repeat, stock_repeat) in zip(sites, selection, strict=True):
            site_means.append(average(
                pairs[site, seed, stable_repeat and seed == repeat_seed, stock_repeat and seed == repeat_seed]
                for seed in seeds))
        outcomes.append(average(site_means))
    columns = list(zip(*outcomes, strict=True))
    return dict(possible_seed7_selections=len(outcomes), minimum_geomean_pct=pct(map(min, columns)),
                maximum_geomean_pct=pct(map(max, columns)))


def readout_results(scores, frozen, plan):
    sites, seeds, metrics = plan["model_sites"], plan["seeds"], plan["endpoints"]
    repeat_seed = plan["repeat"]["seed"]

    def compare(candidate, reference, selected_seeds=seeds, primary=False):
        cases = {}
        for site, seed in product(sites, selected_seeds):
            a = scores.get((site, seed, *candidate))
            b = frozen[site] if reference is None else scores.get((site, seed, *reference))
            if a is not None and b is not None:
                cases[site, seed] = ratios(a, b, metrics)
        return summarize(cases, leave_one_out=primary and len(cases) == len(sites) * len(seeds))

    result = {}
    for origin in ORIGINS:
        result[f"stable_vs_stock_{origin}"] = compare((origin, "stable", False), (origin, "stock", False),
                                                     primary=origin == "original")
    for arm in plan["arms"]:
        result[f"shift_vs_original_{arm}"] = compare(("plus1", arm, False), ("original", arm, False))
        result[f"repeat_vs_primary_{arm}"] = compare(("original", arm, True), ("original", arm, False), (repeat_seed,))
        result[f"{arm}_vs_frozen_original"] = compare(("original", arm, False), None)
    result["stable_vs_stock_independent_repeats_seed7"] = compare(
        ("original", "stable", True), ("original", "stock", True), (repeat_seed,))
    result["seed7_repeat_substitution_range"] = enumerate_repeats(scores, sites, seeds, repeat_seed, metrics)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=PUBLIC / "fits.json")
    parser.add_argument("--summary", type=Path, default=PUBLIC / "geometry_summary.json")
    parser.add_argument("--registration", type=Path, default=ROOT / "manifests" / (STUDY + ".json"))
    args = parser.parse_args()
    registration = args.registration.read_bytes()
    plan = json.loads(registration)
    fits = json.loads(args.fits.read_bytes())
    summary = json.loads(args.summary.read_bytes())
    require(fits["registration_sha256"] == sha256(registration).hexdigest() and fits["study"] == plan["study"],
            "Fit evidence does not match the registration")
    require(fits["metric_order"] == plan["endpoints"], "Published fit metrics out of order")
    require(set(fits["frozen"]) == set(plan["model_sites"]), "Incorrect set of frozen controls")
    admitted, counts = load_runs(fits, plan)
    results = {readout: readout_results({key: val[readout] for key, val in admitted.items()},
                                        {site: val["scores"].get(readout) for site, val in fits["frozen"].items()}, plan)
               for readout in READOUTS}
    match(dict(counts, metric_order=plan["endpoints"], results=results), summary, "geometry_summary")
    print(f"Verified {counts['completed']} of {counts['registered']} registered fit scores")
    for readout, result in results.items():
        pairs = result["stable_vs_stock_original"]
        repeats = result["seed7_repeat_substitution_range"]
        print(f"{readout}: {pairs['matched'] if pairs else 0} original pairs, "
              f"{repeats['possible_seed7_selections'] if repeats else 0} repeat selections evaluated")


if __name__ == "__main__":
    main()
