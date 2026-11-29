"""Replay paired Courtyard depth-scale scores from committed CPU scorer releases."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_score_snapshot import snapshot


PUBLIC = ROOT / "results/tco_frontier_v1"
FORTY = PUBLIC / "forty_step"
REGISTRATION = ROOT / "manifests/tco_frontier_40step_jobs.json"
TEN_ANCHOR = PUBLIC / "four_arm_pareto/comparison.json"
SEEDS = (17, 117, 1017)
ARMS = {10: ("Full10", "PackedStorage10"), 40: ("Full40", "PackedStorage40")}
SCALES = {"starting": "shared_s0", "final": "supplied"}
METRICS = ("accuracy_mm", "completeness_mm")
GEOMETRY = ("dataset", "room", "seed", "frames", "input_sha256", "reference_sha256")
SUPPORT = ("valid_points", "emitted_points", "protocol")
PREDICTION = ("model_receipt_sha256", "predictions_sha256", "readouts_sha256", "score_sha256")


def ratio(numerator, denominator):
    return {metric: {"ratio": numerator[metric] / denominator[metric],
                     "percent_change": 100 * (numerator[metric] / denominator[metric] - 1)}
            for metric in METRICS}


def equal_on(left, right, fields):
    return all(left[key] == right[key] for key in fields)


def load_case(rows, job, steps, arm):
    identifier = job["id" if steps == 40 else "original_10_id"]
    found = [row for row in rows if row["id"] == identifier]
    if not found:
        return dict(id=identifier, status="unreleased")
    baseline = found[0]
    for row in found:
        if not equal_on(row, job, GEOMETRY) or not equal_on(row, baseline, ("status", "steps", "arm")):
            raise ValueError(f"Unmatched geometry or terminal state for {identifier}")
        if row["steps"] != steps or row["arm"] != arm:
            raise ValueError(f"Wrong update count or method in {identifier}")
        for field in ("input_file_sha256", "reference_file_sha256"):
            if steps == 40 and row[field] != job[field]:
                raise ValueError(f"Changed prepared packet for {identifier}")
    if baseline["status"] != "completed":
        if len(found) != 1:
            raise ValueError(f"Unexpected released endpoints for unsuccessful run {identifier}")
        return dict(id=identifier, status=baseline["status"])
    if len(found) != 3 or {row["readout"] for row in found} != {"native", *SCALES.values()}:
        raise ValueError(f"Missing or duplicate calibrated readout for {identifier}")
    by_readout = {row["readout"]: row for row in found}
    final = by_readout["supplied"]
    for row in found:
        if (not equal_on(row, final, (*PREDICTION, *SUPPORT, "initial_scale", "view_permutations")) or
                row["completed_adam_updates"] != steps or row["rental_compute_usd"] != 0 or
                any(not math.isfinite(row[key]) or row[key] <= 0 for key in METRICS)):
            raise ValueError(f"Readouts are based on different depths, seeds or scoring support for {identifier}")
    permutations = final["view_permutations"]
    initial_scale = final["initial_scale"]["scale"]
    if (not 0 < final["valid_points"] <= final["emitted_points"] == 5 * math.prod(job["raster"]) or
            len(permutations) != steps or any(sorted(p) != list(range(5)) for p in permutations) or
            not math.isfinite(initial_scale) or initial_scale <= 0):
        raise ValueError(f"Invalid fixed surface support, initial scale or render schedule in {identifier}")
    metrics = {policy: {key: by_readout[readout][key] for key in METRICS}
               for policy, readout in SCALES.items()}
    return dict(id=identifier, status="completed", errors_mm=metrics,
                starting_vs_final=ratio(metrics["starting"], metrics["final"]),
                initial_depth_multiplier=initial_scale,
                prediction_evidence={key: final[key] for key in PREDICTION},
                support={key: final[key] for key in SUPPORT}, first_ten_permutations=permutations[:10],
                terminal_permutations=permutations)


def compare_arms(arms, control, candidate):
    a, b = arms[candidate], arms[control]
    return dict(
        same_scale={policy: ratio(a[policy], b[policy]) for policy in SCALES},
        optimized_starting_vs_ordinary_final=ratio(a["starting"], b["final"]),
        starting_vs_final_by_arm={arm: ratio(errors["starting"], errors["final"])
                                  for arm, errors in arms.items()},
    )


def summarize(cases, horizon, seeds):
    control, candidate = ARMS[horizon]
    observed = {seed: cases[seed][str(horizon)] for seed in seeds}
    if not observed:
        return dict(seeds=[], medians_mm={}, comparisons={})
    medians = {arm: {policy: {key: median(run[arm]["errors_mm"][policy][key] for run in observed.values())
                              for key in METRICS} for policy in SCALES}
               for arm in (control, candidate)}
    return dict(seeds=list(seeds), medians_mm=medians,
                comparisons=compare_arms(medians, control, candidate))


def analyze(register, forty, ten_by_arm):
    jobs = {(job["seed"], job["arm"]): job for job in register["jobs"] if job["room"] == "courtyard"}
    if set(jobs) != {(seed, arm) for seed in SEEDS for arm in ARMS[40]} or any(
            len(job["frames"]) != 5 for job in jobs.values()):
        raise ValueError("Expected three registered Courtyard pairs of five views")
    forty_rows = [row for row in forty["rows"] if row["room"] == "courtyard"]
    if any(row["id"] not in {job["id"] for job in jobs.values()} for row in forty_rows):
        raise ValueError("Unregistered Courtyard observation in the forty-update release")
    cases, seed_comparisons, complete = {}, {}, {str(step): [] for step in ARMS}
    for seed in SEEDS:
        case, comparisons = {}, {}
        for step, arms in ARMS.items():
            cases_by_arm = {}
            for arm, forty_arm in zip(arms, ARMS[40]):
                rows = forty_rows if step == 40 else ten_by_arm[arm]
                cases_by_arm[arm] = load_case(rows, jobs[seed, forty_arm], step, arm)
            if step == 40 and len({x["status"] == "unreleased" for x in cases_by_arm.values()}) != 1:
                raise ValueError("A committed forty-update result must publish both terminal statuses")
            case[str(step)] = cases_by_arm
            if all(run["status"] == "completed" for run in cases_by_arm.values()):
                left, right = cases_by_arm.values()
                if not equal_on(left, right, ("terminal_permutations", "support")):
                    raise ValueError(f"Unmatched render schedule or reference support for seed {seed}")
                comparisons[str(step)] = compare_arms(
                    {arm: run["errors_mm"] for arm, run in cases_by_arm.items()}, *arms)
                complete[str(step)].append(seed)
        if all(str(step) in comparisons for step in ARMS):
            ten, long = (next(iter(case[str(step)].values())) for step in ARMS)
            if not equal_on(ten, long, ("first_ten_permutations", "support")):
                raise ValueError(f"The 10/40 horizon crossing differs for seed {seed}")
        cases[seed], seed_comparisons[seed] = case, comparisons
    shared = [seed for seed in SEEDS if all(seed in values for values in complete.values())]
    matched = {str(step): summarize(cases, step, shared) for step in ARMS}
    change = {policy: {metric: (matched["40"]["comparisons"]["same_scale"][policy][metric]["percent_change"] -
                                matched["10"]["comparisons"]["same_scale"][policy][metric]["percent_change"])
                       for metric in METRICS} for policy in SCALES} if shared else {}
    return dict(
        room="courtyard", dataset="eth3d", registered_seeds=list(SEEDS), seeds=cases,
        paired_seed_comparisons=seed_comparisons,
        available_pairs={str(step): summarize(cases, step, complete[str(step)]) for step in ARMS},
        cross_horizon=dict(seeds=shared, matched=matched, same_scale_change_percentage_points=change),
        completed_forty_seed_coverage=len(complete["40"]),
        definition="Starting and final depth multipliers use the same final predicted depth, supplied poses and intrinsics, and fixed reference mask within each run. Both use existing hash-bound CPU score rows. Comparisons divide matched seed medians, with each readout change reported separately.",
        scope="One exposed development scene. Missing or failed forty-update pairs contribute no geometric comparison. This replay adds no timing measurements or selection rule.",
        rental_compute_usd=0,
    )


def replay(pairs):
    immutable = FORTY / f"pairs_{pairs:02d}.json"
    report_path = FORTY / f"reports_{pairs:02d}.json"
    code = Path(__file__).resolve()
    committed(REGISTRATION, TEN_ANCHOR, immutable, report_path, code)
    registration = read(REGISTRATION)
    result = read(immutable)
    report = read(report_path)
    if (result["registration_sha256"] != sha(REGISTRATION) or report["registration_sha256"] != sha(REGISTRATION)
            or report["gpu_rows_sha256"] != sha(immutable) or report["gpu_rows_file"] != immutable.name
            or report["scored_pairs"] != pairs):
        raise ValueError("Mismatched sealed forty-update registry, predictions or report")
    provenance = {path.relative_to(ROOT).as_posix(): sha(path)
                  for path in (REGISTRATION, TEN_ANCHOR, immutable, report_path, code)}
    sealed_hashes = read(TEN_ANCHOR)["sources"]
    ten = {}
    for folder, arm in (("stage1_gpu", "Full10"), ("depth_storage", "PackedStorage10")):
        path = PUBLIC / folder / "gpu_rows.json"
        key = path.relative_to(ROOT).as_posix()
        table, digest = snapshot(path, sealed_hashes[key])
        ten[arm], provenance[key] = table["rows"], digest
    return dict(analyze(registration, result, ten), provenance=provenance, sealed_pair_milestone=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=int, choices=range(1, 16), metavar="N",
                        help="Use the immutable sources for N terminal pairs")
    parser.add_argument("--publish", action="store_true", help="Write a new versioned Courtyard scale receipt")
    args = parser.parse_args()
    result = replay(args.pairs)
    target = FORTY / f"courtyard_scale_{args.pairs:02d}.json"
    if args.publish:
        if target.is_file():
            if read(target) != json.loads(json.dumps(result)):
                raise ValueError("The published Courtyard scale result has changed")
        else:
            seal(target, result)
    print(json.dumps({key: result[key] for key in ("completed_forty_seed_coverage", "available_pairs", "cross_horizon")},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
