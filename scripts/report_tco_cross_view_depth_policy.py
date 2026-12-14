"""Analyze paired five-view policy choices from public, pre-decision-linked scene scores."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import random
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "results/tco_cross_view_depth_policy_v1"
METRICS = ("accuracy_mm", "completeness_mm")
FROZEN = "FrozenSupplied"
ALWAYS = "TCO40SuppliedFocal"
CAMERA = "camera"
DEPTH = "camera_depth"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def scores(row, arm):
    candidate = row["policies"][arm] if arm in (CAMERA, DEPTH) else arm
    return row["candidates"][candidate]


def gain(row, arm, base):
    return [100 * (1 - scores(row, arm)[m] / scores(row, base)[m]) for m in METRICS]


def means(pairs):
    return [mean(values) for values in zip(*pairs)]


def contrast(rows, arm, base):
    if not rows:
        return None
    gains = [gain(row, arm, base) for row in rows]
    raw = [100 * (1 - mean(scores(r, arm)[m] for r in rows) /
                  mean(scores(r, base)[m] for r in rows)) for m in METRICS]
    return dict(n=len(rows), paired_gain_pct=means(gains), raw_mean_gain_pct=raw,
                both_better=sum(min(g) > 0 for g in gains), any_over_5_worse=sum(min(g) < -5 for g in gains))


def ranks(values):
    ordered = sorted(values)
    return [mean(i for i, item in enumerate(ordered, 1) if item == value) for value in values]


def spearman(xs, ys):
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    a, b = ranks(xs), ranks(ys)
    da, db = [v - mean(a) for v in a], [v - mean(b) for v in b]
    return sum(x * y for x, y in zip(da, db)) / math.sqrt(sum(x*x for x in da) * sum(y*y for y in db))


def grouped(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["dataset"]].append(row)
    return dict(sorted(buckets.items()))


def budget_matched(agree):
    """Randomize which supported skips are escalated, preserving the observed count per dataset."""
    if not agree:
        return None
    groups = {}
    contributions = []
    correlations = {}
    for dataset, rows in grouped(agree).items():
        supported = [r for r in rows if r["signal"]["depth"]["score"] is not None]
        changes = [gain(r, ALWAYS, FROZEN) for r in supported]
        xs = [r["signal"]["depth"]["score"] for r in supported]
        correlations[dataset] = [spearman(xs, [g[i] for g in changes]) for i in range(2)]
        k = sum(r["signal"]["adapt"] for r in supported)
        groups[dataset] = dict(camera_agree=len(rows), supported=len(supported), additional_adaptations=k)
        sums = [tuple(sum(changes[j][metric] for j in choice) for metric in range(2))
                for choice in combinations(range(len(supported)), k)]
        contributions.append(sums)
    dist = [tuple(sum(values) / len(agree) for values in zip(*combination))
            for combination in product(*contributions)]
    expected = means(dist)
    observed = contrast(agree, DEPTH, CAMERA)["paired_gain_pct"]
    has_variation = len(dist) > 1
    tails = [mean(v[i] >= observed[i] - 1e-10 for v in dist) if has_variation else None for i in range(2)]
    return dict(groups=groups, assignments=len(dist), observed_gain_pct=observed, expected_gain_pct=expected,
                selection_advantage_pp=[o - e for o, e in zip(observed, expected)],
                fraction_at_least_as_good=tails, within_dataset_spearman=correlations)


def uncertainty(rows):
    if len(rows) < 2:
        return None
    # Resample whole sites within each observed dataset. The endpoints stay paired.
    groups = [[gain(r, DEPTH, CAMERA) for r in group] for group in grouped(rows).values()]
    rng = random.Random(20261214)
    draws = [means([p for group in groups for p in rng.choices(group, k=len(group))]) for _ in range(10000)]
    return dict(resamples=len(draws), seed=20261214,
                percentile_95=[list(sorted(draw[i] for draw in draws)[j] for j in (249, 9749)) for i in range(2)],
                leave_one_site_out={r["slug"]: contrast([v for v in rows if v is not r], DEPTH, CAMERA)["paired_gain_pct"]
                                    for r in rows})


def panel(rows):
    if not rows:
        return dict(n=0)
    baselines = (FROZEN, ALWAYS, CAMERA, DEPTH, "FrozenNative", "TCO40Native")
    return dict(n=len(rows),
                mean_mm={arm: [mean(scores(r, arm)[m] for r in rows) for m in METRICS] for arm in baselines},
                camera_adapt=sum(r["signal"]["camera_adapt"] for r in rows),
                depth_adapt=sum(r["signal"]["adapt"] for r in rows),
                supported_depth_checks=sum((r["signal"]["depth"] or {}).get("score") is not None for r in rows),
                versus_camera={arm: contrast(rows, arm, CAMERA) for arm in (DEPTH, ALWAYS)},
                versus_always={arm: contrast(rows, arm, ALWAYS) for arm in (CAMERA, DEPTH)},
                versus_frozen={arm: contrast(rows, arm, FROZEN) for arm in (CAMERA, DEPTH, ALWAYS)},
                native_controls={arm: contrast(rows, arm, "FrozenNative") for arm in (FROZEN, ALWAYS, "TCO40Native")})


def verified_rows():
    roster = read(PUBLIC / "fresh_packets.json")["rooms"]
    threshold = read(PUBLIC / "development_threshold.json")["depth_threshold"]
    if len(roster) != 16 or len({(r["dataset"], r["site_group"]) for r in roster}) != len(roster):
        raise ValueError("Unexpected site roster")
    rows = []
    for registered in roster:
        slug = registered["slug"]
        path = PUBLIC / "cells" / (slug + ".json")
        if not path.exists():
            continue
        row = read(path)
        decision_file = PUBLIC / "decisions" / path.name
        if row["decision_sha256"] != digest(decision_file) or row["signal"] != read(decision_file)["signal"]:
            raise ValueError(f"{slug}: score does not match the sealed decision")
        if any(row[k] != registered[k] for k in ("slug", "dataset", "site_group", "input_sha256", "reference_sha256")):
            raise ValueError(f"{slug}: wrong paired geometry or group")
        s = row["signal"]
        feature = (s["depth"] or {}).get("score")
        camera_expected = (s["camera_features"]["rotation_deg"] >= 1.0 or
                           s["camera_features"]["absolute_log_focal"] >= math.log(1.10))
        want = camera_expected or (feature is not None and feature > threshold)
        if s["camera_adapt"] != camera_expected or s["adapt"] != want or s["depth_threshold"] != threshold:
            raise ValueError(f"{slug}: decision fails registered thresholds")
        if row["policies"] != {CAMERA: ALWAYS if camera_expected else FROZEN, DEPTH: ALWAYS if want else FROZEN}:
            raise ValueError(f"{slug}: choice does not match saved geometry")
        for candidate in row["candidates"].values():
            if any(not math.isfinite(candidate[m]) or candidate[m] <= 0 for m in METRICS):
                raise ValueError(f"{slug}: invalid error")
        rows.append(row)
    return roster, rows


def analyze(roster, rows):
    agree = [r for r in rows if not r["signal"]["camera_adapt"]]
    switched = [r for r in agree if r["signal"]["adapt"]]
    counts = {}
    for key, items in (("extra_adaptations", switched), ("retained_skips", [r for r in agree if not r["signal"]["adapt"]])):
        b = [gain(r, ALWAYS, FROZEN) for r in items]
        counts[key] = dict(total=len(b), beneficial_on_both=sum(min(v)>0 for v in b),
                           harmful_on_both=sum(max(v)<0 for v in b),
                           mixed_or_tied=sum(min(v)<=0<=max(v) for v in b),
                           harmful_over_5_on_either=sum(min(v)<-5 for v in b))
    result = dict(registered=len(roster), scored=len(rows), complete=len(roster)==len(rows),
                metric_order=list(METRICS), all_sites=panel(rows), camera_agree=panel(agree),
                camera_disagree=panel([r for r in rows if r["signal"]["camera_adapt"]]),
                by_dataset={name:panel(group) for name, group in grouped(rows).items()},
                camera_agree_by_dataset={name:panel(group) for name, group in grouped(agree).items()},
                selection_counts=counts, matched_random=budget_matched(agree), uncertainty=uncertainty(agree))
    if not rows:
        return result
    costs = {key:mean(r["timings"]["estimates"][key]["estimated_post_checkpoint_seconds"] for r in rows)
             for key in (CAMERA, DEPTH, "always_tco40")}
    result["mean_estimated_post_checkpoint_seconds"] = costs
    if len(rows) == len(roster):
        random_result = result["matched_random"]
        checks = {
            "improves_both_paired_errors_on_camera_agreement": bool(agree) and
                min(result["camera_agree"]["versus_camera"][DEPTH]["paired_gain_pct"]) > 0,
            "beats_both_same_budget_expectations": bool(random_result) and
                min(random_result["selection_advantage_pp"]) > 1e-10,
            "has_extra_adaptation_and_supported_skip": bool(switched) and
                any(r["signal"]["depth"]["score"] is not None and not r["signal"]["adapt"] for r in agree),
            "within_five_percent_of_always_on_both": min(result["all_sites"]["versus_always"][DEPTH]["paired_gain_pct"]) >= -5,
            "lower_time_than_always": costs[DEPTH] < costs["always_tco40"],
        }
        checks["selection_lead"] = all(checks[key] for key in (
            "improves_both_paired_errors_on_camera_agreement", "beats_both_same_budget_expectations",
            "has_extra_adaptation_and_supported_skip"))
        checks["deployment_lead"] = all(checks.values())
        result["registered_checks"] = checks
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    roster, rows = verified_rows()
    result = analyze(roster, rows)
    if args.output:
        args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
