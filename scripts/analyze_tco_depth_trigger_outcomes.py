"""Compare sealed frozen features for sites escalated only by the depth gate."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from itertools import combinations, product
import json
from pathlib import Path
from statistics import median

from report_tco_cross_view_depth_policy import (
    CAMERA, DEPTH, METRICS, PUBLIC, contrast, digest, gain, grouped, verified_rows,
)


BENEFIT = "both_better"
HARM = "both_worse"
FEATURES = {
    "depth_score": "Maximum of the five per-view median relative depth residuals.",
    "supported_pairs": "Number of pairs passing bilateral overlap and baseline support.",
    "median_bilateral_overlap": "Median of the smaller directional overlap per supported pair.",
    "median_baseline_to_depth": "Median supplied baseline divided by the larger scaled frozen depth median per supported pair.",
    "rotation_deg": "Frozen native versus supplied camera rotation feature used by the gate.",
    "absolute_log_focal": "Frozen native versus supplied focal feature used by the gate.",
    "log_baseline_scale_span": "Log of max/min supplied-to-native baseline ratio across eligible pairs. Invariant to inverting the ratios.",
}


def summarize_case(row):
    signal = row["signal"]
    depth = signal["depth"]
    pairs = [pair for pair in depth["pairs"] if pair["score"] is not None]
    if len(pairs) != depth["supported_pairs"] or depth["score"] is None or not pairs:
        raise ValueError(f'{row["slug"]}: inconsistent escalation support')
    scale_min, scale_max = depth["scale_range"]
    # The platform math libraries differ by one ULP for a recorded baseline ratio.
    # Keep the original binary64 ratio and use the same rounded logarithm on every host.
    with localcontext() as context:
        context.prec = 60
        log_scale_span = float(Decimal.from_float(scale_max / scale_min).ln())
    gains = gain(row, DEPTH, CAMERA)
    outcome = BENEFIT if min(gains) > 0 else HARM if max(gains) < 0 else "mixed_or_tied"
    return {
        "slug": row["slug"],
        "dataset": row["dataset"],
        "site_group": row["site_group"],
        "outcome": outcome,
        "gain_pct": dict(zip(METRICS, gains)),
        "features": {
            "depth_score": depth["score"],
            "supported_pairs": len(pairs),
            "median_bilateral_overlap": median(min(pair["overlap"]) for pair in pairs),
            "median_baseline_to_depth": median(pair["baseline_to_depth"] for pair in pairs),
            "rotation_deg": signal["camera_features"]["rotation_deg"],
            "absolute_log_focal": signal["camera_features"]["absolute_log_focal"],
            "log_baseline_scale_span": log_scale_span,
        },
    }


def describe(cases, feature):
    benefits = [case["features"][feature] for case in cases if case["outcome"] == BENEFIT]
    harms = [case["features"][feature] for case in cases if case["outcome"] == HARM]
    comparisons = [(x > y) + 0.5 * (x == y) for x, y in product(benefits, harms)]
    auc = sum(comparisons) / len(comparisons) if comparisons else None
    return {
        "benefit_median": median(benefits) if benefits else None,
        "harm_median": median(harms) if harms else None,
        "benefit_harm_pairs": len(comparisons),
        "auc_higher_predicts_benefit": auc,
        "auc_in_observed_direction": max(auc, 1 - auc) if auc is not None else None,
        "auc_direction": (
            None if auc is None else "higher" if auc > 0.5 else "lower" if auc < 0.5 else "neutral"
        ),
    }


def panel(cases):
    return {
        "outcomes": dict(Counter(case["outcome"] for case in cases)),
        "features": {feature: describe(cases, feature) for feature in FEATURES},
    }


def endpoint_medians(cases):
    return {
        outcome: {
            metric: median(case["gain_pct"][metric] for case in cases if case["outcome"] == outcome)
            for metric in METRICS
        }
        for outcome in sorted({case["outcome"] for case in cases})
    }


def threshold_routes(rows):
    routes = {
        "camera_adapt": [],
        "depth_escalate": [],
        "supported_skip": [],
        "unsupported_skip": [],
    }
    for row in rows:
        signal = row["signal"]
        if signal["camera_adapt"]:
            route = "camera_adapt"
        elif signal["adapt"]:
            route = "depth_escalate"
        elif signal["depth"]["score"] is None:
            route = "unsupported_skip"
        else:
            route = "supported_skip"
        routes[route].append(row["slug"])
    return {route: {"n": len(slugs), "slugs": slugs} for route, slugs in routes.items()}


def interval_diagnostic(rows, cases):
    successful = [case["features"]["depth_score"] for case in cases if case["outcome"] == BENEFIT]
    low, high = min(successful), max(successful)
    retained = [case for case in cases if low <= case["features"]["depth_score"] <= high]
    retained_slugs = {case["slug"] for case in retained}
    hypothetical = [
        dict(row, policies={**row["policies"], DEPTH: row["policies"][CAMERA]})
        if row["slug"] not in retained_slugs else row
        for row in rows
    ]
    return {
        "definition": "Post hoc inclusive interval from the minimum to maximum observed benefit score, applied only to the original depth escalations. Its bounds use the same endpoint outcomes used to describe performance.",
        "inclusive_bounds": [low, high],
        "retained_outcomes": dict(Counter(case["outcome"] for case in retained)),
        "retained_slugs": [case["slug"] for case in retained],
        "retained_harm_slugs": [case["slug"] for case in retained if case["outcome"] == HARM],
        "metric_order": METRICS,
        "original_vs_camera": contrast(rows, DEPTH, CAMERA),
        "interval_vs_camera": contrast(hypothetical, DEPTH, CAMERA),
    }


def depth_score_permutation(cases):
    binary = [case for case in cases if case["outcome"] in (BENEFIT, HARM)]
    scores = [case["features"]["depth_score"] for case in binary]
    strata = grouped([dict(case, index=index) for index, case in enumerate(binary)])
    labelings = [
        list(combinations([case["index"] for case in stratum],
                          sum(case["outcome"] == BENEFIT for case in stratum)))
        for stratum in strata.values()
    ]

    def lower_wins(benefits):
        return sum((scores[i] < scores[j]) + 0.5 * (scores[i] == scores[j])
                   for i in benefits for j in range(len(scores)) if j not in benefits)

    observed = lower_wins({i for i, case in enumerate(binary) if case["outcome"] == BENEFIT})
    distribution = [lower_wins({i for stratum in labeling for i in stratum})
                    for labeling in product(*labelings)]
    return {
        "definition": "Exploratory fixed-score enumeration. Preserve each dataset's observed number of benefit labels, pool the benefit-harm comparisons, and count labelings with at least as many lower-score wins as observed, with half credit for ties.",
        "observed_lower_score_wins": observed,
        "assignments": len(distribution),
        "assignments_at_least_as_many_wins": sum(value >= observed for value in distribution),
        "fraction_at_least_as_many_wins": sum(value >= observed for value in distribution) / len(distribution),
    }


def analyze():
    roster, rows = verified_rows()
    if len(rows) != len(roster):
        raise ValueError("The registered score roster is incomplete")
    cases = [summarize_case(row) for row in rows
             if row["signal"]["adapt"] and not row["signal"]["camera_adapt"]]
    by_dataset = grouped(cases)
    leave_one_out = {
        case["slug"]: panel([other for other in cases if other is not case])
        for case in cases
    }
    sources = [PUBLIC / "fresh_packets.json", PUBLIC / "development_threshold.json"]
    sources.extend(PUBLIC / folder / (row["slug"] + ".json")
                   for row in rows for folder in ("cells", "decisions"))
    return {
        "scored_sites": len(rows),
        "escalated_sites": len(cases),
        "cohort": "Camera policy chose FrozenSupplied and camera-depth policy chose TCO40SuppliedFocal.",
        "depth_threshold": rows[0]["signal"]["depth_threshold"],
        "outcome_definition": "Gain is 100 * (1 - adapted error / frozen error). Benefit and harm require both metrics to move strictly in the same direction.",
        "rank_auc_definition": "Fraction of benefit-harm site pairs where benefit has the higher feature, with half credit for ties. AUC in the observed direction is max(AUC, 1 - AUC) within each panel. Mixed or tied outcomes are excluded from rank AUC and feature medians.",
        "scope": "Retrospective descriptions conditional on escalation. Leave-one-site-out measures influence on these descriptive ranks. The interval and label permutation are exploratory and use the same sites that motivated them.",
        "policy_routes": threshold_routes(rows),
        "median_endpoint_gain_pct_by_outcome": endpoint_medians(cases),
        "feature_definitions": FEATURES,
        "pooled": panel(cases),
        "by_dataset": {dataset: panel(items) for dataset, items in by_dataset.items()},
        "leave_one_site_out": leave_one_out,
        "post_hoc_success_score_interval": interval_diagnostic(rows, cases),
        "post_hoc_depth_score_permutation": depth_score_permutation(cases),
        "source_sha256_relative_to_results_directory": {
            source.relative_to(PUBLIC).as_posix(): digest(source) for source in sources
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PUBLIC / "trigger_outcome_analysis.json")
    args = parser.parse_args()
    args.output.write_bytes((json.dumps(analyze(), indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
