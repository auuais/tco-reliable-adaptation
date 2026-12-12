"""Recompute camera-readout gains from public errors, weighting each physical group equally."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


PUBLIC = Path(__file__).resolve().parents[1] / "results" / "tco_camera_reliability_v1"
METRICS = ("accuracy_mm", "completeness_mm")


def group_summary(rows, method, baseline):
    gains = defaultdict(list)
    for group, scores in rows:
        if not group:
            raise ValueError("Missing independent group identifier")
        deltas = []
        for metric in METRICS:
            candidate, reference = scores[method][metric], scores[baseline][metric]
            if not (math.isfinite(candidate) and math.isfinite(reference) and candidate >= 0 and reference > 0):
                raise ValueError(f"Invalid {metric} for {group}")
            deltas.append(100 * (1 - candidate / reference))
        gains[group].append(deltas)
    by_group = {group: [mean(axis) for axis in zip(*items)] for group, items in sorted(gains.items())}
    leave_out = {
        group: [mean(axis) for axis in zip(*(v for k, v in by_group.items() if k != group))]
        for group in by_group if len(by_group) > 1
    }
    return {
        "windows": len(rows), "groups": len(gains),
        "both_improved_windows": sum(min(pair) > 0 for items in gains.values() for pair in items),
        "either_over_5_percent_worse_windows": sum(min(pair) < -5 for items in gains.values() for pair in items),
        "group_mean_paired_reduction_percent": by_group,
        "macro_gain_percent": [mean(axis) for axis in zip(*by_group.values())],
        "leave_one_group_out_macro_gain_percent": leave_out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    calibration = json.loads((PUBLIC / "calibration/readouts.json").read_bytes())
    aspect = json.loads((PUBLIC / "aspect_transfer/results.json").read_bytes())
    pairs = [(row["window"]["recording"].split("/")[0], row["scores"]) for row in calibration["rows"]]
    panels = {"fresh_reduced": {base: group_summary(pairs, "vertical_aspect", base)
                               for base in ("same_supplied_frozen", "native", "525_both")}}
    for panel in ("earlier_low", "fresh_standard", "heldout"):
        rows = [row for row in aspect["rows"] if row["panel"] == panel]
        if len(rows) != aspect["coverage"][panel]["paired"] or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Coverage or identity mismatch for {panel}")
        if not rows:
            continue
        pairs = []
        for row in rows:
            window = row["window"]
            group = window.get("site_group") or window["recording"].split("/")[0]
            pairs.append((f"{row['dataset']}/{group}", row["scores"]))
        panels[panel] = {base: group_summary(pairs, "aspect_repair", base)
                         for base in ("frozen_supplied", "native", "supplied_focal")}
    result = {
        "purpose": "Retrospective sensitivity to the representation of the sampled rooms or sites.",
        "aggregation": "Compute each matched percent error reduction, average windows within each group, then weight groups equally.",
        "interpretation": "Leave-one-group-out values are descriptive. Endpoints are accuracy and completeness, in that order.",
        "panels": panels,
    }
    contents = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(contents, encoding="utf-8")
    else:
        print(contents, end="")


if __name__ == "__main__":
    main()
