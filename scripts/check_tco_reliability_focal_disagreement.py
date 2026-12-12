"""Describe whether pre-adaptation horizontal focal mismatch tracks supplied-focal benefit."""

import json
import math
from pathlib import Path
from statistics import correlation, mean


ROOT = Path(__file__).resolve().parents[1] / "results/tco_camera_reliability_v1"
METRICS = ("accuracy_mm", "completeness_mm")


def ranks(values):
    ordered = sorted(values)
    return [mean(i for i, observed in enumerate(ordered, 1) if value == observed) for value in values]


def main():
    def read(name):
        return json.loads((ROOT / name).read_bytes())

    resolution = read("resolution/results.json")
    calibration = read("calibration/readouts.json")
    aspect = read("aspect_transfer/results.json")
    frozen = {(r["job"]["raster_key"], r["job"]["slug"]): r for r in resolution["rows"]
              if r["source"] == "lanczos_control"}
    small = {r["window"]["id"]: (r["scores"]["native"], r["scores"]["525_both"]) for r in calibration["rows"]}
    large = {r["id"]: (r["scores"]["native"], r["scores"]["supplied_focal"]) for r in aspect["rows"]
             if r["panel"] == "fresh_standard"}
    if small.keys() != large.keys() or len(small) != 12:
        raise ValueError("Requires all twelve source windows at both resolutions.")
    panels = {}
    for size, scores in (("224x294", small), ("392x518", large)):
        rows = {}
        for key, (native, supplied) in sorted(scores.items()):
            record = frozen[size, key]
            ratios = record["diagnostics"]["focal_predicted_over_supplied_xy"]
            rows[key] = {
                "recording": record["job"]["recording"],
                "mean_abs_log_frozen_fx_over_supplied": mean(abs(math.log(x)) for x, _ in ratios),
                "both_supplied_focal_gain_percent_vs_native": [100 * (1 - supplied[m] / native[m]) for m in METRICS],
            }
        mismatch = [v["mean_abs_log_frozen_fx_over_supplied"] for v in rows.values()]
        gains = [v["both_supplied_focal_gain_percent_vs_native"] for v in rows.values()]
        panels[size] = {
            "mean_mismatch": mean(mismatch),
            "mean_gains_percent": [mean(axis) for axis in zip(*gains)],
            "within_raster_spearman_rho": [correlation(ranks(mismatch), ranks(axis)) for axis in zip(*gains)],
            "rows": rows,
        }
    result = {
        "purpose": "Retrospective diagnostic requested in the external review. Measures association at each raster separately.",
        "predictor": "Before adaptation, average absolute log horizontal focal disagreement over the five views.",
        "intervention": "After TCO40, substitute supplied fx and fy. Depth, pose and principal point stay fixed.",
        "interpretation": "Twelve matched windows from six rooms. Descriptive ranks only. Changing raster also changes network predictions.",
        "panels": panels,
    }
    out = ROOT / "focal_disagreement.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
