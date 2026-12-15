"""Replay the twelve triggered camera readout comparisons on CPU."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from tco_step8_depth_agreement import evaluate_step8


STUDY = "tco_cross_view_depth_policy_v1"
RESULTS = Path(__file__).resolve().parents[1] / "results" / STUDY
METRICS = ("accuracy_mm", "completeness_mm")
FROZEN = ("FrozenSupplied", "FrozenNative")
ADAPTED = ("TCO40SuppliedFocal", "TCO40Native")


def load_prediction(run, cell, method, stage):
    files = sorted((run / cell["slug"] / method).glob("attempt_*/model/prediction.npz"))
    for path in files:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest == cell[stage]["prediction_sha256"]:
            with np.load(path, allow_pickle=False) as prediction:
                return evaluate_step8(
                    prediction["depth"], prediction["extrinsics"], prediction["intrinsics"]
                )["score"]
    raise ValueError(f"Missing checksum-matched {method} prediction for {cell['slug']}")


def compare(candidates, frozen, adapted):
    reduction = {
        metric: 100 * (1 - candidates[adapted][metric] / candidates[frozen][metric])
        for metric in METRICS
    }
    values = reduction.values()
    verdict = "both_improved" if min(values) > 0 else "both_worsened" if max(values) < 0 else "mixed_or_tied"
    return dict(verdict=verdict, reduction_percent=reduction)


def rank(values):
    values = np.array(values)
    return [(values < value).sum() + ((values == value).sum() - 1) / 2 for value in values]


def spearman(rows, key, metric):
    x = rank([row["frozen_only"][key] for row in rows])
    y = rank([row["post_hoc"]["comparisons"]["FrozenSupplied__TCO40SuppliedFocal"]
              ["reduction_percent"][metric] for row in rows])
    return float(np.corrcoef(x, y)[0, 1])


def analyze(run):
    rows = []
    comparisons = {f"{frozen}__{adapted}": (frozen, adapted)
                   for frozen, adapted in product(FROZEN, ADAPTED)}
    for path in sorted((RESULTS / "cells").glob("*.json")):
        cell = json.loads(path.read_text(encoding="utf-8"))
        signal = cell["signal"]
        if signal["camera_adapt"] or not signal["adapt"]:
            continue
        candidates = cell["candidates"]
        rows.append(dict(
            slug=cell["slug"], dataset=cell["dataset"],
            frozen_only=dict(
                native_depth_disagreement=load_prediction(run, cell, "FrozenVGGT", "frozen"),
                supplied_depth_disagreement=signal["depth"]["score"],
            ),
            post_hoc=dict(
                adapted_native_depth_disagreement=load_prediction(run, cell, "TCO40", "adapted"),
                reference_valid_points=candidates["FrozenSupplied"]["valid_points"],
                errors_mm={key: {metric: candidates[key][metric] for metric in METRICS}
                           for key in (*FROZEN, *ADAPTED)},
                comparisons={key: compare(candidates, *pair) for key, pair in comparisons.items()},
            ),
        ))
    if len(rows) != 12:
        raise ValueError(f"Expected 12 depth-only triggers, found {len(rows)}")
    panels = {"all": rows, **{dataset: [row for row in rows if row["dataset"] == dataset]
                             for dataset in sorted({row["dataset"] for row in rows})}}
    panel_summary = {}
    for name, panel in panels.items():
        table = {}
        for key in comparisons:
            items = [row["post_hoc"]["comparisons"][key] for row in panel]
            table[key] = dict(
                verdict_counts={verdict: sum(item["verdict"] == verdict for item in items)
                                for verdict in ("both_improved", "both_worsened", "mixed_or_tied")},
                mean_reduction_percent={
                    metric: float(np.mean([item["reduction_percent"][metric] for item in items]))
                    for metric in METRICS
                },
            )
        panel_summary[name] = dict(
            comparisons=table,
            descriptive_spearman_frozen_vs_supplied_policy_benefit={
                key: {metric: spearman(panel, key, metric) for metric in METRICS}
                for key in ("native_depth_disagreement", "supplied_depth_disagreement")
            },
        )
    max_readout_delta = {
        "__".join(pair): {
            metric: max(abs(row["post_hoc"]["errors_mm"][pair[0]][metric]
                            - row["post_hoc"]["errors_mm"][pair[1]][metric]) for row in rows)
            for metric in METRICS
        }
        for pair in (FROZEN, ADAPTED)
    }
    return dict(
        interpretation="Frozen-only features precede adaptation. All reference errors and "
                       "adapted consistency are post hoc. Correlations are exploratory and "
                       "condition on the original depth-only trigger.",
        rows=rows, panel_summary=panel_summary, max_absolute_readout_delta_mm=max_readout_delta,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("E:/ResearchData/TCO/runs") / STUDY / "models")
    parser.add_argument("--output", type=Path, default=RESULTS / "trigger_camera_readouts.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.models), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
