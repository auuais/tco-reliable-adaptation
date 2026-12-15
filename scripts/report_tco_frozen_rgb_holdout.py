"""Join sealed frozen RGB scores to the existing depth-policy outcomes."""

import argparse
from pathlib import Path
from statistics import mean, median

from probe_tco_frozen_rgb_holdout import digest, read, write
from report_tco_cross_view_depth_policy import ALWAYS, FROZEN, METRICS, PUBLIC, gain, grouped, spearman


def correlate(rows, field):
    scores = [row["rgb_score"] for row in rows]
    targets = list(zip(*(row[field] for row in rows)))
    return [spearman(scores, values) for values in targets]


def summarize(rows):
    if not rows:
        return None
    return dict(n=len(rows), median_rgb_score=median(r["rgb_score"] for r in rows),
                mean_gain_pct=[mean(values) for values in zip(*(r["gain_pct"] for r in rows))],
                both_better=sum(min(r["gain_pct"]) > 0 for r in rows))


def describe(rows):
    influence = {row["slug"]: correlate([r for r in rows if r is not row], "gain_pct") for row in rows}
    return dict(all=summarize(rows), positive_rgb=summarize([r for r in rows if r["rgb_score"] > 0]),
                nonpositive_rgb=summarize([r for r in rows if r["rgb_score"] <= 0]),
                rgb_gain_spearman=correlate(rows, "gain_pct"),
                rgb_frozen_error_spearman=correlate(rows, "frozen_error_mm"),
                rgb_depth_disagreement_spearman=spearman([r["rgb_score"] for r in rows],
                                                         [r["depth_disagreement"] for r in rows]),
                rgb_gain_leave_one_site_out=influence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_path", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    sealed = read(args.score_path)
    rows = []
    for rgb in sealed["rows"]:
        slug = rgb["slug"]
        path = PUBLIC / "cells" / f"{slug}.json"
        label = read(path)
        if (label["decision_sha256"] != rgb["decision_sha256"]
                or label["input_file_sha256"] != rgb["packet_sha256"]
                or label["frozen"]["prediction_sha256"] != rgb["frozen_sha256"]):
            raise ValueError(f"Outcome provenance differs from RGB seal: {slug}")
        if rgb["score"] is not None:
            rows.append(dict(slug=slug, dataset=rgb["dataset"], rgb_score=rgb["score"],
                             supported_sources=rgb["supported_sources"], joint_patches=rgb["joint_patches"],
                             mean_sign_agreement=mean(r["sign_agreement"] for r in rgb["support"]
                                                      if "sign_agreement" in r),
                             depth_disagreement=label["signal"]["depth"]["score"],
                             frozen_error_mm=[label["candidates"][FROZEN][metric] for metric in METRICS],
                             gain_pct=gain(label, ALWAYS, FROZEN), label_sha256=digest(path)))
    write(args.destination, dict(score_sha256=digest(args.score_path), metrics=METRICS,
                                 pooled=describe(rows), datasets={k: describe(v) for k, v in grouped(rows).items()},
                                 rows=rows))


if __name__ == "__main__":
    main()
