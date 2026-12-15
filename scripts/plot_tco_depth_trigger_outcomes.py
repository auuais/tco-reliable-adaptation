"""Render the CPU retrospective as a score-ordered scientific figure."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter

from report_tco_cross_view_depth_policy import PUBLIC, read


INK = "#19252f"
MUTED = "#4a5965"
GAIN = "#146858"
LOSS = "#9e3937"
INTERVAL = "#e8edf1"
DATASETS = {"hypersim": "Hypersim", "arkitscenes": "ARKitScenes"}


def plot(report, output):
    cases = sorted(report["cases"], key=lambda case: case["features"]["depth_score"])
    interval = report["post_hoc_success_score_interval"]
    low, high = [100 * bound for bound in interval["inclusive_bounds"]]
    retained_harms = set(interval["retained_harm_slugs"])
    fig, (left, scores, right) = plt.subplots(
        1, 3, figsize=(9.2, 5.9), gridspec_kw={"width_ratios": [2.75, 3.7, 2.65]},
        sharey=True,
    )
    fig.subplots_adjust(left=0.045, right=0.955, top=0.77, bottom=0.15, wspace=0.07)
    fig.text(0.045, 0.939, "Depth disagreement and adaptation outcome", color=INK,
             fontsize=19, fontweight="bold")
    fig.text(0.045, 0.889, "12 sites escalated by the frozen depth gate", color=MUTED, fontsize=11)
    for ax in (left, scores, right):
        ax.set_ylim(len(cases) - 0.5, -0.5)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    left.set_xlim(0, 1)
    right.set_xlim(0, 1)
    left.set_axis_off()
    right.set_axis_off()
    scores.set_xscale("log")
    scores.set_xlim(0.34, 58)
    scores.set_xticks([0.4, 1, 3, 10, 30])
    scores.xaxis.set_minor_locator(NullLocator())
    scores.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    scores.tick_params(axis="x", colors=MUTED, length=0, labelsize=9, pad=6)
    scores.grid(axis="x", color="#d4dce2", linewidth=0.7)
    scores.axvspan(low, high, color=INTERVAL, zorder=0)
    scores.set_title("Frozen depth disagreement", fontsize=10, fontweight="bold",
                     color=INK, pad=12)
    for ax, x, title in (
        (left, 0.01, "Site"),
        (left, 0.985, "Score"),
        (right, 0.37, "Accuracy"),
        (right, 0.97, "Completeness"),
    ):
        ax.text(x, 1.035, title, transform=ax.transAxes, ha="left" if title == "Site" else "right",
                color=INK, fontsize=10, fontweight="bold")

    for pos, case in enumerate(cases):
        dataset = DATASETS[case["dataset"]]
        parts = case["slug"].split("__")
        name = f"{dataset}  {parts[1]}"
        score = 100 * case["features"]["depth_score"]
        benefit = case["outcome"] == "both_better"
        harm = case["slug"] in retained_harms
        if harm:
            for ax in (left, right):
                ax.axhspan(pos - 0.47, pos + 0.47, color=INTERVAL, zorder=0)
        for ax in (left, scores, right):
            ax.axhline(pos + 0.5, color="#dce4e9", linewidth=0.6, zorder=1)
        left.text(0.01, pos, name, va="center", color=INK, fontsize=9,
                  fontweight="bold" if harm else "normal")
        left.text(0.985, pos, f"{score:.3f}%", ha="right", va="center",
                  color=MUTED, fontsize=9)
        scores.scatter(score, pos, s=37, marker="o" if benefit else "X",
                       color=GAIN if benefit else LOSS, zorder=3)
        for x, metric in ((0.37, "accuracy_mm"), (0.97, "completeness_mm")):
            value = case["gain_pct"][metric]
            right.text(x, pos, f"{value:+.1f}%".replace("-", "−"), ha="right", va="center",
                       color=GAIN if value > 0 else LOSS, fontsize=10,
                       fontweight="bold" if harm else "normal")

    fig.text(0.045, 0.065, "Compared with camera-only. Positive = lower error. Negative = higher error.",
             color=INK, fontsize=9)
    fig.text(0.045, 0.029, "Shading marks the post hoc interval spanning the four gains. Bold rows are the two harms inside it.",
             color=MUTED, fontsize=9)
    fig.savefig(output, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PUBLIC / "trigger_outcome_analysis.json")
    parser.add_argument("--output", type=Path, default=PUBLIC / "trigger_outcomes.png")
    args = parser.parse_args()
    plot(read(args.input), args.output)


if __name__ == "__main__":
    main()
