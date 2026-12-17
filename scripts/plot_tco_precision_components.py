"""Plot the primary Faro errors with matched seed points and equal-seed site effects."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter

from report_tco_precision_components import CONTROLS, HYBRIDS, PUBLIC, SEEDS, SITES, read

LABELS = {"target_only": "Target only", "pose_only": "Pose decode/loss only", "stock": "stock", "stable": "full fix"}
STYLES = {7: ("#11796e", "o", -0.19), 17: ("#365f99", "s", -0.06), 42: ("#a45125", "^", 0.07)}
INK = "#172733"


def plot(summary, output):
    result = summary["readouts"][summary["primary_readout"]]["comparisons"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.8), sharey=True, sharex="row", layout="constrained")
    columns = [(arm, control) for arm in HYBRIDS for control in CONTROLS]
    for i, metric in enumerate(("Accuracy error", "Completeness error")):
        for j, (arm, control) in enumerate(columns):
            ax = axes[i, j]
            effect = result[arm][control]
            for y, site in enumerate(SITES):
                rows = {r["seed"]: r for r in effect["by_pair"] if r["site"] == site}
                for seed in SEEDS:
                    color, marker, offset = STYLES[seed]
                    ax.scatter(rows[seed]["change_pct"][i], y + offset, color=color, marker=marker, s=23, zorder=3)
                ax.scatter(effect["by_site_pct"][site][i], y + .20, color=INK, marker="D", s=29, zorder=4)
            bounds = effect["current_seed7"]["bounds_pct"][i]
            ax.hlines(4, *bounds, color="#80558b", lw=2)
            ax.scatter(effect["pooled_pct"][i], 4, color=INK, marker="D", s=33, zorder=4)
            ax.axvline(0, color="#6c7780", lw=.9)
            if i == 1 and control == "stock":
                ax.axvline(5, color="#80558b", lw=.8, linestyle="--")
            ax.axhline(3.57, color="#d9e0e4")
            ax.grid(axis="x", color="#e1e6e9")
            ax.set_axisbelow(True)
            for spine in ("top", "left", "right"):
                ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color("#b9c6ce")
            ax.set(yticks=range(5), yticklabels=[site.split("__")[1] for site in SITES] + ["Equal-site mean"],
                   ylim=(4.48, -.52), xlabel=f"{metric} change")
            ax.xaxis.set_major_locator(MultipleLocator(10))
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            ax.tick_params(axis="y", length=0)
            if i == 0:
                ax.set_title(f"{LABELS[arm]} vs {LABELS[control]}", loc="left", color=INK, fontsize=11, fontweight="bold")
    handles = [Line2D([], [], color=color, marker=marker, linestyle="", label=f"Seed {seed}")
               for seed, (color, marker, _) in STYLES.items()]
    handles += [Line2D([], [], color=INK, marker="D", linestyle="", label="Geometric mean"),
                Line2D([], [], color="#80558b", label="Range across seed-7 control substitutions"),
                Line2D([], [], color="#80558b", linestyle="--", label="Completeness limit vs stock")]
    fig.suptitle("Faro geometry with supplied cameras and normalized depth", fontsize=15, color=INK, fontweight="bold")
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    fig.savefig(output, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=PUBLIC / "geometry_summary.json")
    parser.add_argument("--output", type=Path, default=PUBLIC / "paired_geometry.png")
    args = parser.parse_args()
    plot(read(args.summary), args.output)


if __name__ == "__main__":
    main()
