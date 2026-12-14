"""Show whether the frozen depth score ranks sites by the value of running TCO40."""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from report_tco_cross_view_depth_policy import ALWAYS, FROZEN, PUBLIC, gain, read, verified_rows


def main():
    roster, rows = verified_rows()
    if len(rows) != len(roster):
        raise ValueError("The final figure requires every paired site")
    eligible = [r for r in rows if not r["signal"]["camera_adapt"]]
    support = [r for r in eligible if r["signal"]["depth"]["score"] is not None]
    if not support:
        return
    cutoff = 100 * read(PUBLIC / "development_threshold.json")["depth_threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharex=True, constrained_layout=True)
    markers = {"arkitscenes": "^", "hypersim": "o"}
    colors = {True: "#146858", False: "#7b558d"}
    for index, ax in enumerate(axes):
        groups = defaultdict(list)
        for row in support:
            groups[row["dataset"], row["signal"]["adapt"]].append(row)
        for (dataset, adapt), items in groups.items():
            x = [100*r["signal"]["depth"]["score"] for r in items]
            y = [gain(r, ALWAYS, FROZEN)[index] for r in items]
            ax.scatter(x, y, color=colors[adapt], marker=markers[dataset],
                       s=64, edgecolors="white", linewidths=.6, alpha=.9, zorder=3)
        ax.axvline(cutoff, color="#333333", linestyle="--", linewidth=1)
        ax.axhline(0, color="#333333", linewidth=1)
        ax.grid(axis="y", alpha=.18)
        ax.set_title(("Accuracy", "Completeness")[index], fontweight="bold", loc="left")
        ax.set_xlabel("Frozen cross-view depth disagreement")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}%"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}%"))
        for edge in ("right", "top"):
            ax.spines[edge].set_visible(False)
    axes[0].set_ylabel("Error reduction from running TCO40\nversus frozen with supplied cameras")
    handles = [Line2D([], [], color=color, lw=0, marker="o", label=label)
               for color, label in ((colors[True], "Extra adaptation"), (colors[False], "Retained skip"))]
    handles.append(Line2D([], [], color="#333333", linestyle="--", label="Development cutoff"))
    axes[1].legend(handles=handles, fontsize=8, frameon=True)
    fig.suptitle(f"Depth-based choices on {len(support)} supported camera-agreeing sites",
                 fontweight="bold", fontsize=14)
    fig.savefig(PUBLIC / "depth_selection.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
