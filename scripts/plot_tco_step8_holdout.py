"""Plot native paired effects from the step-8 holdout summary."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(summary, target):
    sites = summary["fresh_sites"]
    office = summary["office"]
    contrasts = (
        ("step8/final10", "Step 8 vs PackedStorage10", "#12807a", "o"),
        ("effective_mean/final10", "Mean 6–10 vs PackedStorage10", "#8556a8", "s"),
        ("effective_mean/step8", "Mean 6–10 vs Step 8", "#2c64a0", "D"),
    )
    labels = [*(site.replace("__", "/") for site in sites), "Fresh site mean",
              f"Historical Office ({office.replace('__', '/')})"]
    figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(13, 6))
    for metric, title, axis in zip(("accuracy_mm", "completeness_mm"), ("Accuracy", "Completeness"), axes):
        endpoint = summary["endpoints"][f"native {metric}"]
        blocks = [endpoint["sites"][site].get("effects", {}) for site in sites]
        blocks += [endpoint.get("fresh_effects", {}), endpoint["sites"][office].get("effects", {})]
        for offset, (key, _, color, marker) in zip((-0.20, 0, 0.20), contrasts):
            for row, block in enumerate(blocks):
                if key in block:
                    axis.scatter(block[key]["percent"], row + offset, color=color, marker=marker, s=49,
                                 edgecolor="white", linewidth=0.5, zorder=3)
        axis.axvline(0, color="#505050", linewidth=0.85)
        axis.axvline(5, color="#ba5747", linewidth=0.85, linestyle="--")
        axis.axhline(len(sites) - 0.5, color="#ddd", linewidth=0.8)
        axis.axhline(len(sites) + 0.5, color="#ddd", linewidth=0.8)
        axis.grid(axis="x", alpha=0.18)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Paired change (%)")
        axis.set_yticks(range(len(labels)))
        axis.set_yticklabels(labels)
        axis.set_ylim(len(labels) - 0.5, -0.5)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    handles = [Line2D([], [], color=color, marker=marker, linestyle="None", label=label)
               for _, label, color, marker in contrasts]
    handles.append(Line2D([], [], color="#ba5747", linestyle="--", label="+5% worsening ceiling"))
    figure.legend(handles=handles, ncol=2, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.015))
    figure.suptitle("Native-camera surface distances on the step-8 holdout", x=0.03, ha="left",
                    fontweight="bold")
    figure.text(0.03, 0.91, "Two fixed seeds per scene. Negative values favor the first method.", color="#444")
    figure.tight_layout(rect=(0.015, 0.14, 0.99, 0.88))
    figure.savefig(target, dpi=220)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
