"""Plot the paired focal-only gains from the final scored 224×294 panel."""

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator


PUBLIC = Path(__file__).resolve().parents[1] / "results/tco_fresh_focal_v1"
METRICS = {"accuracy_mm": "Accuracy error", "completeness_mm": "Completeness error"}
RECORDINGS = {
    "chess/seq-05": "Chess 05",
    "fire/seq-04": "Fire 04",
    "heads/seq-01": "Heads 01",
    "office/seq-09": "Office 09",
    "redkitchen/seq-14": "Red Kitchen 14",
    "stairs/seq-04": "Stairs 04",
}
STRIDES = {20: ("#146B94", "o"), 80: ("#BA561E", "D")}


def paired_gains(report):
    rows = [row for row in report["rows"] if row["window"]["raster"] == [224, 294]]
    gains = {(row["window"]["recording"], row["window"]["stride_frames"]):
             row["improvement_percent"]["TCOFocalOnly"] for row in rows if row["paired"]}
    expected = {(room, stride) for room in RECORDINGS for stride in STRIDES}
    if (len(rows) != len(expected) or gains.keys() != expected or
            any(not isfinite(value[key]) for value in gains.values() for key in METRICS)):
        raise ValueError("The 224×294 chart requires all 12 finite, registered, paired scores")
    return gains


def plot(gains, output, report_hash):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#1E2B34",
                         "axes.labelcolor": "#344751", "xtick.color": "#344751", "ytick.color": "#344751"})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5), dpi=180, sharex=True, sharey=True)
    fig.subplots_adjust(left=.145, right=.966, top=.765, bottom=.215, wspace=.10)
    fig.text(.035, .935, "Focal-only gains across fresh five-view windows", fontsize=17, weight="bold")
    fig.text(.035, .875, "TCO40 with supplied focal lengths versus frozen VGGT with supplied cameras at 224 × 294",
             fontsize=10, color="#455762")
    for axis, (metric, title) in zip(axes, METRICS.items()):
        axis.set_title(title, loc="left", weight="bold", pad=10, fontsize=11)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E4EAED", linewidth=.8)
        axis.axvline(0, color="#4C5E68", linewidth=1.1, zorder=1)
        axis.axvline(mean(value[metric] for value in gains.values()), color="#6D6B83", linestyle="--",
                     linewidth=1, zorder=1)
        for y, room in enumerate(RECORDINGS):
            values = [gains[room, stride][metric] for stride in STRIDES]
            offsets = [y - .105, y + .105]
            axis.plot(values, offsets, color="#A8B5BD", linewidth=1.25, zorder=2)
            for value, position, (color, marker) in zip(values, offsets, STRIDES.values()):
                axis.scatter(value, position, color=color, marker=marker, s=40,
                             edgecolor="white", linewidth=.7, zorder=3)
        axis.set_yticks(range(len(RECORDINGS)))
        axis.set_yticklabels(list(RECORDINGS.values()))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x:+g}"))
        axis.tick_params(length=0, pad=5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_ylim(len(RECORDINGS) - .5, -.5)
    values = [value[key] for value in gains.values() for key in METRICS]
    low, high = min(0, *values), max(0, *values)
    margin = max(1.0, (high - low) * .08)
    axes[0].set_xlim(low - margin, high + margin)
    fig.text(.56, .135, "Relative error reduction (%)", ha="center", fontsize=10, color="#344751")
    legend = [Line2D([], [], color=color, marker=marker, linestyle="None", label=f"Stride {stride}")
              for stride, (color, marker) in STRIDES.items()]
    legend.append(Line2D([], [], color="#6D6B83", linestyle="--", label="Mean across 12 windows"))
    fig.legend(handles=legend, loc="lower right", bbox_to_anchor=(.975, .026), ncol=3,
               frameon=False, fontsize=9, handletextpad=.45)
    fig.text(.035, .05, "Positive values indicate lower error.", fontsize=9, color="#455762")
    fig.savefig(output, facecolor="white", metadata={"Source report SHA-256": report_hash})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=PUBLIC / "factorial_results.json")
    parser.add_argument("--output", type=Path, default=PUBLIC / "focal_only_gains.png")
    args = parser.parse_args()
    payload = args.report.read_bytes()
    plot(paired_gains(json.loads(payload)), args.output, hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
