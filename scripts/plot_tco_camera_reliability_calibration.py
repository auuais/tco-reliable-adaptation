"""Plot cached focal interventions on the 12 matched low-raster windows."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


OUTPUT = Path(__file__).resolve().parents[1] / "results/tco_camera_reliability_v1/calibration"
ARMS = {
    "native": "Adapted native",
    "525_fx": "525 px · horizontal",
    "525_fy": "525 px · vertical",
    "525_both": "525 px · both axes",
    "554_fx": "554.256 px · horizontal",
    "554_fy": "554.256 px · vertical",
    "554_both": "554.256 px · both axes",
    "vertical_aspect": "Vertical + resize aspect",
    "high_frozen": "Frozen focal from 392 × 518",
}
METRICS = {"accuracy_mm": "Accuracy", "completeness_mm": "Completeness"}
ROW_POSITIONS = (0, 1.3, 2.3, 3.3, 4.6, 5.6, 6.6, 7.9, 8.9)
STRIDES = {20: ("#18688D", "o", -.14), 80: ("#A55429", "s", .14)}


def read_gains(data):
    rows = data["rows"]
    if (len(rows) != 12 or len({row["window"]["id"] for row in rows}) != 12
            or any(row["window"]["raster"] != [224, 294] for row in rows)):
        raise ValueError("Expected exactly 12 matched 224 × 294 window scores")
    gains = {}
    for metric in METRICS:
        gains[metric] = {}
        for arm in ARMS:
            gains[metric][arm] = [
                (row["window"]["stride_frames"],
                 100 * (1 - row["scores"][arm][metric] / row["scores"]["same_supplied_frozen"][metric]))
                for row in rows]
    return gains


def make_plot(gains, output, source_hash):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": "#1D2933", "axes.labelcolor": "#45525C",
                         "xtick.color": "#45525C", "ytick.color": "#2A3842"})
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 6.1), dpi=185, sharex=True, sharey=True)
    fig.subplots_adjust(left=.259, right=.971, top=.786, bottom=.206, wspace=.095)
    fig.text(.035, .946, "Horizontal focal drives the low-raster gains", fontsize=20, weight="bold")
    fig.text(.035, .893, "12 matched 7-Scenes windows at 224 × 294 · TCO40 readouts vs frozen VGGT with supplied cameras",
             fontsize=10, color="#45525C")
    for axis, (metric, title) in zip(axes, METRICS.items()):
        axis.set_title(title, loc="left", weight="bold", fontsize=12, pad=9)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#DCE4E9", linewidth=.8)
        axis.axvline(0, color="#475B69", linewidth=1, zorder=1)
        for lower, upper in ((.8, 3.8), (7.4, 9.4)):
            axis.axhspan(lower, upper, color="#F1F5F7", zorder=0)
        for method, y in zip(ARMS, ROW_POSITIONS):
            values = gains[metric][method]
            for stride, (color, marker, offset) in STRIDES.items():
                selected = [gain for s, gain in values if s == stride]
                axis.scatter(selected, [y + offset] * len(selected), c=color, marker=marker,
                             alpha=.72, s=22, lw=.45, edgecolor="white", zorder=2)
            average = mean(gain for _, gain in values)
            axis.scatter(average, y, c="#1D2933", marker="D", s=37, lw=.75, edgecolor="white", zorder=3)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.tick_params(length=0, pad=6)
    axes[0].set_yticks(ROW_POSITIONS)
    axes[0].set_yticklabels(ARMS.values())
    axes[0].set_ylim(9.5, -.6)
    values = [v for panel in gains.values() for points in panel.values() for _, v in points]
    margin = (max(values) - min(values)) * .055
    axes[0].set_xlim(min(values) - margin, max(values) + margin)
    fig.text(.61, .143, "Paired relative error reduction (%) · positive is better", ha="center", fontsize=10)
    legend = [Line2D([], [], color=color, marker=marker, linestyle="None", label=f"Stride {stride}")
              for stride, (color, marker, _) in STRIDES.items()]
    legend.append(Line2D([], [], color="#1D2933", marker="D", linestyle="None", label="Mean of 12 windows"))
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.61, .087), ncol=3, frameon=False, fontsize=9)
    fig.text(.035, .029, "The 392 × 518 pass supplies focal lengths only. Every plotted error uses 224 × 294 depth and support.",
             fontsize=9, color="#45525C")
    fig.savefig(output, facecolor="white", metadata={"Source report SHA-256": source_hash})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=OUTPUT / "readouts.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "focal_axis_gains.png")
    args = parser.parse_args()
    payload = args.report.read_bytes()
    make_plot(read_gains(json.loads(payload)), args.output, hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
