"""Plot paired frozen camera statistics at the five registered rasters."""

import argparse
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from score_tco_camera_reliability_raster import camera_summary
from tco_final_ln_protocol import read


def plot(results, output):
    cases = {row["job"]["slug"] for row in results["rows"] if row["source"] == "resolution"}
    rasters = sorted({tuple(row["job"]["raster"]) for row in results["rows"] if row["source"] == "resolution"})
    lookup = {(row["source"], tuple(row["job"]["raster"]), row["job"]["slug"]): camera_summary(row)
              for row in results["rows"] if "diagnostics" in row}
    paired = sorted(slug for slug in cases if all(("resolution", raster, slug) in lookup for raster in rasters))
    if not paired:
        raise ValueError("Paired graphics require at least one fully scored window")
    width = [raster[1] for raster in rasters]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.1), sharex=True)
    curve_color = "#145E63"
    ref_color = "#A53E20"
    axis_labels = (
        ("median_focal_ratio_x", "Predicted / supplied horizontal focal", 1.0),
        ("median_focal_ratio_y", "Predicted / supplied vertical focal", 1.0),
        ("median_relative_rotation_deg", "Relative rotation error (degrees)", None),
    )
    for ax, (metric, label, reference) in zip(axes, axis_labels):
        for slug in paired:
            values = [lookup["resolution", raster, slug][metric] for raster in rasters]
            ax.plot(width, values, color=curve_color, alpha=0.24, linewidth=1, marker="o", markersize=2.5)
        medians = [median(lookup["resolution", raster, slug][metric] for slug in paired) for raster in rasters]
        ax.plot(width, medians, color=curve_color, linewidth=2.4, marker="o", markersize=5)
        for raster in (rasters[0], rasters[-1]):
            control = [lookup["lanczos_control", raster, slug][metric] for slug in paired
                       if ("lanczos_control", raster, slug) in lookup]
            if control:
                ax.scatter(raster[1], median(control), marker="D", s=32, facecolors="white",
                           edgecolors=ref_color, linewidths=1.6, zorder=5)
        if reference is not None:
            ax.axhline(reference, color="#60666B", linewidth=0.9, linestyle="--", zorder=0)
        ax.set_ylabel(label)
        ax.set_xticks(width, labels=[f"{height}×{size}" for height, size in rasters], rotation=30, ha="right")
        ax.tick_params(axis="both", labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E5E9EB", linewidth=0.6)
    fig.legend(
        handles=[
            Line2D([0], [0], color=curve_color, linewidth=1, alpha=0.35, label="Individual bicubic window"),
            Line2D([0], [0], color=curve_color, linewidth=2.4, marker="o", label="Bicubic window median"),
            Line2D([0], [0], color=ref_color, linestyle="None", marker="D", markerfacecolor="white",
                   label="Lanczos endpoint median"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, frameon=False, fontsize=9,
    )
    fig.suptitle(f"Frozen VGGT camera predictions across rasters ({len(paired)} paired windows)", fontsize=13)
    fig.supxlabel("Input raster (height × width)", y=0.015, fontsize=10)
    fig.tight_layout(rect=(0, 0.035, 1, 0.83), w_pad=2.0)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(read(args.results), args.output)


if __name__ == "__main__":
    main()
