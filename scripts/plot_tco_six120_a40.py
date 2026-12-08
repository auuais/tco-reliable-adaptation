"""Plot the independently verified 120-window A40 benchmark."""
import json
from math import isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


PUBLIC = Path(__file__).resolve().parents[1] / "results/tco_six120_a40_v1"
CONFIGS = tuple((steps, rate) for steps in (10, 40) for rate in ("0.0003", "0.0010"))
ERRORS = (("accuracy_mm", "Accuracy", "#11678E", "o"),
          ("completeness_mm", "Completeness", "#A13955", "s"))
RESOURCES = (("scene_seconds", "Warm time", "#15755D", "o"),
             ("peak_allocated", "Peak allocated VRAM", "#66499C", "s"))


def full_results(report):
    primary = ["FrozenVGGT", *(f"{arm}{steps}@{rate}" for steps, rate in CONFIGS
                               for arm in ("TCO", "PackedStorage"))]
    audit = report["independent_geometry_audit"]["primary"]
    if (report["scope"] != "full registered roster" or report["primary_excluded_execution_mismatch"]
            or any(report["coverage"][f"{arm} primary"]["scored_through_retry"] != 120 for arm in primary)
            or audit["geometry_verified"] != 1080 or audit["audit_errors"] or audit["geometry_mismatches"]):
        raise ValueError("Figure requires all 1,080 primary scores and independent geometry checks")

    comparisons = report["through_retry"]
    gains = [comparisons[f"TCO{steps}@{rate} vs frozen direct"] for steps, rate in CONFIGS]
    packing = [comparisons[f"PackedStorage{steps}@{rate} vs TCO{steps}@{rate}"] for steps, rate in CONFIGS]
    for rows, mode, metrics in ((gains, "gain", ERRORS), (packing, "degradation", ERRORS + RESOURCES)):
        for row in rows:
            if row["n_eligible"] != 120 or row["mode"] != mode:
                raise ValueError(f"Unexpected comparison scope for {row['label']}")
            for key, *_ in metrics:
                result = row["equal_dataset"][key]
                low, high = result["ci95_percent"]
                values = (result["effect_percent"], low, high, result["one_sided_95_upper_percent"])
                if result["matched_windows"] != 120 or not all(map(isfinite, values)) or low > high:
                    raise ValueError(f"Incomplete or invalid estimate for {row['label']}: {key}")
    return gains, packing


def panel(axis, rows, metrics, title, label, tolerance=False):
    ink, grid = "#202D38", "#DDE5EA"
    axis.set_title(title, loc="left", pad=31, color=ink, fontweight="bold", fontsize=11.5)
    axis.set_xlabel(label, labelpad=9, color=ink, fontsize=9)
    axis.set_axisbelow(True)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.grid(axis="x", color=grid, linewidth=.7)
    axis.axvline(0, color="#77838B", linewidth=1)
    axis.axhline(1.5, color=grid, linewidth=.85)
    if tolerance:
        axis.axvline(5, color="#945C19", linewidth=1.2, linestyle=(0, (3, 2)))

    handles = []
    for offset, (key, name, color, marker) in zip((-.12, .12), metrics):
        handles.append(Line2D([], [], color=color, marker=marker, linestyle="none", markersize=5, label=name))
        for index, row in enumerate(rows):
            result = row["equal_dataset"][key]
            low, high = result["ci95_percent"]
            y = index + offset
            axis.hlines(y, low, high, color=color, linewidth=1.35)
            axis.vlines([low, high], y - .04, y + .04, color=color, linewidth=1)
            if tolerance:
                axis.plot(result["one_sided_95_upper_percent"], y, marker="|", color=color,
                          linestyle="none", markersize=6, markeredgewidth=1.2)
            axis.plot(result["effect_percent"], y, marker=marker, color=color, linestyle="none",
                      markersize=6, markeredgecolor="white", markeredgewidth=.65)
    axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2,
                borderaxespad=0, frameon=False, fontsize=8, handlelength=1, handletextpad=.45,
                columnspacing=1.1, labelcolor=ink)
    axis.tick_params(axis="x", color="#77838B", labelcolor=ink, labelsize=9, length=3)
    axis.tick_params(axis="y", length=0, labelcolor=ink, labelsize=9)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#A3AEB6")
    axis.margins(x=.1)


def plot(gains, packing, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.35), sharey=True)
    panel(axes[0], gains, ERRORS, "A  TCO vs direct VGGT", "Error reduction (%) · higher is better")
    panel(axes[1], packing, ERRORS, "B  PackedStorage vs TCO", "Error change (%) · lower is better", tolerance=True)
    panel(axes[2], packing, RESOURCES, "C  PackedStorage vs TCO", "Resource savings (%) · higher is better")
    axes[0].set_yticks(range(len(CONFIGS)))
    axes[0].set_yticklabels([f"{steps} updates\nLR {rate.rstrip('0')}" for steps, rate in CONFIGS])
    axes[0].set_ylim(len(CONFIGS) - .48, -.52)
    fig.subplots_adjust(left=.128, right=.975, bottom=.255, top=.70, wspace=.23)
    fig.text(.03, .934, "Geometry and GPU resource use across 120 five-view windows", fontsize=17,
             fontweight="bold", color="#202D38")
    fig.text(.03, .881, "NVIDIA A40 · equal weight across six datasets · 120 matched windows per comparison",
             fontsize=10, color="#475563")
    fig.text(.03, .107, "Whiskers give paired site-bootstrap 95% intervals. In panel B, ticks mark one-sided 95% "
             "upper bounds and the dashed line marks the +5% tolerance.", fontsize=8, color="#475563")
    fig.text(.03, .06, "Warm time includes model placement, adaptation and geometry export. "
             "Driving results apply at measured LiDAR support.", fontsize=8, color="#475563")
    partial = output.with_suffix(".png.part")
    fig.savefig(partial, format="png", dpi=180, facecolor="white")
    partial.replace(output)
    plt.close(fig)


def main():
    with (PUBLIC / "scoring_report.json").open(encoding="utf-8") as source:
        report = json.load(source)
    gains, packing = full_results(report)
    plot(gains, packing, PUBLIC / "benchmark.png")


if __name__ == "__main__":
    main()
