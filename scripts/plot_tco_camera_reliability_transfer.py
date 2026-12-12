"""Plot the completed raster sweep and the incremental effect of the aspect readout."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


RESULTS = Path(__file__).resolve().parents[1] / "results" / "tco_camera_reliability_v1"
BLUE, ORANGE = "#195788", "#ae4a16"


def main():
    sweep = json.loads((RESULTS / "resolution/results.json").read_bytes())
    aspect = json.loads((RESULTS / "aspect_transfer/results.json").read_bytes())
    calib = json.loads((RESULTS / "calibration/readouts.json").read_bytes())
    curves = sorted((row for row in sweep["summary"] if row["source"] == "resolution"),
                    key=lambda row: int(row["raster"].split("x")[1]))
    panels = ("earlier_low", "fresh_standard", "heldout")
    if len(curves) != 5 or any(row["scored"] != 12 for row in curves):
        raise ValueError("The figure requires all 60 frozen camera predictions.")
    if any(aspect["coverage"][key]["paired"] != aspect["coverage"][key]["registered"] for key in panels):
        raise ValueError("The figure requires every transfer window.")
    development = next(c["mean_paired_improvement_percent"] for c in calib["contrasts"]
                       if c["method"] == "vertical_aspect" and c["base"] == "native")
    gains = [development] + [aspect["panels"][k]["comparisons"]["native"]["gain_percent"] for k in panels]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    for ax in axes:
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.23)
    lens = [r["measurements"]["median_predicted_over_supplied_focal_xy"] for r in curves]
    widths = [int(r["raster"].split("x")[1]) for r in curves]
    ax = axes[0]
    ax.axhline(1, color="#555555", lw=1, ls="--")
    for series, color, label, marker in zip(zip(*lens), [BLUE, ORANGE], ["Horizontal", "Vertical"], ["o", "s"]):
        ax.plot(widths, series, color=color, label=label, marker=marker, lw=2)
    ax.set_xticks(widths)
    ax.set_xlabel("Input width (pixels)")
    ax.set_ylabel("Median predicted / supplied focal length")
    ax.set_title("Frozen VGGT camera estimates", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax = axes[1]
    names = ["7-Scenes\ndevelopment\n294 px", "7-Scenes\nearlier\n294 px",
             "7-Scenes\nsame frames\n518 px", "Six new\nsites\n518 px"]
    for offset, series, label, color in zip([-.19, .19], zip(*gains), ["Accuracy", "Completeness"], [BLUE, ORANGE]):
        ax.bar([x + offset for x in range(len(gains))], series, width=.36, color=color, label=label)
        for index, value in enumerate(series):
            if abs(value) < 1:
                ax.text(index + offset, 3.2 if offset < 0 else 1.0, f"{value:+.2f}%",
                        ha="center", color=color, fontsize=8)
    ax.axhline(0, color="#555555", lw=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Mean paired error reduction vs native TCO40")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}%"))
    ax.set_title("Effect of changing horizontal focal alone", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.savefig(RESULTS / "focal_transfer.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
