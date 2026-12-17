"""Plot sealed Faro site-paired diagnostics from the published analysis tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


DIRECTORY = Path(__file__).resolve().parents[1] / "results" / "tco_precision_site_diagnostics_v1"
INK = "#172638"
MUTED = "#485b70"
BLUE = "#185c91"
ORANGE = "#ab520c"


def load(directory):
    with (directory / "gate_sites.csv").open(newline="", encoding="utf-8") as stream:
        endpoints = {row["site"]: row for row in csv.DictReader(stream) if row["cohort"] == "assessment"}
    with (directory / "mechanism_sites.csv").open(newline="", encoding="utf-8") as stream:
        axial = {row["site"]: row for row in csv.DictReader(stream)}
    if len(endpoints) != 12 or endpoints.keys() != axial.keys():
        raise ValueError("Expected matching endpoint and mechanism rows for 12 Faro sites")
    points = []
    for site, endpoint in endpoints.items():
        accuracy = float(endpoint["accuracy_change_pct"])
        if abs(accuracy - float(axial[site]["accuracy_change_pct"])) > 1e-7:
            raise ValueError(f"Accuracy change differs between inputs for {site}")
        points.append((site.split("__")[1], accuracy, float(endpoint["completeness_change_pct"]),
                       float(axial[site]["local_log_error_change_pp"])))
    return sorted(points, key=lambda point: point[1])


def plot(points, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    figure, (paired, scatter) = plt.subplots(1, 2, figsize=(12.2, 6.5), gridspec_kw={"width_ratios": [1.16, 1]})
    figure.subplots_adjust(left=.09, right=.97, bottom=.18, top=.79, wspace=.35)
    figure.text(.09, .95, "How the precision fix changed reconstruction error", fontsize=22,
                weight="bold", color=INK)
    figure.text(.09, .903, "Precision fix versus stock · 12 Faro sites, three matched seeds each · Negative changes indicate improvement",
                fontsize=11, color=MUTED)

    sites, accuracy, completeness, axial = zip(*points)
    rows = list(range(len(sites)))
    paired.axvline(0, color=MUTED, linewidth=1.1)
    paired.axvline(5, color=ORANGE, linewidth=1.05, linestyle="--")
    accuracy_rows = [row - .14 for row in rows]
    completeness_rows = [row + .14 for row in rows]
    for a, c, ya, yc in zip(accuracy, completeness, accuracy_rows, completeness_rows):
        paired.plot([a, c], [ya, yc], color="#a7b6c5", linewidth=1.4)
    paired.scatter(accuracy, accuracy_rows, color=BLUE, s=41, edgecolor="white", linewidth=.55, zorder=3)
    paired.scatter(completeness, completeness_rows, color=ORANGE, s=42, marker="D",
                   edgecolor="white", linewidth=.55, zorder=3)
    paired.set_yticks(rows, sites)
    paired.set_ylim(len(sites) - .35, -.65)
    paired.set_title("Aligned surface errors by site", loc="left", color=INK, weight="bold", pad=13)
    paired.set_xlabel("Error change (%)")
    paired.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    paired.legend(handles=[
        Line2D([], [], color=BLUE, marker="o", linestyle="none", label="Accuracy"),
        Line2D([], [], color=ORANGE, marker="D", linestyle="none", label="Completeness"),
        Line2D([], [], color=ORANGE, linestyle="--", label="+5% completeness limit"),
    ], loc="upper left", bbox_to_anchor=(-.01, -.165), frameon=False, ncols=3, fontsize=9,
        handletextpad=.35, columnspacing=1.12, borderaxespad=0)
    paired.grid(axis="x", color="#e5ebf0", linewidth=.8)

    scatter.axvline(0, color=MUTED, linewidth=1.1)
    scatter.axhline(0, color=MUTED, linewidth=1.1)
    scatter.scatter(axial, accuracy, s=53, color=BLUE, edgecolor="white", linewidth=.7, zorder=3)
    offsets = {"467306": (7, 5), "466849": (-9, -12), "470811": (7, 5)}
    for site, y, x in zip(sites, accuracy, axial):
        if site in offsets:
            dx, dy = offsets[site]
            scatter.annotate(site, (x, y), (dx, dy), textcoords="offset points", color=INK,
                             fontsize=10, ha="left" if dx > 0 else "right")
    scatter.margins(x=.14, y=.14)
    scatter.set_title("Axial depth and aligned accuracy", loc="left", color=INK, weight="bold", pad=13)
    scatter.set_xlabel("Centered absolute log depth error change\n(percentage points)")
    scatter.set_ylabel("Aligned accuracy error change (%)")
    scatter.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    scatter.grid(color="#e5ebf0", linewidth=.8)

    for axis in (paired, scatter):
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            axis.spines[spine].set_color("#a7b6c5")
        axis.tick_params(length=0, pad=6)
    figure.savefig(output, dpi=200, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    plot(load(args.directory), args.directory / "site_diagnostics.png")
