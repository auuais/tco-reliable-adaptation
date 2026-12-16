"""Plot released native and common-rig geometry contrasts, with site-level intervals."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


PUBLIC = Path(__file__).resolve().parents[1] / "results/tco_precision_fresh_sites_v1"
READOUTS = (
    ("native", "Native reconstruction · primary"),
    ("full_supplied_normalized", "Fixed supplied cameras and normalized depth · secondary"),
)
DOMAIN_LABELS = {"hypersim": "Hypersim", "arkitscenes": "ARKitScenes"}
SEEDS = {7: ("#16766d", "o", -0.16), 17: ("#3866a5", "s", 0), 42: ("#aa5a20", "^", 0.16)}
INK = "#19262f"


def site_label(site, domain):
    parts = site.split("__")
    return f"{DOMAIN_LABELS[domain]} {parts[1]}" if len(parts) > 1 else site


def plot(summary, output):
    primary = next(name for name, row in summary["readouts"].items() if "decision" in row)
    sites = summary["readouts"][primary]["by_site"]
    separate_domains = len({row["domain"] for row in sites.values()}) > 1
    positions = {site: index + (0.6 if separate_domains and row["domain"] == "arkitscenes" else 0)
                 for index, (site, row) in enumerate(sites.items())}
    readouts = READOUTS if primary == "native" else (
        ("full_supplied_normalized", "Supplied cameras and normalized depth · primary"),
        ("native", "Native reconstruction · secondary"))
    pooled = max(positions.values()) + 1.1
    repeat = pooled + 0.85
    fig, axes = plt.subplots(2, 2, figsize=(13.1, 12.4), sharex="col", sharey=True, facecolor="white")
    for row_id, (readout, title) in enumerate(readouts):
        panel = summary["readouts"][readout]
        for metric_id, (metric, label) in enumerate(zip(summary["metric_order"], ("Accuracy error", "Completeness error"))):
            ax = axes[row_id, metric_id]
            for seed, (color, marker, offset) in SEEDS.items():
                rows = [row for row in panel["by_pair"] if row["seed"] == seed]
                ax.scatter([row["change_pct"][metric_id] for row in rows],
                           [positions[row["site"]] + offset for row in rows],
                           s=23, marker=marker, color=color, alpha=0.72, linewidths=0, zorder=3)
            for site, row in panel["by_site"].items():
                if row["change_pct"] is not None:
                    ax.scatter(row["change_pct"][metric_id], positions[site], s=29, marker="D",
                               color=INK, edgecolor="white", linewidth=0.55, zorder=4)
            center = panel["equal_domain_change_pct"]
            if center is not None:
                ax.scatter(center[metric_id], pooled, color=INK, marker="D", s=47, zorder=5)
                if panel["confidence"] is not None:
                    lo, hi = panel["confidence"][metric]["two_sided_95_pct"]
                    ax.hlines(pooled, lo, hi, color=INK, lw=1.8, zorder=4)
                    ax.vlines((lo, hi), pooled - 0.13, pooled + 0.13, color=INK, lw=1.3, zorder=4)
            bounds = panel["repeat_sensitivity"]["bounds"]
            if bounds is not None:
                endpoint = bounds["endpoints"][metric]
                lo, hi = (endpoint[key]["change_pct"] for key in ("min", "max"))
                ax.hlines(repeat, lo, hi, color="#72568a", lw=1.8, zorder=4)
                ax.vlines((lo, hi), repeat - 0.13, repeat + 0.13, color="#72568a", lw=1.3, zorder=4)
            ax.axvline(0, color="#697881", lw=0.9)
            if readout == primary:
                ax.axvline(summary["threshold_pct"][metric_id], color="#8c8791", lw=1, ls="--")
            ax.axhline(pooled - 0.56, color="#bdc5cb", lw=0.65)
            for left, right in zip(sites, list(sites)[1:]):
                if sites[left]["domain"] != sites[right]["domain"]:
                    ax.axhline((positions[left] + positions[right]) / 2, color="#d4dbe0", lw=0.7)
            ax.grid(axis="x", color="#dee4e8", lw=0.7)
            ax.set_axisbelow(True)
            for side in ("left", "right", "top"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#bdc5cb")
            ax.tick_params(axis="y", length=0, labelsize=8.5)
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=None if separate_domains else 0))
            ax.tick_params(axis="x", labelsize=9, labelbottom=not separate_domains or row_id == len(readouts) - 1)
            if row_id == 0:
                ax.set_title(label, color=INK, fontsize=12, loc="left", fontweight="bold", pad=8)
            if row_id == len(readouts) - 1:
                ax.set_xlabel("Change relative to stock TCO10", color=INK, fontsize=9.5)
        fig.text(0.20, 0.900 if row_id == 0 else 0.490, title, color=INK, fontsize=12.5, weight="bold")
    axes[0, 0].set_yticks([*positions.values(), pooled, repeat])
    axes[0, 0].set_yticklabels([*(site_label(site, row["domain"]) for site, row in sites.items()),
                               "Equal-domain mean" if separate_domains else "Twelve-site mean",
                               "Seed-7 execution range" if separate_domains else "Pooled range across repeats"])
    axes[0, 0].set_ylim(repeat + 0.55, -0.55)
    handles = [Line2D([0], [0], color=color, marker=marker, lw=0, markersize=5, label=f"Seed {seed}")
               for seed, (color, marker, _) in SEEDS.items()]
    handles += [
        Line2D([0], [0], color=INK, marker="D", lw=0, markersize=5, label="Site or pooled mean"),
        Line2D([0], [0], color=INK, lw=1.6, label="95% site-level interval"),
        Line2D([0], [0], color="#72568a", lw=1.6, label="Observed repeat substitutions"),
    ]
    headline = "Camera precision on 12 fresh sites" if separate_domains else "TCO10 precision on 12 independently scanned sites"
    fig.text(0.05, 0.971, headline, fontsize=20, weight="bold", color=INK)
    fig.text(0.05, 0.947, "Paired error changes at the original camera origin · Lower errors are better",
             fontsize=10.5, color="#44545f")
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.043, 0.043), ncol=6, frameon=False, fontsize=8.5)
    fig.text(0.05, 0.032, "Dashed lines mark the primary targets. The secondary interval is descriptive.",
             fontsize=9, color="#44545f")
    fig.subplots_adjust(left=0.20, right=0.97, top=0.867, bottom=0.109, wspace=0.14, hspace=0.24)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=PUBLIC / "geometry_summary.json")
    parser.add_argument("--output", type=Path, default=PUBLIC / "paired_geometry.png")
    args = parser.parse_args()
    plot(json.loads(args.summary.read_bytes()), args.output)


if __name__ == "__main__":
    main()
