"""Plot the preregistered paired native geometry results from the public summary."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/tco_coordinate_invariance_v1"
LABELS = {
    "hypersim__ai_024_002__cam_00": "Hypersim ai_024",
    "hypersim__ai_044_004__cam_00": "Hypersim ai_044",
    "arkit__434650__42898811": "ARKitScenes 434650",
    "arkit__434659__42898849": "ARKitScenes 434659",
}
SEEDS = {7: ("#107369", "o", -0.15), 17: ("#3b66a3", "s", 0.0), 42: ("#af6222", "^", 0.15)}


def main():
    report = json.loads((RESULTS / "geometry_summary.json").read_bytes())
    result = report["results"]["native"]["stable_vs_stock_original"]
    positions = {site: i for i, site in enumerate(LABELS)}
    if result["matched"] != 12 or set(result["site_geomean_pct"]) != set(positions):
        raise ValueError("The registered nominal contrast requires four sites and three paired seeds")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.65), sharey=True)
    for index, (ax, label, target) in enumerate(zip(axes, ("Accuracy error", "Completeness error"), (-5, 5))):
        for seed, (color, marker, offset) in SEEDS.items():
            rows = [r for r in result["by_case"] if r["seed"] == seed]
            ax.scatter([r["pct"][index] for r in rows], [positions[r["site"]] + offset for r in rows],
                       color=color, marker=marker, s=34, label=f"Seed {seed}", zorder=3)
        pooled_row = len(positions)
        means = [result["site_geomean_pct"][s][index] for s in positions] + [result["equal_site_geomean_pct"][index]]
        ax.scatter(means, list(positions.values()) + [pooled_row], color="#151b26", s=48, marker="D",
                   label="Geometric mean", zorder=4)
        ax.axhline(pooled_row - 0.50, color="#929aa2", lw=0.7)
        ax.axvline(0, color="#515761", lw=1.05)
        ax.axvline(target, color="#796985", lw=1.0, linestyle="--")
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Change relative to stock TCO10")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
        ax.grid(axis="x", color="#e2e5e7", lw=0.6)
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(positions) + 1))
    axes[0].set_yticklabels([*LABELS.values(), "Four-site mean"])
    axes[0].set_ylim(len(positions) + 0.50, -0.55)
    fig.suptitle("Effect of camera precision at the original world origin", x=0.04, y=0.98,
                 ha="left", fontweight="bold", fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.03, 0.065),
               ncol=4, frameon=False)
    fig.text(0.04, 0.036, "Lower errors are better. Dashed lines mark the registered targets of −5% accuracy and +5% completeness.")
    fig.subplots_adjust(left=0.19, right=0.975, top=0.81, bottom=0.27, wspace=0.15)
    fig.savefig(RESULTS / "native_geometry.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
