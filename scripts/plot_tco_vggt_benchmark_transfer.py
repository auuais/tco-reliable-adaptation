"""Plot dataset-level TCO reductions in mean error relative to image-only VGGT."""

import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results/tco_vggt_benchmark_transfer_v1"
EXTENDED = REPORT / "extended_direct.json"
DATASET_NAMES = {
    "argoverse2": "Argoverse 2", "arkitscenes": "ARKitScenes", "kitti": "KITTI",
    "scenenn": "SceneNN", "sun3d": "SUN3D", "tum_rgbd": "TUM RGB-D",
}
METRICS = ("accuracy", "completeness")


def main():
    published = json.loads((REPORT / "published.json").read_text(encoding="utf-8"))
    study = json.loads(EXTENDED.read_text(encoding="utf-8"))
    extended = study["comparisons"]["tco40_common99"]["endpoints"]
    paper_points = [(row["dataset"], *[100 * (1 - row["tco_" + metric] / row["vggt_" + metric])
                                       for metric in METRICS]) for row in published["datasets"]]
    paper_points.append(("Paper average", *[mean(row[i] for row in paper_points) for i in (1, 2)]))
    extended_points = []
    for slug, name in DATASET_NAMES.items():
        rows = [extended[metric + "_mm"]["datasets"][slug] for metric in METRICS]
        extended_points.append((f"{name}  ({rows[0]['pairs']}/20)", *[
            row["mean_dataset_reduction_percent"] for row in rows]))
    extended_points.append(("Extension average", *[extended[metric + "_mm"]["equal_dataset"]
                            ["mean_dataset_reduction_percent"] for metric in METRICS]))

    fig, axes = plt.subplots(2, 1, figsize=(9.3, 7.3), sharex=True,
                             gridspec_kw={"height_ratios": (5, 7)})
    groups = [(paper_points, "Published benchmarks"), (extended_points, "Extended benchmarks")]
    colors = ["#126095", "#B85015"]
    for axis, (rows, title) in zip(axes, groups):
        axis.set_title(title, loc="left", fontsize=12, fontweight="bold")
        axis.axvline(0, color="#53606B", linewidth=0.9)
        axis.grid(axis="x", color="#DEE3E8", linewidth=0.65)
        axis.set_axisbelow(True)
        axis.set_yticks(range(len(rows)))
        axis.set_yticklabels([r[0] for r in rows])
        axis.set_ylim(len(rows) - 0.5, -0.5)
        axis.get_yticklabels()[-1].set_fontweight("bold")
        for i, (_, accuracy, completeness) in enumerate(rows):
            axis.plot([accuracy, completeness], [i, i], color="#9AA7AF", linewidth=1.6)
        for i, (label, color, marker) in enumerate(zip(["Accuracy", "Completeness"], colors, ["o", "D"])):
            axis.scatter([r[i + 1] for r in rows], range(len(rows)), label=label, color=color,
                         marker=marker, s=46, edgecolors="white", linewidths=0.6, zorder=3)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.tick_params(axis="y", length=0)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, frameon=False, fontsize=9)
    axes[-1].set_xlabel("Reduction in mean error versus frozen VGGT (%)   ·   higher is better")
    fig.suptitle("How much does TCO improve on frozen VGGT?", x=0.05, ha="left",
                 fontsize=19, fontweight="bold")
    fig.subplots_adjust(left=0.24, right=0.96, top=0.87, bottom=0.13, hspace=0.43)
    fig.text(0.05, 0.023, "Paper values use Tables 1–4. Extended values use TCO40 on 99 matched windows "
             "and VGGT’s direct point head.\nEach dataset receives equal weight in its group average.",
             ha="left", fontsize=9, color="#404B54")
    fig.savefig(REPORT / "transfer.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
