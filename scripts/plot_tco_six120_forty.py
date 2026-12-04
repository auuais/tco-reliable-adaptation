"""Plot the sealed six120 forty-step paired comparison using Matplotlib."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import sleep

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/tco_six120_forty_v1"
DATASETS = {
    "kitti": "KITTI", "argoverse2": "Argoverse 2", "sun3d": "SUN3D",
    "arkitscenes": "ARKitScenes", "scenenn": "SceneNN", "tum_rgbd": "TUM RGB-D",
}
ENDPOINTS = {
    "supplied_accuracy_mm": "Supplied-camera\naccuracy error",
    "supplied_completeness_mm": "Supplied-camera\ncompleteness error",
    "scene_seconds": "Native-camera\nwarm time",
    "peak_allocated": "Native-camera\npeak allocated memory",
}
PRIMARY = "earliest_complete_same_pass"
STEM = "paired_quality_resources"


def load_checked(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"File differs from its completion seal: {path}")
    return json.loads(payload)


def select(primary, supplemental):
    primary_count = sum(primary["datasets"][key]["earliest_scored_pairs"] for key in DATASETS)
    use_primary = primary_count == 120
    if use_primary:
        estimates = [primary["datasets"][key]["effects"][PRIMARY] for key in DATASETS]
        equal = primary["equal_dataset"][PRIMARY]
        subtitle = "Registered primary comparison · earliest same-pass pair, through the symmetric retry"
    else:
        estimates = [supplemental["datasets"][key]["through_effects"] for key in DATASETS]
        equal = supplemental["through_equal_dataset"]
        subtitle = "Completion-only sensitivity · earliest same-pass pair, through the optional pass"
    points = {key: [equal[key], *(dataset[key] for dataset in estimates)] for key in ENDPOINTS}
    return points, subtitle


def extent(points, anchors):
    values = list(anchors)
    for point in points:
        if point is not None:
            values.append(point["paired_geometric_percent"])
            values.extend(point["ci95_percent"] or [])
    span = max(values) - min(values)
    margin = max(span * 0.11, 0.5)
    return min(values) - margin, max(values) + margin


def plot(points, subtitle, output):
    labels = ["Equal-dataset", *DATASETS.values()]
    y = [0, 1.35, 2.35, 3.35, 4.35, 5.35, 6.35]
    fig, axes = plt.subplots(1, 4, figsize=(13.9, 5.1), sharey=True)
    fig.subplots_adjust(left=0.134, right=0.953, top=0.72, bottom=0.24, wspace=0.44)
    fig.text(0.039, 0.933, "PackedStorage40 vs. native TCO40", fontsize=20, weight="bold", color="#182335")
    fig.text(0.039, 0.873, subtitle, fontsize=11.5, color="#3B4B60")
    comparison = "Paired change (%) relative to native TCO40. Negative values favor PackedStorage40."
    fig.text(0.039, 0.82, comparison, fontsize=10.5, color="#3B4B60")
    quality_limits = extent([point for key in tuple(ENDPOINTS)[:2] for point in points[key]], (-5, 0, 5))
    resource_limits = extent([point for key in tuple(ENDPOINTS)[2:] for point in points[key]], (-5, 0))
    for panel, (key, title) in enumerate(ENDPOINTS.items()):
        axis = axes[panel]
        axis.set_title(title, fontsize=11, weight="bold", loc="left", pad=12)
        axis.set_xlim(quality_limits if panel < 2 else resource_limits)
        axis.set_ylim(6.92, -0.64)
        axis.axhspan(-0.5, 0.54, color="#EDF4FB", zorder=0)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.grid(axis="x", color="#E5EAF0", linewidth=0.7)
        axis.axvline(0, color="#536177", linewidth=1.0, zorder=1)
        if panel < 2:
            axis.axvline(5, color="#AD4C00", linestyle=(0, (3, 2)), linewidth=1.35, zorder=1)
        for i, (height, point) in enumerate(zip(y, points[key])):
            count = "0" if point is None else str(point["pairs"])
            axis.text(1.13, height, count, transform=axis.get_yaxis_transform(), ha="right", va="center",
                      fontsize=9, weight="bold" if i == 0 else "normal", color="#31435B")
            if point is None:
                axis.text(0.04, height, "No estimate", transform=axis.get_yaxis_transform(), va="center",
                          fontsize=8.5, color="#58687B")
                continue
            center = point["paired_geometric_percent"]
            interval = point["ci95_percent"]
            if not math.isfinite(center) or interval and not all(math.isfinite(bound) for bound in interval):
                raise ValueError(f"Nonfinite {key} estimate")
            color = "#114676" if i == 0 else "#157778"
            if interval:
                axis.plot(interval, [height, height], color=color, linewidth=1.7, solid_capstyle="round", zorder=2)
            axis.plot(center, height, marker="D" if i == 0 else "o", markersize=6 if i == 0 else 5.5,
                      color=color, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        axis.text(1.13, 1.04, "n", transform=axis.transAxes, ha="right", va="bottom", color="#31435B", fontsize=9)
        axis.tick_params(axis="y", length=0, pad=10)
        axis.tick_params(axis="x", colors="#31435B", length=3, labelsize=9)
        for side in ("left", "top", "right"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#C2CDD7")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=10, color="#182335")
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    scored = sum(point["pairs"] for point in points["supplied_accuracy_mm"][1:] if point)
    completed = sum(point["pairs"] for point in points["scene_seconds"][1:] if point)
    fig.text(0.039, 0.121, f"Matched coverage   Quality {scored}/120 scored windows  ·  Resources {completed}/120 completed windows",
             fontsize=10.5, weight="bold", color="#182335")
    fig.text(0.039, 0.075, "n = matched windows. Lines show descriptive 95% site-bootstrap intervals where estimable.",
             fontsize=9.4, color="#3B4B60")
    fig.text(0.039, 0.039, "Dashed orange line marks the +5% quality limit. Estimates weight sites within each dataset and datasets equally.",
             fontsize=9.4, color="#3B4B60")
    fig.savefig(output / f"{STEM}.png", dpi=220, facecolor="white")
    fig.savefig(output / f"{STEM}.pdf", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Wait for the optional sensitivity completion seal")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    public = args.results / "public"
    supplemental = args.results / "completion_only/public"
    completion = supplemental / "complete.json"
    if args.wait:
        print("Waiting for the optional sensitivity completion seal.", flush=True)
        while not completion.is_file():
            sleep(30)
    supplement_seal = json.loads(completion.read_bytes())
    sensitivity = load_checked(supplemental / "summary.json", supplement_seal["summary.json"])
    primary_seal_path = public / "complete.json"
    primary_payload = primary_seal_path.read_bytes()
    if hashlib.sha256(primary_payload).hexdigest() != sensitivity["primary_public_complete_sha256"]:
        raise ValueError("The supplemental summary refers to a different primary completion seal")
    primary_seal = json.loads(primary_payload)
    primary = load_checked(public / "summary.json", primary_seal["outputs"]["summary.json"])
    points, subtitle = select(primary, sensitivity)
    plot(points, subtitle, public)
    print(f"Wrote {STEM}.png and {STEM}.pdf in {public}", flush=True)


if __name__ == "__main__":
    main()
