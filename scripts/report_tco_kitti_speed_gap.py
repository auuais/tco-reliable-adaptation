"""Compare historical matched 10-update resource receipts by dataset."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean, median


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results" / "tco_six120_v1"
OUTPUT = ROOT / "results" / "tco_kitti_update_profile_v1" / "DATASET_SPEED_GAP.md"
ARMS = ("Full10", "PackedStorage10")
LABELS = {
    "argoverse2": "Argoverse 2", "arkitscenes": "ARKitScenes", "kitti": "KITTI",
    "scenenn": "SceneNN", "sun3d": "SUN3D", "tum_rgbd": "TUM RGB-D",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(study):
    public = study / "public"
    sensitivity = read(study / "independent_completion_sensitivity.json")
    selection = sensitivity["datasets"]
    completion = read(public / "completion.json")["outcomes"]
    selected, initial = {}, {}
    for dataset, details in selection.items():
        first = read(public / f"{dataset}.json")["rows"]
        passes = {"first": first}
        if "supplemental_recovery" in details["chosen_complete_triplet_pass"].values():
            passes["supplemental_recovery"] = read(public / "recovery" / f"{dataset}.json")["rows"]
        if dataset in completion:
            passes["completion_only"] = completion[dataset]["rows"]
        lookup = {(phase, r["slug"], r["deployment"]): r for phase, rows in passes.items() for r in rows}
        selected[dataset] = []
        for slug, phase in details["chosen_complete_triplet_pass"].items():
            full, packed = (lookup[phase, slug, arm] for arm in ARMS)
            if (any(r["status"] != "completed" or r["score_status"] != "scored"
                    or r["completed_adam_updates"] != 10 for r in (full, packed))
                    or any(full[k] != packed[k] for k in ("input_sha256", "input_file_sha256", "raster", "seed"))):
                raise ValueError(f"Unmatched selected case {slug}")
            selected[dataset].append((full, packed))
        initial[dataset] = first
    if set(selected) != set(LABELS) or any(len(pairs) != 20 for pairs in selected.values()):
        raise ValueError("Expected 20 matched pairs per dataset")
    official = {dataset: registered_savings(details["same_attempt_comparisons"], 20)
                for dataset, details in selection.items()}
    return selected, initial, official, registered_savings(sensitivity["equal_dataset_effects"], 120)


def registered_savings(comparison, expected_pairs):
    metric = comparison["PackedStorage10 vs Full10"]["pairwise"]["resource_geometric_replayed"]["scene_seconds"]
    if metric["pairs"] != expected_pairs:
        raise ValueError("Unexpected registered warm-time denominator")
    return 100 * (1 - metric["ratio"])


def arm_values(pairs, index, field):
    return [pair[index][field] for pair in pairs]


def warm_ratios(pairs):
    return [packed["scene_seconds"] / full["scene_seconds"] for full, packed in pairs]


def median_warm(pairs):
    return " / ".join(f"{median(arm_values(pairs, arm, 'scene_seconds')):.2f}" for arm in range(2))


def median_seconds_saved(pairs):
    return median(full["scene_seconds"] - packed["scene_seconds"] for full, packed in pairs)


def peak(pairs, field):
    cells = []
    for arm in range(2):
        gib = [x / 2**30 for x in arm_values(pairs, arm, field)]
        lo, hi = min(gib), max(gib)
        cells.append(f"{lo:.3f}" if f"{lo:.3f}" == f"{hi:.3f}" else f"{lo:.3f}–{hi:.3f}")
    return " / ".join(cells)


def retry_cell(pairs):
    counts = []
    for arm in range(2):
        retries = arm_values(pairs, arm, "allocation_retries")
        counts.append(f"{sum(r > 0 for r in retries)} ({sum(retries)})")
    return " / ".join(counts)


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def report(selected, initial, official, all_savings):
    large_savings = [saving for dataset, saving in official.items() if dataset != "kitti"]
    lines = [
        "# Why the ten-update speedup varies across datasets", "",
        f"At 154 × 518, KITTI saved {official['kitti']:.2f}% of warm time in the historical paired panel, "
        "close to 21.19% in the later clean profile of three KITTI windows. The five 392 × 518 "
        f"datasets saved {min(large_savings):.2f}–{max(large_savings):.2f}% in the registered "
        "paired comparisons. Every selected "
        "Full10 run at 392 × 518 recorded allocator retries. PackedStorage recorded zero "
        "retries in all 120 selected runs, as did both methods at the smaller KITTI raster. "
        "Raster and retry status covary across these datasets, so this comparison cannot "
        "identify the timing effect of retries separately.", "",
        "The model uses 14 × 14 image patches. KITTI has 407 patches per view and the larger "
        "raster has 1,036. In the later KITTI profile, PackedStorage10 saved a median "
        "3.56 seconds in parameter restoration across the three clean pairs. That fixed "
        "saving is paid once per scene. [Later KITTI profile](README.md)", "",
        "## Final matched runs by dataset", "",
        "The panel takes the earliest complete same-pass triplet for each window (77 first pass, "
        "41 registered recovery, 2 completion-only). Clock and memory cells show Full10 / "
        "PackedStorage10. Times are native warm medians across windows. Savings are the registered "
        "paired geometric estimates. TUM windows are grouped within recordings and recordings "
        f"within physical sites. The {all_savings:.2f}% aggregate weights datasets equally.", "",
        row("Dataset", "Model H × W", "Pairs", "Warm median s", "Paired warm savings",
            "Peak allocated GiB", "Peak reserved GiB", "Runs with retries (total retries)",
            "First-pass timeouts"),
        row(*(["---"] * 9)),
    ]
    for dataset, pairs in selected.items():
        rasters = sorted({tuple(r["raster"]) for pair in pairs for r in pair})
        timeouts = " / ".join(str(sum(r["deployment"] == arm and r["status"] == "timeout"
                                      for r in initial[dataset])) for arm in ARMS)
        lines.append(row(LABELS[dataset], ", ".join(f"{h} × {w}" for h, w in rasters), len(pairs),
                         median_warm(pairs), f"{official[dataset]:.2f}%",
                         peak(pairs, "peak_allocated"), peak(pairs, "peak_reserved"), retry_cell(pairs), timeouts))
    wide = [pair for pairs in selected.values() for pair in pairs if pair[0]["raster"] == [392, 518]]
    kits = selected["kitti"]
    lines.extend([
        "", "Peak allocated is live PyTorch memory. Peak reserved is the allocator reservation "
        "and is shown as a range where it varied. Timeout counts are from the original 20 "
        "scheduled windows per arm in each dataset, including windows later recovered.", "",
        "## Retry groups at 392 × 518", "",
        f"Across the 100 large-raster pairs, warm medians were {median_warm(wide)} s and the median "
        f"paired saving was {median_seconds_saved(wide):.2f} s. At KITTI's smaller raster, the median "
        f"paired saving was {median_seconds_saved(kits):.2f} s. Retry groups are descriptive window-weighted "
        "summaries of completed receipts. Warm time does not increase monotonically across the groups.", "",
        row("Full10 retries", "Pairs", "Warm median s, Full / Packed", "Paired warm savings"),
        row(*(["---"] * 4)),
    ])
    for low, high in ((1, 2), (3, 5), (6, 9)):
        pairs = [pair for pair in wide if low <= pair[0]["allocation_retries"] <= high]
        lines.append(row(f"{low}–{high}", len(pairs), median_warm(pairs),
                         f"{(1 - geometric_mean(warm_ratios(pairs))) * 100:.2f}%"))
    lines.extend([
        "", "## Resolution and headroom follow-up", "",
        "Cross two model rasters with two allocator headroom settings on each of the same "
        "five-view inputs, with camera intrinsics adjusted consistently to the input raster. "
        "Pair Full10 with PackedStorage10 within each cell and alternate launch order. Measure "
        "warm time, retries, peak allocation and reservation, and completion. Score supplied-camera "
        "geometry against the same reference support at 10 actual updates to check the speed–quality tradeoff. "
        "For a separate shape-versus-content check across windows, preserve native aspect ratios, "
        "recalibrate intrinsics to the model raster, and match patch counts across raster shapes "
        "within a prespecified tolerance.",
        "", "## Reproduce", "",
        "The script reads the public first-pass rows, public recovery rows, and public "
        "completion ledger using the selected-pass map. It requires only Python's standard "
        "library. [First-pass intervals](../tco_six120_v1/public/report.md) · "
        "[Example public counters](../tco_six120_v1/public/kitti.json) · "
        "[Example recovery counters](../tco_six120_v1/public/recovery/argoverse2.json) · "
        "[Completion ledger](../tco_six120_v1/public/completion.json) · "
        "[Selected-pass map](../tco_six120_v1/independent_completion_sensitivity.json) · "
        "[Later KITTI profile](README.md)", "",
        "```powershell",
        "python -X utf8 scripts/report_tco_kitti_speed_gap.py --write",
        "```", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = report(*load(STUDY))
    if args.write:
        OUTPUT.write_text(output, encoding="utf-8", newline="\n")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
