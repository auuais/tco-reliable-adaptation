"""Compare equal-recording A40 and RTX 3080 cohorts using public ledgers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import fmean, geometric_mean


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "results/tco_official_7scenes_v1"
A40 = ROOT / "results/tco_official_7scenes_a40_v1"
MAP = ROOT / "manifests/sevenscenes_full_kf200.json"
MIB = 2**20
METHODS = "TCO", "PackedStorage"
HORIZONS = (10, 40)
IDENTITIES = ("frames", "input_file_sha256", "ground_truth_sha256", "seed",
              "lora_initial_sha256", "lora_rng_sha256", "view_permutations")


def read(path):
    return json.loads(path.read_bytes())


def bound_score(directory, row, revision):
    path = directory / row["score_file"]
    raw = path.read_bytes()
    score = json.loads(raw)
    expected = dict(sequence=row["sequence"], arm=row["arm"], steps=row["steps"], attempt=row["attempt"],
                    ground_truth_sha256=row["ground_truth_sha256"], metrics=row["metrics"],
                    distance_unit="m", upstream_revision=revision, numpy="2.1.2", scipy="1.15.2", open3d="0.19.0")
    if (hashlib.sha256(raw).hexdigest() != row["score_sha256"]
            or any(score[key] != value for key, value in expected.items())
            or score.get("frame_ids", score.get("frames")) != row["frames"]
            or score.get("prediction_sha256", score.get("predictions_sha256")) != row["predictions_sha256"]):
        raise ValueError(f"Score provenance differs from ledger at {path}")


def load_pairs(directory, rows, sequences, audit):
    """Choose the earliest scored same-pass pair for each recording and horizon."""
    index = {}
    for row in rows:
        if "metrics" not in row:
            continue
        seq = row["sequence"]
        pin = audit["sequences"][seq]
        key = seq, row["arm"], row["attempt"]
        frames = sequences[seq]
        steps = row["steps"]
        if (key in index or row["status"] != "completed" or row["seed"] != 42
                or row["frames"] != frames or row["input_file_sha256"] != pin["model_sha256"]
                or row["ground_truth_sha256"] != pin["gt_sha256"]
                or row["completed_adam_updates"] != steps or row["optimizer_tensors"] != 384
                or len(row["view_permutations"]) != steps
                or any(sorted(p) != list(range(len(frames))) for p in row["view_permutations"])):
            raise ValueError(f"Unexpected scored row {directory.name}/{key}")
        bound_score(directory, row, audit["upstream_tco_commit"])
        index[key] = row
    result = {steps: {} for steps in HORIZONS}
    for steps in HORIZONS:
        for seq in sequences:
            for attempt in ("attempt01", "attempt02"):
                standard, packed = (index.get((seq, f"{method}{steps}", attempt)) for method in METHODS)
                if standard is not None and packed is not None:
                    verify_identity(standard, packed, f"{directory.name}/{seq}/{steps}")
                    result[steps][seq] = (standard, packed)
                    break
    return result


def verify_identity(left, right, label):
    differences = [field for field in IDENTITIES if left[field] != right[field]]
    if differences:
        raise ValueError(f"Comparison identity mismatch for {label}: {', '.join(differences)}")


def describe(pairs):
    if not pairs:
        return None
    rows = list(pairs.values())
    metrics = {}
    for key, factor in (("Acc-mean", 1000), ("Comp-mean", 1000), ("NC-mean", 1)):
        standard, packed = (factor * fmean(pair[i]["metrics"][key] for pair in rows) for i in (0, 1))
        metrics[key] = (standard, packed, 100 * (packed / standard - 1))
    for key, factor in (("scene_seconds", 1), ("peak_allocated", MIB), ("peak_reserved", MIB)):
        standard, packed = (fmean(pair[i][key] for pair in rows) / factor for i in (0, 1))
        metrics[key] = (standard, packed, geometric_mean(b[key] / a[key] for a, b in rows))
    metrics["within"] = sum(
        all(b["metrics"][key] <= 1.05 * a["metrics"][key] for key in ("Acc-mean", "Comp-mean"))
        for a, b in rows
    )
    return metrics


def mean_cell(values, digits, percent=False):
    standard, packed, difference = values
    text = f"{standard:.{digits}f} → {packed:.{digits}f}"
    return f"{text} ({difference:+.2f}%)" if percent else text


def validate_recordings(local, cloud, reference):
    """Compare fixed subsets and check all available cross-device identities."""
    by_horizon = {}
    for steps, count in ((10, 12), (40, 4)):
        first = local[steps]
        second = cloud[steps]
        expected = reference[str(steps)]["earliest_complete_pair"]
        if len(first) != count or list(first) != expected["sequences"]:
            raise ValueError(f"Published RTX 3080 paired roster differs at {steps} updates")
        missing = [seq for seq in first if seq not in second]
        for seq in first:
            if seq in second:
                for a, b in zip(first[seq], second[seq], strict=True):
                    verify_identity(a, b, f"{seq}/{steps}/{a['arm']} across GPUs")
        subset = {seq: second[seq] for seq in first} if not missing else {}
        by_horizon[steps] = (subset, missing)
    return by_horizon


def make_report(local, cloud, matches, rows, sequence_count, final):
    title = "# A40 and RTX 3080 on the official 7-Scenes recordings"
    lines = [title, ""]
    if not final:
        lines.extend(["**Interim.** The A40 experiment and scoring are in progress.", ""])
    lines.extend([
        "The RTX 3080 cohort uses the earliest same-pass scored pair for each recording. "
        "The A40 comparison repeats that exact recording list at each update budget. The separate A40 "
        "full-roster rows show paired results from the 18 official recordings. "
        "Both A40 groups use the earliest same-pass scored pair.",
        "",
        "The public score receipts were checked against their ledger hashes and the shared input audit. "
        "For available cross-device matches, both arms agree on RGB/camera packet and ground-truth hashes, "
        "ordered frames, seed, initial LoRA weights, RNG receipt and every update’s view permutation. "
        "The runs share the same geometry evaluator. Host and allocator conditions differ, including the "
        "RTX 3080 memory cap and occupied-time limit. The comparisons describe the two deployments.",
        "",
        "Distances weight each recording equally. Values appear in TCO → PackedStorage order. "
        "Percentages show the PackedStorage change relative to TCO.",
        "",
        "| Updates | Deployment and roster | Pairs | Accuracy, mm | Completeness, mm | Normal consistency | Both errors within +5% |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    resources = [
        "", "Warm speedup is the geometric mean of each pair’s TCO time divided by its PackedStorage time. "
        "Allocated memory saving uses the geometric mean of the PackedStorage/TCO peak allocation ratios.",
        "",
        "| Updates | Deployment and roster | Warm s | Warm speedup | Peak allocated, MiB | Peak reserved, MiB | Allocated saving |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    coverage = ["", "## Recording coverage", ""]
    for steps in HORIZONS:
        subset, missing = matches[steps]
        for label, pairs, expected in (
            ("RTX 3080 matched subset", local[steps], len(local[steps])),
            ("A40 matched subset", subset, len(local[steps])),
            ("A40 full roster", cloud[steps], sequence_count),
        ):
            m = describe(pairs)
            if m is None:
                available = expected - len(missing) if label == "A40 matched subset" else 0
                lines.append(f"| {steps} | {label} | {available}/{expected} | — | — | — | — |")
                continue
            lines.append(f"| {steps} | {label} | {len(pairs)}/{expected} | "
                         f"{mean_cell(m['Acc-mean'], 2, True)} | {mean_cell(m['Comp-mean'], 2, True)} | "
                         f"{mean_cell(m['NC-mean'], 4)} | {m['within']}/{len(pairs)} |")
            warm, allocated, reserved = (m[key] for key in ("scene_seconds", "peak_allocated", "peak_reserved"))
            resources.append(f"| {steps} | {label} | {mean_cell(warm, 2)} | {1 / warm[2]:.2f}× | "
                             f"{mean_cell(allocated, 1)} | {mean_cell(reserved, 1)} | "
                             f"{100 * (1 - allocated[2]):.2f}% |")
        coverage.append(f"- **{steps} updates, matched recordings.** {', '.join(local[steps])}.")
        if missing:
            coverage.append(f"- **{steps} updates, A40 matches missing.** {', '.join(missing)}. "
                            "The A40 matched-subset row requires the entire RTX 3080 roster.")
        a40_retry = sum(pair[0]["attempt"] != "attempt01" for pair in cloud[steps].values())
        local_retry = sum(pair[0]["attempt"] != "attempt01" for pair in local[steps].values())
        statuses = Counter(r["status"] for r in rows if r["steps"] == steps and r["attempt"] == "attempt01")
        coverage.append(f"- **{steps} updates, first-pass A40 cases.** "
                        + ", ".join(f"{n} {status}" for status, n in sorted(statuses.items()))
                        + f". The paired results include {a40_retry} recovered A40 pairs and {local_retry} "
                          "recovered RTX 3080 pairs.")
    sources = [
        "", "## Source ledgers", "",
        "[RTX 3080 measurements](../tco_official_7scenes_v1/measurements.json) · "
        "[A40 measurements](measurements.json) · "
        "[Shared input audit](../tco_official_7scenes_v1/input_audit.json)",
    ]
    return "\n".join(lines + resources + coverage + sources) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Mark the deployment and scoring as closed")
    parser.add_argument("--output", type=Path, default=A40 / "hardware_comparison.md")
    args = parser.parse_args()
    sequences = read(MAP)
    audit = read(LOCAL / "input_audit.json")
    audit["sequences"] = {row["sequence"]: row for row in audit["sequences"]}
    if ({seq: [frame["id"] for frame in pin["frames"]] for seq, pin in audit["sequences"].items()}
            != sequences or len(sequences) != 18):
        raise ValueError("The public input audit does not match the official frame map")
    local_rows = read(LOCAL / "measurements.json")
    a40_rows = read(A40 / "measurements.json")["measurements"]
    local = load_pairs(LOCAL, local_rows, sequences, audit)
    cloud = load_pairs(A40, a40_rows, sequences, audit)
    matches = validate_recordings(local, cloud, read(LOCAL / "summary.json"))
    report = make_report(local, cloud, matches, a40_rows, len(sequences), args.final)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(report, encoding="utf-8", newline="\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
