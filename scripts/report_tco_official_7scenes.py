"""Publish and summarize the two official sparse 7-Scenes comparisons."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, geometric_mean


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_official_7scenes_v1"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = ROOT / "reports" / STUDY
FRAMES = ROOT / "manifests/sevenscenes_full_kf200.json"
MIB = 1024 ** 2


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def collect():
    rows = []
    for case in sorted((PRIVATE / "cases").rglob("terminal.json")):
        directory = case.parent
        horizon, room, sequence, arm, attempt = directory.relative_to(PRIVATE / "cases").parts
        terminal = read(case)
        job = read(directory / "job.json")
        assert job["sequence"] == f"{room}/{sequence}" and job["frames"] == read(FRAMES)[job["sequence"]]
        assert job["steps"] == int(horizon) and job["arm"] == arm
        assert terminal["stopped"] and terminal["rental_compute_usd"] == 0
        row = {k: job[k] for k in ("sequence", "frames", "arm", "steps", "seed", "input_file_sha256")}
        row.update(attempt=attempt, status=terminal["status"], occupied_seconds=terminal["occupied_seconds"],
                   terminal_sha256=digest(case))
        if terminal["status"] == "completed":
            receipt_file = directory / "complete.json"
            assert digest(receipt_file) == terminal["complete_sha256"]
            receipt = read(receipt_file)
            assert receipt["completed_adam_updates"] == job["steps"] and receipt["optimizer_tensors"] == 384
            assert receipt["predictions_sha256"] == digest(directory / "prediction.npz")
            assert receipt["seed"] == job["seed"] == 42 and receipt["input_file_sha256"] == job["input_file_sha256"]
            packed = arm == f"PackedStorage{horizon}"
            assert sum(receipt["depth_storage_path_counts"].values()) == (job["steps"] if packed else 0)
            for k in ("completed_adam_updates", "optimizer_tensors", "scene_seconds", "cold_seconds",
                      "inference_seconds", "placement_seconds", "peak_allocated", "peak_reserved", "cap_bytes",
                      "allocation_retries", "cuda_free_bytes_before", "lora_initial_sha256", "lora_rng_sha256",
                      "view_permutations", "raster_shape", "packing", "depth_storage_path_counts", "predictions_sha256"):
                row[k] = receipt[k]
            row["complete_sha256"] = terminal["complete_sha256"]
            prefix = PUBLIC if attempt == "attempt01" else PUBLIC / "retry"
            score_file = prefix / "scores" / horizon / room / sequence / f"{arm}.json"
            if score_file.exists():
                score = read(score_file)
                assert score["prediction_sha256"] == receipt["predictions_sha256"]
                assert score["sequence"] == row["sequence"] and score["frame_ids"] == row["frames"]
                assert score["arm"] == arm and score["attempt"] == attempt and score["distance_unit"] == "m"
                row.update(metrics=score["metrics"], ground_truth_sha256=score["ground_truth_sha256"],
                           score_file=score_file.relative_to(PUBLIC).as_posix(), score_sha256=digest(score_file))
        rows.append(row)
    return rows


def matched(rows, steps, allow_retry):
    by_case = {(r["sequence"], r["arm"], r["attempt"]): r for r in rows if r["steps"] == steps}
    pairs = []
    for seq in read(FRAMES):
        for attempt in (("attempt01", "attempt02") if allow_retry else ("attempt01",)):
            a, b = (by_case.get((seq, f"{name}{steps}", attempt)) for name in ("TCO", "PackedStorage"))
            if a and b and "metrics" in a and "metrics" in b:
                for key in ("input_file_sha256", "frames", "view_permutations", "lora_initial_sha256",
                            "lora_rng_sha256", "ground_truth_sha256"):
                    if a[key] != b[key]:
                        raise ValueError(f"Paired {key} differs for {seq} at {steps}")
                pairs.append((a, b))
                break
    return pairs


def describe(pairs):
    if not pairs:
        return {"n": 0}
    def arm_means(fn):
        return [fmean(fn(pair[i]) for pair in pairs) for i in (0, 1)]
    result = {"n": len(pairs), "sequences": [a["sequence"] for a, _ in pairs]}
    for key, metric in (("accuracy_mm", "Acc-mean"), ("completeness_mm", "Comp-mean"),
                        ("normal_consistency", "NC-mean")):
        factor = 1 if metric == "NC-mean" else 1000
        a, b = arm_means(lambda r: r["metrics"][metric] * factor)
        result[key] = {"standard": a, "packed": b, "change_pct": 100 * (b / a - 1)}
    for name, key, factor in (("warm_s", "scene_seconds", 1), ("cold_s", "cold_seconds", 1),
                              ("peak_mib", "peak_allocated", MIB), ("reserved_mib", "peak_reserved", MIB)):
        a, b = arm_means(lambda r: r[key] / factor)
        ratio = geometric_mean(brow[key] / arow[key] for arow, brow in pairs)
        result[name] = {"standard": a, "packed": b, "paired_ratio": ratio}
    result["both_within_margin"] = sum(all(b["metrics"][m] <= a["metrics"][m] * 1.05
                                            for m in ("Acc-mean", "Comp-mean")) for a, b in pairs)
    result["lower_peak_pairs"] = sum(b["peak_allocated"] < a["peak_allocated"] for a, b in pairs)
    result["faster_pairs"] = sum(b["scene_seconds"] < a["scene_seconds"] for a, b in pairs)
    return result


def delivered(rows, arm):
    primary = [r for r in rows if r["arm"] == arm and r["attempt"] == "attempt01" and "metrics" in r]
    if not primary:
        return {"n": 0}
    return dict(n=len(primary), warm_s=fmean(r["scene_seconds"] for r in primary),
                peak_mib=fmean(r["peak_allocated"] / MIB for r in primary),
                accuracy_mm=1000*fmean(r["metrics"]["Acc-mean"] for r in primary),
                completeness_mm=1000*fmean(r["metrics"]["Comp-mean"] for r in primary))


def summarize(rows):
    return {str(h): {
        "primary_counts": {f"{name}{h}": dict(Counter(r["status"] for r in rows
                           if r["arm"] == f"{name}{h}" and r["attempt"] == "attempt01"))
                           for name in ("TCO", "PackedStorage")},
        "retry_counts": {f"{name}{h}": dict(Counter(r["status"] for r in rows
                         if r["arm"] == f"{name}{h}" and r["attempt"] == "attempt02"))
                         for name in ("TCO", "PackedStorage")},
        "first_pass_delivered_means": {f"{name}{h}": delivered(rows, f"{name}{h}")
                                       for name in ("TCO", "PackedStorage")},
        "primary": describe(matched(rows, h, False)), "earliest_complete_pair": describe(matched(rows, h, True))
    } for h in (10, 40)}


def make_tables(rows, summary):
    md = ["# PackedStorage on all 18 official 7-Scenes recordings", "",
          "The 18-recording panel covers seven rooms, 16 five-view inputs and two three-view Stairs inputs. "
          "Standard TCO and PackedStorage use identical frame sets and ten or forty optimizer updates "
          "on one RTX 3080 with an 8,960 MiB allocator cap. Each deployment has a 210-second limit. "
          "RunPod spend was $0.", "",
          "[Protocol and capacity amendment](protocol.md) · [Input audit](input_audit.json) · "
          "[Official evaluator replay](evaluator.md) · [Per-deployment measurements](measurements.json)", "",
          "## First-pass coverage", "",
          "| Method | Completed | Scored | Timed out | Out of memory | Other terminal failures |",
          "|---|---:|---:|---:|---:|---:|"]
    for h in (10, 40):
        for method in ("TCO", "PackedStorage"):
            arm = f"{method}{h}"
            group = [r for r in rows if r["arm"] == arm and r["attempt"] == "attempt01"]
            counts = Counter(r["status"] for r in group)
            other = len(group) - sum(counts[k] for k in ("completed", "timeout", "oom"))
            md.append(f"| {arm} | {counts['completed']}/18 | {sum('metrics' in r for r in group)}/18 | "
                      f"{counts['timeout']} | {counts['oom']} | {other} |")
    md.extend(["", "Mean over each method’s own successful first-pass recordings. "
               "The paired table below uses the same recordings for both methods.", "",
               "| Method | Scored | Accuracy, mm | Completeness, mm | Warm s | Peak allocated, MiB |",
               "|---|---:|---:|---:|---:|---:|"])
    for h in (10, 40):
        for arm, arm_summary in summary[str(h)]["first_pass_delivered_means"].items():
            if arm_summary["n"]:
                md.append(f"| {arm} | {arm_summary['n']}/18 | {arm_summary['accuracy_mm']:.2f} | "
                          f"{arm_summary['completeness_mm']:.2f} | {arm_summary['warm_s']:.2f} | "
                          f"{arm_summary['peak_mib']:.0f} |")
    md.extend(["", "## Paired reconstruction and efficiency", "",
               "Distances use the authors’ predicted-camera point map and evaluator. Accuracy and completeness "
               "are averaged in millimetres over the same recordings, each weighted equally. Error deltas are "
               "percent changes in those arithmetic means. Warm time includes placement and packing from the "
               "CPU-resident checkpoint through host point-map export. Peak GPU memory is PyTorch allocated "
               "memory. Paired speedup and memory saving use geometric means of per-recording ratios.", "",
               "| Updates | Pairs | Metric | Standard TCO | PackedStorage | Paired comparison |",
               "|---:|---:|---|---:|---:|---:|"])
    for h in (10, 40):
        group = summary[str(h)]["earliest_complete_pair"]
        if not group["n"]:
            continue
        for metric, label in (("accuracy_mm", "Accuracy error, mm"), ("completeness_mm", "Completeness error, mm"),
                              ("normal_consistency", "Normal consistency"), ("warm_s", "Warm time, s"),
                              ("cold_s", "Cold time, s"), ("peak_mib", "Peak allocated, MiB"),
                              ("reserved_mib", "Peak reserved, MiB")):
            v = group[metric]
            if metric in ("warm_s", "cold_s"):
                delta = f"{1 / v['paired_ratio']:.3f}× speedup"
            elif metric in ("peak_mib", "reserved_mib"):
                delta = f"{100 * (1 - v['paired_ratio']):.2f}% saving"
            else:
                delta = f"{v['change_pct']:+.2f}%"
            precision = 4 if metric == "normal_consistency" else 2
            md.append(f"| {h} | {group['n']} | {label} | {v['standard']:.{precision}f} | "
                      f"{v['packed']:.{precision}f} | {delta} |")
    md.extend(["", "## Effect of the paired retries", "",
               "| Updates | Pass | Scored pairs | Accuracy change | Completeness change | Both errors within +5% |",
               "|---:|---|---:|---:|---:|---:|"])
    for h in (10, 40):
        for key, label in (("primary", "First pass"), ("earliest_complete_pair", "After paired retries")):
            group = summary[str(h)][key]
            if group["n"]:
                md.append(f"| {h} | {label} | {group['n']}/18 | {group['accuracy_mm']['change_pct']:+.2f}% | "
                          f"{group['completeness_mm']['change_pct']:+.2f}% | {group['both_within_margin']}/{group['n']} |")
    md.extend(["", "## Per-recording comparison", "",
               "Each cell gives standard TCO → PackedStorage. When a paired recovery was required, the table uses "
               "the earliest complete same-pass pair. Missing pairs remain in the coverage table. "
               "Speedup above 1× and positive memory saving favor PackedStorage.", "",
               "| Recording | Views | Updates | Accuracy, mm | Completeness, mm | Speedup | Peak memory saving | Both errors ≤+5% |",
               "|---|---:|---:|---:|---:|---:|---:|:---:|"])
    for h in (10, 40):
        for a, b in matched(rows, h, True):
            errors = []
            for metric in ("Acc-mean", "Comp-mean"):
                v1, v2 = [r["metrics"][metric] * 1000 for r in (a, b)]
                errors.append(f"{v1:.2f} → {v2:.2f} ({100 * (v2/v1-1):+.2f}%)")
            ok = all(b["metrics"][key] <= 1.05 * a["metrics"][key] for key in ("Acc-mean", "Comp-mean"))
            md.append(f"| {a['sequence']} | {len(a['frames'])} | {h} | {' | '.join(errors)} | "
                      f"{a['scene_seconds']/b['scene_seconds']:.2f}× | "
                      f"{100*(1-b['peak_allocated']/a['peak_allocated']):.2f}% | {'Yes' if ok else 'No'} |")
    md.extend(["", "## Recordings without a standard TCO score", "",
               "Each row gives the first-pass PackedStorage outcome on a recording where standard TCO "
               "exhausted both attempts. Accuracy and completeness are measured against ground truth. "
               "A relative speed or quality difference requires a completed standard run.", "",
               "| Recording | Views | Updates | Packed accuracy, mm | Packed completeness, mm | Warm time, s | Peak allocated, MiB | Standard outcomes |",
               "|---|---:|---:|---:|---:|---:|---:|---|"])
    for h in (10, 40):
        complete = {a["sequence"] for a, _ in matched(rows, h, True)}
        for seq in read(FRAMES):
            if seq in complete:
                continue
            available = [r for r in rows if r["steps"] == h and r["sequence"] == seq]
            packed = next((r for r in available if r["arm"] == f"PackedStorage{h}" and
                           r["attempt"] == "attempt01" and "metrics" in r), None)
            if packed:
                statuses = ", ".join(r["status"] for r in available if r["arm"] == f"TCO{h}")
                md.append(f"| {seq} | {len(packed['frames'])} | {h} | {1000*packed['metrics']['Acc-mean']:.2f} | "
                          f"{1000*packed['metrics']['Comp-mean']:.2f} | {packed['scene_seconds']:.2f} | "
                          f"{packed['peak_allocated']/MIB:.0f} | {statuses} |")
    return "\n".join(md) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Publish measurements from local receipts.")
    args = parser.parse_args()
    measurements = PUBLIC / "measurements.json"
    if args.collect:
        rows = collect()
        write(measurements, rows)
    else:
        rows = read(measurements)
        for row in rows:
            if "score_file" in row and digest(PUBLIC / row["score_file"]) != row["score_sha256"]:
                raise ValueError("Published score differs from the measurement ledger")
    summary = summarize(rows)
    if args.collect:
        write(PUBLIC / "summary.json", summary)
        (PUBLIC / "benchmark.md").write_text(make_tables(rows, summary), encoding="utf-8")
    elif read(PUBLIC / "summary.json") != summary:
        raise ValueError("Published summary differs from the measurement ledger")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
