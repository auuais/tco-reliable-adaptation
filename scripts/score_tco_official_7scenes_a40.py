"""Verify returned A40 receipts and replay the official 7-Scenes evaluator on CPU."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
import time

from report_tco_official_7scenes import MIB, describe
from score_tco_official_7scenes import (
    DATA_ROOT, FRAME_MAP, REPO, REVISION, file_sha256, np, o3d, scipy, score,
    source, upstream_program, write_json,
)


STUDY = "tco_official_7scenes_a40_v1"
INBOX = REPO / "reports" / STUDY
RESULTS = REPO / "results" / STUDY
INPUT_AUDIT = REPO / "results/tco_official_7scenes_v1/input_audit.json"
PILOT_SEQUENCES = ("office/seq-07", "stairs/seq-01")
ARMS = ("TCO", "PackedStorage")
ATTEMPTS = ("attempt01", "attempt02")
VERSIONS = {"numpy": np.__version__, "scipy": scipy.__version__, "open3d": o3d.__version__}
RECEIPT_FIELDS = (
    "completed_adam_updates", "optimizer_tensors", "scene_seconds", "cold_seconds",
    "peak_allocated", "peak_reserved", "allocation_retries", "gpu", "lora_initial_sha256",
    "lora_rng_sha256", "view_permutations", "depth_storage_path_counts",
    "autocast_dtype", "torch_version", "cuda_version", "gsplat_sha256",
)
MATCHED_FIELDS = (
    "frames", "seed", "input_file_sha256", "ground_truth_sha256", "lora_initial_sha256",
    "lora_rng_sha256", "view_permutations", "gpu", "cohort_sha256", "autocast_dtype",
    "torch_version", "cuda_version", "gsplat_sha256",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_receipt(directory, terminal, job, steps, frames, arm, *, source_tape=None, restore_direct=None):
    complete_path = directory / "complete.json"
    prediction = directory / "prediction.npz"
    rng = directory / "lora_rng.json"
    complete_sha = file_sha256(complete_path)
    pred_sha = file_sha256(prediction)
    complete = read(complete_path)
    if (complete_sha != terminal["complete_sha256"]
            or pred_sha != terminal["predictions_sha256"]
            or pred_sha != complete["predictions_sha256"]
            or not terminal["stopped"] or terminal["returncode"] != 0
            or terminal["run_id"] != job["run_id"] or terminal["id"] != job["id"]
            or any(complete.get(key) != value for key, value in job.items())
            or file_sha256(rng) != complete["lora_rng_sha256"]):
        raise ValueError(f"Broken receipt or prediction chain: {directory}")
    permutations = complete["view_permutations"]
    packed = arm.startswith("PackedStorage")
    source_tape = packed if source_tape is None else source_tape
    restore_direct = packed if restore_direct is None else restore_direct
    common = job["execution_profile"] == "common_retained_taps"
    config = complete["configuration"]
    expected_paths = {"compressed": steps} if source_tape else {}
    if (complete["completed_adam_updates"] != steps or complete["optimizer_tensors"] != 384
            or complete["gpu"] != "NVIDIA A40" or len(permutations) != steps
            or any(sorted(order) != list(range(len(frames))) for order in permutations)
            or complete["autocast_dtype"] != "bfloat16" or complete["cap_fraction"] != 1.0
            or complete["cap_bytes"] is not None or complete["cuda_total_bytes"] < 44 * 2**30
            or config["tco_steps"] != steps or config["seed"] != 42
            or config["tco_lr"] != 0.001 or config["lora_rank"] != 4 or config["lora_alpha"] != 16
            or complete["complete_decoder_stages"] != 24
            or complete["retained_taps"] != ([4, 11, 17, 23] if common else list(range(24)))
            or complete["frozen_patch_embed_released_after_native_extraction"] != common
            or complete["direct_parameter_restore"] != restore_direct
            or complete["depth_storage_path_counts"] != expected_paths
            or any(not math.isfinite(complete[key]) or complete[key] <= 0
                   for key in ("scene_seconds", "cold_seconds", "peak_allocated", "peak_reserved"))
            or complete["peak_reserved"] < complete["peak_allocated"]
            or complete["pointcloud_shape"] != [len(frames), 392, 518, 3]
            or complete["raster_shape"] != [len(frames), 3, 392, 518]):
        raise ValueError(f"Changed GPU, point export, optimizer or packed backward path: {directory}")
    return complete, complete_sha, prediction, pred_sha


def score_case(args, program, frames, pin, sequence, steps, arm, attempt, strict, cached):
    profile = "strict_native" if strict else "common_retained_taps"
    lane = Path("strict") if strict else Path()
    case = Path(str(steps)) / sequence / arm / attempt
    directory = args.inbox / lane / "cases" / case
    terminal_path = directory / "terminal.json"
    row = dict(sequence=sequence, frames=frames, steps=steps, arm=arm, attempt=attempt,
               execution_profile=profile, status="pending")
    if not terminal_path.is_file():
        return row
    terminal_sha = file_sha256(terminal_path)
    if directory in cached and cached[directory]["terminal_sha256"] == terminal_sha:
        return cached[directory]
    terminal = read(terminal_path)
    job_path = directory / "job.json"
    job = read(job_path)
    expected = dict(sequence=sequence, frames=frames, steps=steps, arm=arm, seed=42,
                    device_profile="a40", execution_profile=profile,
                    input_file_sha256=pin["model_sha256"])
    if any(job.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Case differs from registered input or A40 configuration: {directory}")
    row.update(expected, status=terminal["status"], terminal_sha256=terminal_sha,
               job_sha256=file_sha256(job_path))
    for key in ("occupied_seconds", "crossed_local_milestone", "reason", "elapsed_seconds"):
        if key in terminal:
            row[key] = terminal[key]
    if terminal["status"] != "completed":
        cached[directory] = row
        return row
    complete, complete_sha, prediction, pred_sha = verify_receipt(directory, terminal, job, steps, frames, arm)
    gt = args.gt / f"{sequence}.npz"
    gt_sha = file_sha256(gt)
    if gt_sha != pin["gt_sha256"]:
        raise ValueError(f"Ground truth differs from the official registration: {gt}")
    score_file = args.results / lane / "scores" / case.with_suffix(".json")
    provenance = dict(row, predictions_sha256=pred_sha, completion_receipt_sha256=complete_sha,
                      ground_truth_sha256=gt_sha, upstream_revision=REVISION,
                      distance_unit="m", omp_num_threads=os.environ["OMP_NUM_THREADS"], **VERSIONS)
    if score_file.exists():
        published = read(score_file)
        if any(published.get(key) != value for key, value in provenance.items()):
            raise ValueError(f"Published score provenance changed: {score_file}")
        metrics = published["metrics"]
    else:
        started = time.perf_counter()
        with np.load(prediction, allow_pickle=False) as pred, np.load(gt, allow_pickle=False) as ref:
            if ref["ind"].tolist() != frames or ("ind" in pred and pred["ind"].tolist() != frames):
                raise ValueError(f"Noncanonical ordered keyframes: {directory}")
            points = pred["pred_pts"]
            if points.dtype != np.float32:
                raise ValueError(f"Unexpected point-map dtype: {prediction}")
            metrics, registration = score(points, ref["pointclouds"], ref["valid_mask"], frames, program)
        write_json(score_file, dict(provenance, metrics=metrics, registration=registration,
                                    scoring_seconds=time.perf_counter() - started))
        print(f"Scored {profile} {sequence} {arm} {attempt}: {metrics}", flush=True)
    row.update({key: complete[key] for key in RECEIPT_FIELDS})
    row.update(metrics=metrics, score_file=score_file.relative_to(args.results).as_posix(),
               score_sha256=file_sha256(score_file), predictions_sha256=pred_sha,
               completion_receipt_sha256=complete_sha, ground_truth_sha256=gt_sha,
               cohort_sha256=sha256(complete["run_id"].encode()).hexdigest())
    cached[directory] = row
    return row


def verify_matched(a, b):
    for key in MATCHED_FIELDS:
        if a[key] != b[key]:
            raise ValueError(f"Mismatched {key} for {a['sequence']} {a['steps']}")


def matched(index, sequences, steps, attempts):
    pairs = []
    for seq in sequences:
        for attempt in attempts:
            a, b = (index.get((seq, f"{method}{steps}", attempt), {}) for method in ARMS)
            if "metrics" in a and "metrics" in b:
                verify_matched(a, b)
                pairs.append((a, b))
                break
    return pairs


def pair_summary(pairs):
    result = describe(pairs)
    if pairs:
        result["both_within_margin"] = {
            "accuracy": sum(b["metrics"]["Acc-mean"] <= a["metrics"]["Acc-mean"] * 1.05 for a, b in pairs),
            "completeness": sum(b["metrics"]["Comp-mean"] <= a["metrics"]["Comp-mean"] * 1.05 for a, b in pairs),
            "joint": result["both_within_margin"],
        }
        result["mean_error_thresholds_met"] = {
            key: result[metric]["change_pct"] <= 5
            for key, metric in (("accuracy", "accuracy_mm"), ("completeness", "completeness_mm"))
        }
        result["mean_allocation_retries"] = [fmean(pair[i]["allocation_retries"] for pair in pairs)
                                               for i in (0, 1)]
    return result


def summarize(rows, strict, sequences):
    index = {(r["sequence"], r["arm"], r["attempt"]): r for r in rows}
    primary = [row for row in rows if row["attempt"] == "attempt01"]
    pilot = [row for row in primary if row["sequence"] in PILOT_SEQUENCES]
    controls = []
    for native in strict:
        common = next((row for attempt in ATTEMPTS
                       if "metrics" in (row := index.get((native["sequence"], "TCO40", attempt), {}))), None)
        if common and "metrics" in native:
            verify_matched(common, native)
            controls.append(dict(sequence=native["sequence"], common_attempt=common["attempt"],
                                 equal_prediction_hash=native["predictions_sha256"] == common["predictions_sha256"],
                                 native_minus_common={k: native["metrics"][k] - common["metrics"][k]
                                                      for k in native["metrics"]},
                                 native_over_common_time=native["scene_seconds"] / common["scene_seconds"],
                                 native_over_common_peak=native["peak_allocated"] / common["peak_allocated"]))
    return dict(
        study=STUDY, primary_scored=sum("metrics" in row for row in primary), primary_expected=len(primary),
        pilot_scored=sum("metrics" in row for row in pilot), pilot_expected=len(pilot),
        strict_scored=sum("metrics" in row for row in strict), strict_expected=len(strict),
        strict_comparisons=controls,
        horizons={str(steps): dict(primary=pair_summary(matched(index, sequences, steps, ATTEMPTS[:1])),
                                   earliest_complete_pair=pair_summary(matched(index, sequences, steps, ATTEMPTS)))
                  for steps in (10, 40)},
    )


def make_report(summary, ledger, pilot):
    rows = ledger["measurements"]
    title = "# PackedStorage on the official 7-Scenes split with an NVIDIA A40"
    if pilot:
        title += " — pilot"
    lines = [title, "", "The paired comparison uses the registered RGB and camera priors, seed 42, "
             "and the authors’ ordered sparse keyframes. The A40 predictions are registered and scored on "
             "CPU with the pinned 7-Scenes evaluator. Distance means weight matched recordings equally. "
             "Timing and memory ratios use a geometric mean across those pairs.", "",
             "## Coverage", "", "| Cohort | Scored | Planned |", "|---|---:|---:|"]
    for key, label in (("primary", "First-pass main cases"), ("pilot", "Pilot subset"), ("strict", "Strict TCO40 controls")):
        if summary[f"{key}_expected"]:
            lines.append(f"| {label} | {summary[f'{key}_scored']} | {summary[f'{key}_expected']} |")
    lines.extend(["", "| Arm | First-pass status counts | Retry status counts |",
                  "|---|---|---|"])
    for steps in (10, 40):
        for method in ARMS:
            arm = f"{method}{steps}"
            counts = [Counter(r["status"] for r in rows if r["arm"] == arm and r["attempt"] == attempt)
                      for attempt in ATTEMPTS]
            a, b = (", ".join(f"{key} {n}" for key, n in sorted(c.items())) or "—" for c in counts)
            lines.append(f"| {arm} | {a} | {b} |")
    lines.extend(["", "## Paired reconstruction and runtime", "",
                  "Each method’s distance, time and memory means appear in TCO → PackedStorage order. "
                  "Changes compare the paired groups. Accuracy and completeness thresholds are applied independently.", "",
                  "| Updates | Pass | Pairs | Accuracy, mm | Completeness, mm | Normal consistency | "
                  "≤ +5% accuracy | ≤ +5% completeness |",
                  "|---:|---|---:|---:|---:|---:|:---:|:---:|"])
    resource_lines = ["", "| Updates | Pass | Warm s | Cold s | Paired warm speedup | Peak allocated MiB | "
                      "Peak reserved MiB | Paired allocated saving | Allocator retries |",
                      "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    matched_recordings = []
    for steps, results in summary["horizons"].items():
        for key, label in (("primary", "First"), ("earliest_complete_pair", "Including retries")):
            group = results[key]
            if not group["n"]:
                continue
            matched_recordings.append(f"- {steps} updates, {label.lower()} ({group['n']}). "
                                      + ", ".join(group["sequences"]))
            def means(metric, digits=2):
                entry = group[metric]
                return f"{entry['standard']:.{digits}f} → {entry['packed']:.{digits}f}"

            def change(metric):
                return f"{means(metric)} ({group[metric]['change_pct']:+.2f}%)"

            thresholds = ["Yes" if group["mean_error_thresholds_met"][m] else "No"
                          for m in ("accuracy", "completeness")]
            lines.append(f"| {steps} | {label} | {group['n']} | {change('accuracy_mm')} | "
                         f"{change('completeness_mm')} | {means('normal_consistency', 4)} | "
                         f"{' | '.join(thresholds)} |")
            a, b = group["mean_allocation_retries"]
            resource_lines.append(f"| {steps} | {label} | {means('warm_s')} | {means('cold_s')} | "
                                  f"{1 / group['warm_s']['paired_ratio']:.2f}× | {means('peak_mib', 1)} | "
                                  f"{means('reserved_mib', 1)} | {100 * (1 - group['peak_mib']['paired_ratio']):.2f}% | "
                                  f"{a:.2f} → {b:.2f} |")
    lines.extend(resource_lines)
    if matched_recordings:
        lines.extend(["", "### Recordings in the paired means", "", *matched_recordings])
    if ledger["strict_controls"]:
        lines.extend(["", "## Strict upstream TCO40 controls", "",
                      "Runtime and peak ratios divide strict upstream TCO40 by TCO40 with retained taps. "
                      "Distance changes are strict minus retained taps.", "",
                      "| Recording | Status | Accuracy change, mm | Completeness change, mm | Warm ratio | Peak ratio |",
                      "|---|---|---:|---:|---:|---:|"])
        controls = {c["sequence"]: c for c in summary["strict_comparisons"]}
        for row in ledger["strict_controls"]:
            if control := controls.get(row["sequence"]):
                diff = control["native_minus_common"]
                values = (f"{1000 * diff['Acc-mean']:+.4f} | {1000 * diff['Comp-mean']:+.4f} | "
                          f"{control['native_over_common_time']:.3f}× | {control['native_over_common_peak']:.3f}×")
            else:
                values = "— | — | — | —"
            lines.append(f"| {row['sequence']} | {row['status']} | {values} |")
    if ledger["infrastructure_incidents"]:
        lines.extend(["", "## Startup incident", "",
                      "The first Office seq-07 PackedStorage10 process exited during imports because its bundle "
                      "omitted `configs/diagnostic_profiles.json`. The process reached no model stage and "
                      "produced no GPU timing or prediction. The startup receipt is archived in the infrastructure "
                      "ledger. Scientific coverage and timeout counts use the registered cases above."])
    lines.extend(["", "## Per-case outcomes", "",
                  "| Recording | Arm | Attempt | Status | Accuracy, mm | Completeness, mm | Warm s | Cold s | "
                  "Peak allocated MiB | Peak reserved MiB | Allocator retries | Crossed 210 s |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|"])
    for row in rows:
        values = "— | — | — | — | — | — | —"
        if "metrics" in row:
            values = (f"{1000 * row['metrics']['Acc-mean']:.2f} | {1000 * row['metrics']['Comp-mean']:.2f} | "
                      f"{row['scene_seconds']:.2f} | {row['cold_seconds']:.2f} | {row['peak_allocated'] / MIB:.1f} | "
                      f"{row['peak_reserved'] / MIB:.1f} | {row['allocation_retries']}")
        milestone = {True: "Yes", False: "No"}.get(row.get("crossed_local_milestone"), "—")
        lines.append(f"| {row['sequence']} | {row['arm']} | {row['attempt']} | {row['status']} | "
                     f"{values} | {milestone} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, default=INBOX)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--gt", type=Path, default=DATA_ROOT)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=0)
    args = parser.parse_args()
    if args.poll_seconds < 0:
        parser.error("--poll-seconds cannot be negative")
    if args.results.resolve() == INPUT_AUDIT.parent.resolve():
        parser.error("A40 scores require a separate results directory")
    if VERSIONS != dict(numpy="2.1.2", scipy="1.15.2", open3d="0.19.0"):
        raise RuntimeError(f"Use the original evaluator environment: {VERSIONS}")
    frame_map = json.loads(source(FRAME_MAP, "96d67ff42975ede49091af6cc32c990554e48582"))
    audit = read(INPUT_AUDIT)
    pins = {pin["sequence"]: pin for pin in audit["sequences"]}
    if audit["upstream_tco_commit"] != REVISION or {s: [f["id"] for f in p["frames"]]
                                                   for s, p in pins.items()} != frame_map:
        raise ValueError("Input audit does not cover the canonical keyframes")
    sequences = PILOT_SEQUENCES if args.pilot_only else list(frame_map)
    program = upstream_program()
    cached = {}
    previous = None
    while True:
        primary = [score_case(args, program, frame_map[seq], pins[seq], seq, steps, f"{method}{steps}",
                              attempt, False, cached)
                   for seq in sequences for steps in (10, 40) for method in ARMS for attempt in ATTEMPTS]
        strict = [] if args.pilot_only else [
            score_case(args, program, frame_map[seq], pins[seq], seq, 40, "TCO40", "attempt01", True, cached)
            for seq in PILOT_SEQUENCES
        ]
        summary = summarize(primary, strict, sequences)
        infrastructure = []
        for receipt in sorted((args.inbox / "infrastructure").rglob("terminal.json")):
            terminal = read(receipt)
            fields = ("status", "reason", "occupied_seconds", "returncode", "last_progress")
            infrastructure.append(dict({key: terminal[key] for key in fields if key in terminal},
                                       terminal_sha256=file_sha256(receipt),
                                       path=receipt.relative_to(args.inbox).as_posix()))
        ledger = dict(measurements=[row for row in primary if row["status"] != "pending"
                                    or row["attempt"] == "attempt01"], strict_controls=strict,
                      infrastructure_incidents=infrastructure)
        current = summary, ledger
        if current != previous:
            prefix = "pilot_" if args.pilot_only else ""
            write_json(args.results / f"{prefix}measurements.json", ledger)
            write_json(args.results / f"{prefix}summary.json", summary)
            report = args.results / f"{prefix}benchmark.md"
            temp = report.with_suffix(".tmp")
            temp.write_text(make_report(summary, ledger, args.pilot_only), encoding="utf-8")
            temp.replace(report)
            print(f"Primary {summary['primary_scored']}/{summary['primary_expected']}; "
                  f"pilot {summary['pilot_scored']}/{summary['pilot_expected']}; "
                  f"strict {summary['strict_scored']}/{summary['strict_expected']}", flush=True)
            previous = current
        if not args.poll_seconds or (args.pilot_only and summary["pilot_scored"] == summary["pilot_expected"]):
            return
        if (summary["strict_scored"] == summary["strict_expected"]
                and all(horizon["earliest_complete_pair"]["n"] == len(sequences)
                        for horizon in summary["horizons"].values())):
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
