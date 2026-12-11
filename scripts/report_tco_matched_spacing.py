"""Generate recording-paired estimates and the individual RTX 3080 attempt ledger."""
import argparse
from collections import Counter
import os
from pathlib import Path
import re
from statistics import mean, median
from uuid import uuid4

from score_tco_spacing_3080 import METHODS, launch, require
from tco_final_ln_protocol import ROOT, read, seal, sha


SCRATCH = Path("E:/ResearchData/TCO/runs/five_view_spacing_3080_v1")
REGISTER = ROOT / "manifests/tco_matched_spacing_v1.json"
METRICS = ("accuracy_mm", "completeness_mm", "median_absolute_log_shape_error")
CONTRASTS = (
    ("FrozenVGGT", "FrozenSupplied"),
    ("FrozenSupplied", "TCO10"), ("FrozenSupplied", "TCO40"),
    ("FrozenVGGT", "TCO10"), ("FrozenVGGT", "TCO40"), ("TCO10", "TCO40"),
)


def relative_gain(candidate, reference):
    if candidate is None or reference is None or reference <= 0:
        return None
    return 100 * (1 - candidate / reference)


def logical_methods(physical):
    return ("FrozenVGGT", "FrozenSupplied") if physical == "FrozenVGGT" else (physical,)


def history(job, window, scratch):
    folder = scratch / "cases" / job["dataset"] / job["id"]
    attempts, task = [], None
    for directory in sorted(folder.glob("attempt[0-9][0-9]")):
        terminal = directory / "terminal.json"
        if not terminal.is_file():
            attempts.append(dict(attempt=directory.name, status="running_or_unsealed"))
            continue
        row = read(terminal)
        require(row["id"] == job["id"] and row["rental_compute_usd"] == 0 and row["stopped"],
                f"Invalid terminal receipt: {terminal}")
        entry = dict(row, attempt=directory.name, terminal_sha256=sha(terminal))
        stdout = directory / "stdout.log"
        if row["status"] == "timeout" and stdout.is_file():
            # The upstream loop prints the loss before running backward or Adam.
            steps = re.findall(r"^\s*(\d+)\s*\|", stdout.read_text(errors="replace"), re.MULTILINE)
            entry.update(last_logged_step=int(steps[-1]) if steps else None, stdout_sha256=sha(stdout))
        attempts.append(entry)
        if row["status"] == "completed":
            require(task is None, f"Duplicate completed attempt: {job['id']}")
            complete = directory / "model/complete.json"
            require(sha(complete) == row["complete_sha256"], f"Completed receipt changed: {job['id']}")
            receipt = read(complete)
            require(read(directory / "job.json") == job and all(receipt.get(k) == v for k, v in job.items()),
                    f"Completed worker used a different registered job: {job['id']}")
            task = dict(job=job, attempt_path=directory.relative_to(scratch / "cases").as_posix(),
                        receipt_sha256=row["complete_sha256"], model=window["model_path"],
                        reference=window["reference_path"], reference_sha256=window["reference_sha256"],
                        reference_file_sha256=window["reference_file_sha256"],
                        valid_points=window["valid_reference_points_per_view"])
    if task is not None:
        require(attempts[-1]["status"] == "completed", f"Relaunch followed a success: {job['id']}")
    return attempts, task


def logical_rows(jobs, ledger, scratch):
    rows = []
    for job in jobs:
        attempts, task = ledger[job["id"]]
        status = attempts[-1]["status"] if attempts else "pending"
        score, receipt = {}, {}
        if task:
            receipt = read(scratch / "cases" / task["attempt_path"] / "model/complete.json")
            score_path = scratch / "scores" / (job["id"] + ".json")
            if score_path.is_file():
                score = read(score_path)
                require(score["job_id"] == job["id"] and score["model_receipt_sha256"] == task["receipt_sha256"],
                        f"Scoring provenance changed: {job['id']}")
            else:
                status = "completed_unscored"
        for method in logical_methods(job["method"]):
            row = dict(job_id=job["id"], window_id=job["slug"], method=method, status=status)
            if task:
                supplied = method == "FrozenSupplied"
                prefix = "supplied_" if supplied else ""
                row.update(model_receipt_sha256=task["receipt_sha256"],
                           prediction_sha256=receipt["predictions_sha256"], readouts_sha256=receipt["readouts_sha256"],
                           scene_seconds=receipt[prefix + "scene_seconds"],
                           cold_seconds=(receipt["cold_seconds"] - receipt["scene_seconds"]
                                         + receipt["supplied_scene_seconds"] if supplied else receipt["cold_seconds"]),
                           peak_allocated_gib=receipt[prefix + "peak_allocated"] / 1024**3,
                           peak_reserved_gib=receipt[prefix + "peak_reserved"] / 1024**3,
                           allocation_retries=receipt["allocation_retries"], oom_count=receipt["oom_count"],
                           view_permutations=receipt["view_permutations"],
                           completed_adam_updates=receipt["completed_adam_updates"],
                           final_predicted_scale=receipt["final_predicted_scale"])
            if score:
                row.update(score["scores"]["supplied" if method == "FrozenSupplied" else "native"])
                row["score_sha256"] = sha(score_path)
                row["center_axial_depth"] = score["center_axial_depth"]
                row["median_absolute_log_shape_error"] = score["center_axial_depth"]["median_absolute_log_shape_error"]
                row["mean_relative_rotation_error_deg"] = score["mean_relative_rotation_error_deg"]
            rows.append(row)
    return rows


def summarize(windows, rows):
    recordings = sorted({w["recording"] for w in windows})
    strides = sorted({w["stride_frames"] for w in windows})
    indexed = {(w["recording"], w["stride_frames"]): w for w in windows}
    scores = {(r["window_id"], r["method"]): r for r in rows}
    require(len(indexed) == len(windows) == len(recordings) * len(strides) and len(scores) == len(rows)
            and set(scores) == {(w["id"], m) for w in windows for m in METHODS}, "Incomplete or repeated method/setting roster")
    for recording in recordings:
        support = {center["support_sha256"] for stride in strides for method in METHODS
                   if (center := scores[indexed[recording, stride]["id"], method].get("center_axial_depth"))}
        require(len(support) <= 1, f"Fixed target GT depth or mask changed: {recording}")
    for w in windows:
        ten, forty = (scores[w["id"], method].get("view_permutations", []) for method in ("TCO10", "TCO40"))
        if ten and forty:
            require(ten == forty[:len(ten)], f"TCO steps change the seeded view prefix: {w['id']}")

    contrast_rows, spacing_rows = [], []
    for reference, candidate in CONTRASTS:
        for metric in METRICS:
            gains = {}
            for stride in strides:
                gain_by_recording = {}
                for recording in recordings:
                    window_id = indexed[recording, stride]["id"]
                    gain_by_recording[recording] = relative_gain(scores[window_id, candidate].get(metric),
                                                                 scores[window_id, reference].get(metric))
                gains[stride] = gain_by_recording
                available = [v for v in gain_by_recording.values() if v is not None]
                contrast_rows.append(dict(reference=reference, candidate=candidate, stride_frames=stride, metric=metric,
                                          estimate_pct=mean(available) if available else None, n=len(available),
                                          harmed_over_5pct=sum(v < -5 for v in available),
                                          range_pct=[min(available), max(available)] if available else None,
                                          recordings=gain_by_recording))
            short = strides[0]
            for stride in strides[1:]:
                deltas = {r: gains[stride][r] - gains[short][r] if gains[stride][r] is not None
                          and gains[short][r] is not None else None for r in recordings}
                available = [v for v in deltas.values() if v is not None]
                spacing_rows.append(dict(reference=reference, candidate=candidate, short_stride=short,
                                         larger_stride=stride, metric=metric, recordings=deltas, n=len(available),
                                         mean_delta_pp=mean(available) if available else None,
                                         positive=sum(v > 0 for v in available), negative=sum(v < 0 for v in available),
                                         zero=sum(v == 0 for v in available)))
    resource_rows = []
    for stride in strides:
        for method in METHODS:
            cells = [scores[w["id"], method] for w in windows if w["stride_frames"] == stride]
            complete = [r for r in cells if "scene_seconds" in r]
            resource_rows.append(dict(stride_frames=stride, method=method, completed=len(complete), expected=len(cells),
                                      medians={k: median(r[k] for r in complete) if complete else None
                                               for k in ("scene_seconds", "cold_seconds", "peak_allocated_gib",
                                                         "peak_reserved_gib")}))
    return dict(gains=contrast_rows, gain_by_spacing=spacing_rows, resources_by_method_and_spacing=resource_rows)


def markdown(report):
    def fmt(value, digits=2):
        return '—' if value is None else f'{value:.{digits}f}'

    analysis = report["analysis"]
    rows = report["rows"]
    recordings = sorted({w["recording"] for w in report["windows"]})
    windows = {w["id"]: w for w in report["windows"]}
    label = {"accuracy_mm": "Accuracy", "completeness_mm": "Completeness",
             "median_absolute_log_shape_error": "Center depth shape"}
    status = Counter(r["status"] for r in report["attempts"])
    totals = ", ".join(f"{n} {key}" for key, n in sorted(status.items())) or "none yet"
    height, width = report["raster_hw"]
    long = max(w["stride_frames"] for w in windows.values())
    primary = {r["metric"]: r for r in analysis["gain_by_spacing"]
               if r["candidate"] == "TCO40" and r["reference"] == "FrozenSupplied" and r["larger_stride"] == long}
    endpoints = ("accuracy_mm", "completeness_mm")
    if all(primary[metric]["n"] for metric in endpoints):
        headline = ("The primary TCO40 long-minus-short effect was "
                    + " and ".join(f"{fmt(primary[k]['mean_delta_pp'])} pp for {label[k].lower()} "
                                   f"({primary[k]['n']}/{len(recordings)} pairs)" for k in endpoints) + ".")
        short = min(w["stride_frames"] for w in windows.values())
        absolute_gains = [r["estimate_pct"] for r in analysis["gains"]
                          if r["candidate"] == "TCO40" and r["reference"] == "FrozenSupplied"
                          and r["metric"] in endpoints and r["stride_frames"] in (short, long)]
        if len(absolute_gains) == 4 and all(value is not None and value < 0 for value in absolute_gains):
            headline += " TCO40 had higher accuracy and completeness errors on average at both spacings."
    else:
        headline = "The primary TCO40 long-minus-short effect is unavailable because there are no complete recording pairs."
    lines = [f"# Five-view spacing control on the RTX 3080 ({height} × {width})", "",
             f"Physical GPU ledger — {totals}. One frozen forward per window provides both readouts.", "",
             "## Paired spacing effects", "", headline, "",
             "Positive values indicate a larger relative error reduction with wider spacing. Each recording contributes "
             "one long-minus-short difference in `100 × (1 − candidate error / reference error)`. Estimates average "
             "available recording pairs equally. An unavailable arm removes that recording from the relevant comparison. "
             "The primary comparison uses native TCO against frozen VGGT depth placed with the supplied cameras. "
             "Four fixed recordings and one seed make this an exploratory test. Each spacing changes the four source frames "
             "and the surfaces visible in them, so the five-view estimates together measure the spacing and source-content change.", "",
             "| Candidate vs reference | Stride contrast | Endpoint | " + " | ".join(recordings) + " | Mean pp | Pairs |",
             "|---|---|---|" + "---:|" * (len(recordings) + 2)]
    for item in analysis["gain_by_spacing"]:
        if item["reference"] in ("FrozenSupplied", "FrozenVGGT") and item["candidate"].startswith("TCO"):
            vals = " | ".join(fmt(item["recordings"][r]) for r in recordings)
            lines.append(f"| {item['candidate']} vs {item['reference']} | {item['larger_stride']} − {item['short_stride']} | "
                         f"{label[item['metric']]} | {vals} | {fmt(item['mean_delta_pp'])} | {item['n']}/{len(recordings)} |")
    lines += ["", "## Frozen camera placement and adaptation gains", "",
              "Values are mean paired relative error reductions across available recordings. Parentheses give the pair count "
              "and the count with more than 5% worsening, in that order. The JSON also records the range and each recording's gain. "
              "The TCO40 vs TCO10 rows measure the additional benefit of 30 optimizer updates.", "",
              "| Candidate vs reference | Stride | Accuracy % | Completeness % | Center depth shape % |",
              "|---|---:|---:|---:|---:|"]
    groups = {}
    for item in analysis["gains"]:
        key = (item["candidate"], item["reference"], item["stride_frames"])
        groups.setdefault(key, {})[item["metric"]] = (f"{fmt(item['estimate_pct'])} "
                                                    f"({item['n']}, {item['harmed_over_5pct']})")
    for (candidate, reference, stride), values in groups.items():
        lines.append(f"| {candidate} vs {reference} | {stride} | " + " | ".join(values[k] for k in METRICS) + " |")
    lines += ["", "## Absolute errors", "",
              "| Recording | Stride | Method | Status | Accuracy mm | Completeness mm | Center depth shape |",
              "|---|---:|---|---|---:|---:|---:|"]
    for row in rows:
        w = windows[row["window_id"]]
        values = " | ".join(fmt(row.get(k), 4 if k == METRICS[-1] else 2) for k in METRICS)
        lines.append(f"| {w['recording']} | {w['stride_frames']} | {row['method']} | {row['status']} | {values} |")
    lines += ["", "## Capture geometry and prediction diagnostics", "",
              "Depth-consistent overlap is a reference-only diagnostic. Frozen rotation disagreement is the mean angular "
              "error of the four predicted cameras relative to the center camera, compared with the supplied relative rotations. "
              "Center depth shape is the median absolute log-depth residual from the median log ratio on identical GT-valid "
              "positive-depth center pixels. The median removes scalar depth differences. This endpoint requires every pixel "
              "in the fixed mask to have a positive prediction. It uses the exported depth before any surface alignment.", "",
              "| Recording | Stride | Span frames | Mean center baseline m | Mean center rotation ° | Mean overlap % | Frozen rotation error ° | Center coverage % (frozen / 10 / 40) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lookup = {(r["window_id"], r["method"]): r for r in rows}
    for w in windows.values():
        g = w["geometry"]
        overlap = g.get("center_to_source_depth_consistent_fraction")
        if isinstance(overlap, list):
            overlap = mean(overlap)
        frozen = lookup[w["id"], "FrozenVGGT"]
        coverage = []
        for method in ("FrozenVGGT", "TCO10", "TCO40"):
            center = lookup[w["id"], method].get("center_axial_depth")
            coverage.append(fmt(100 * center["coverage"], 3) if center else "—")
        lines.append(f"| {w['recording']} | {w['stride_frames']} | {w['temporal_span_frames']} | "
                     f"{fmt(g.get('mean_center_to_source_baseline_m'), 3)} | {fmt(g.get('mean_center_to_source_rotation_deg'))} | "
                     f"{fmt(overlap * 100 if overlap is not None else None)} | {fmt(frozen.get('mean_relative_rotation_error_deg'))} | "
                     + " / ".join(coverage) + " |")
    lines += ["", "## GPU time, memory and censoring", "",
              "Time and memory medians use completed physical jobs. Scene time excludes checkpoint loading and cold time "
              "includes it. Torch allocator peaks are in GiB. Frozen supplied resource values include the shared forward "
              "and its own readout. The physical attempt ledger counts the frozen job once. Watchdog timeouts are "
              "right-censored deployment observations with no geometry score. The last logged step is zero-based "
              "and records a loss printed before backward and Adam. CPU scoring time is separate.", "",
              "| Method | Stride | Completed | Scene s | Cold s | Peak allocated GiB | Peak reserved GiB |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for item in analysis["resources_by_method_and_spacing"]:
        values = " | ".join(fmt(v) for v in item["medians"].values())
        lines.append(f"| {item['method']} | {item['stride_frames']} | {item['completed']}/{item['expected']} | {values} |")
    lines += ["", "| Recording | Stride | Physical method | Attempt | Outcome | Occupied budget s | Worker attached s | Occupied s | Last logged step on timeout |",
              "|---|---:|---|---|---|---:|---:|---:|---:|"]
    for item in report["attempts"]:
        w = windows[item["window_id"]]
        lines.append(f"| {w['recording']} | {w['stride_frames']} | {item['method']} | {item.get('attempt', '—')} | "
                     f"{item['status']} | {fmt(item.get('budget_seconds'), 0)} | {fmt(item.get('attach_seconds'))} | "
                     f"{fmt(item.get('occupied_seconds'))} | {fmt(item.get('last_logged_step'), 0)} |")
    lines += ["", "The sealed model predictions were scored on CPU using the existing five-view benchmark evaluator. It applies "
              "Umeyama similarity alignment, then rigid point-to-point ICP with a 0.1 m correspondence threshold. Accuracy "
              "and completeness are directed mean nearest-neighbor distances over the registered reference mask. The CPU "
              "scorer verifies the input, reference and prediction hashes before evaluating. The GPU jobs receive RGB, "
              "camera extrinsics and intrinsics as their data packet. Reference surface and mask are available in the CPU scoring pass.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--registration", type=Path, default=REGISTER)
    parser.add_argument("--public", type=Path, help="Publish a completed report here; defaults to the registered input-manifest directory")
    parser.add_argument("--score", action="store_true", help="Score sealed predictions on CPU before writing the report")
    args = parser.parse_args()
    scratch, source = args.scratch.resolve(), args.scratch.resolve() / "inputs"
    input_manifest = source / "manifest.json"
    windows = read(input_manifest)["windows"]
    record = read(args.registration)
    if record["study"] == "tco_matched_spacing_v1":
        from run_tco_spacing_3080 import build_jobs
    elif record["study"] == "tco_matched_spacing_294_v1":
        from run_tco_spacing_294 import build_jobs
    else:
        raise ValueError(f"Unrecognized spacing registration: {record['study']}")
    registered_input = ROOT / record["input_manifest"]
    require(sha(registered_input) == sha(input_manifest), "Local and registered input manifests differ")
    public = args.public or registered_input.parent
    jobs = build_jobs(record, windows)
    by_id = {w["id"]: w for w in windows}
    ledger = {job["id"]: history(job, by_id[job["slug"]], scratch) for job in jobs}
    if args.score:
        require(all(attempts and attempts[-1]["status"] in ("completed", "timeout", "oom", "late", "method_error")
                    for attempts, _ in ledger.values()), "Wait for every GPU job to reach a terminal outcome before scoring")
        launch([task for _, task in ledger.values() if task], scratch, source)
    rows = logical_rows(jobs, ledger, scratch)
    attempts = [dict(item, window_id=job["slug"], method=job["method"])
                for job in jobs for item in (ledger[job["id"]][0] or [dict(status="pending")])]
    report = dict(study=record["study"], raster_hw=record["raster_hw"], registration_sha256=sha(args.registration),
                  input_manifest_sha256=sha(input_manifest), windows=windows,
                  rows=rows, attempts=attempts, analysis=summarize(windows, rows), rental_compute_usd=0)
    pending = any(r["status"] in ("pending", "running_or_unsealed", "completed_unscored") for r in rows)
    output = scratch / "report" if pending else public
    output.mkdir(parents=True, exist_ok=True)
    if pending:
        draft = output / ("results-" + uuid4().hex + ".tmp")
        seal(draft, report)
        draft.replace(output / "results.json")
    else:
        seal(output / "results.json", report)
    document = markdown(report)
    if (output / "paired_spacing_gains.png").is_file():
        document += "\n[Paired spacing gains by recording](paired_spacing_gains.png)\n"
    diagnostic = ROOT / "results/tco_matched_spacing_294_v1/CAMERA_DIAGNOSTIC.md"
    if not pending and diagnostic.is_file() and output.resolve().drive == diagnostic.drive:
        relative = Path(os.path.relpath(diagnostic, output)).as_posix()
        document += f"\n[Post-hoc frozen camera diagnostic]({relative})\n"
    (output / "RESULTS.md").write_text(document, encoding="utf-8")
    print(output / "RESULTS.md", flush=True)


if __name__ == "__main__":
    main()
