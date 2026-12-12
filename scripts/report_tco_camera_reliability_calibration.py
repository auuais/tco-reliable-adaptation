"""Publish the paired camera reliability readouts and their source receipts."""

from pathlib import Path
from statistics import mean, median

from score_tco_camera_reliability import CAMERAS, ENDPOINTS, FOCAL_ARMS, receipt_path
from tco_final_ln_protocol import ROOT, read, seal, sha


BASE = "same_supplied_frozen"
PAIRS = {camera: (f"same_{camera}_frozen", "native" if camera == "adapted" else f"same_{camera}_adapted")
         for camera in CAMERAS}
LABELS = {"native": "Native", "525_fx": "525 horizontal", "525_fy": "525 vertical", "525_both": "525 both",
          "554_fx": "554.256 horizontal", "554_fy": "554.256 vertical", "554_both": "554.256 both",
          "vertical_aspect": "Vertical + resize aspect", "high_frozen": "High-raster frozen focal"}
CONTRASTS = ([(BASE, method) for method in FOCAL_ARMS]
             + [("native", method) for method in FOCAL_ARMS[1:]]
             + [("525_both", "554_both"), ("525_both", "vertical_aspect"), ("525_both", "high_frozen")]
             + list(PAIRS.values()))


def errors(row, method):
    return [row["scores"][method][endpoint] for endpoint in ENDPOINTS]


def gains(row, base, method):
    return [100 * (1 - value / original) for original, value in zip(errors(row, base), errors(row, method))]


def compare(rows, base, method):
    changes = [gains(row, base, method) for row in rows]
    raw_base = list(zip(*(errors(row, base) for row in rows)))
    raw_method = list(zip(*(errors(row, method) for row in rows)))
    return dict(base=base, method=method, count=len(rows),
                base_mean_mm=list(map(mean, raw_base)), mean_mm=list(map(mean, raw_method)),
                mean_paired_improvement_percent=list(map(mean, zip(*changes))),
                both_improved=sum(a > 0 and c > 0 for a, c in changes),
                worse_over_5_percent=[sum(column < -5 for column in values) for values in zip(*changes)],
                either_worse_over_5_percent=sum(min(pair) < -5 for pair in changes))


def focal_resolution(rows):
    from math import log

    summary = []
    for row in rows:
        affine = row["high_to_low_pixel_transform"]
        h = row["high_frozen_focal_xy_px"]
        l = row["native_focal_xy_px"]["frozen"]
        ratios = [[h[i][axis] * affine[axis][axis] / l[i][axis] for axis in (0, 1)] for i in range(5)]
        summary.append(dict(window=row["window"]["id"], ratio_per_view=ratios,
                            mean_percent=[mean(100 * (ratio[axis] - 1) for ratio in ratios) for axis in (0, 1)],
                            mean_log_ratio=[mean(log(ratio[axis]) for ratio in ratios) for axis in (0, 1)]))
    return summary


def focal_interactions(rows):
    result = {}
    for nominal in ("525", "554"):
        per_window = {}
        for row in rows:
            native = errors(row, "native")
            fx = errors(row, f"{nominal}_fx")
            fy = errors(row, f"{nominal}_fy")
            both = errors(row, f"{nominal}_both")
            per_window[row["window"]["id"]] = [
                100 * (x + y - b - n) / n for n, x, y, b in zip(native, fx, fy, both)]
        result[nominal] = dict(
            per_window_percentage_points=per_window,
            mean_percentage_points=list(map(mean, zip(*per_window.values()))))
    return result


def low_focal_ratios(rows):
    result = {}
    for source in ("frozen", "adapted"):
        values = [[], []]
        for row in rows:
            focal = row["native_focal_xy_px"][source]
            supplied = row["native_focal_xy_px"]["supplied"]
            for axis in (0, 1):
                values[axis].extend(predicted[axis] / prior[axis] for predicted, prior in zip(focal, supplied))
        result[source] = dict(mean_ratio=list(map(mean, values)),
                              per_view_range=[[min(column), max(column)] for column in values])
    return result


def historical_costs(source, rows):
    attempts = read(source)["attempts"]
    costs = {}
    for row in rows:
        window = row["window"]["id"]
        eligible = [entry for entry in attempts if entry["raster"] == [392, 518]
                    and entry["method"] == "FrozenVGGT" and entry["status"] == "completed"
                    and entry["job_id"].endswith(f"_{window}_FrozenVGGT")]
        if len(eligible) != 1:
            raise ValueError(f"Expected one historical frozen high-raster pass: {window}")
        entry = eligible[0]
        if row["prediction_receipts"]["high_frozen"]["model_receipt_sha256"] != entry["model_receipt_sha256"]:
            raise ValueError(f"Historical timing seal changed: {window}")
        costs[window] = {key: entry[key] for key in ("scene_seconds", "cold_seconds", "occupied_seconds",
                                                    "peak_allocated_bytes", "model_receipt_sha256")}
    return costs


def display(pair, places=2):
    return " / ".join(f"{value:.{places}f}" for value in pair)


def publish(output, scores, tasks, plan, registration, code_hashes):
    previous = ROOT / "results" / "tco_fresh_focal_v1"
    historical_metrics = previous / "factorial_results.json"
    historical_execution = previous / "execution.json"
    low = {row["window"]["id"]: row for row in read(historical_metrics)["rows"]
           if row["window"]["raster"] == [224, 294]}
    rows = []
    for task in tasks:
        path = receipt_path(scores, task)
        saved = read(path)
        if saved["task"] != task:
            raise ValueError(f"Scored task differs: {path}")
        row = saved["result"]
        original = low[row["window"]["id"]]
        if original["mask_sha256"] != row["mask_sha256"]:
            raise ValueError(f"Historical scoring support changed: {path}")
        parity = {}
        for arm, original_arm in (("native", "TCONative"), ("525_both", "TCOFocalOnly"), (BASE, "FrozenSupplied")):
            parity[arm] = [value - original["metrics"][original_arm][endpoint]
                           for value, endpoint in zip(errors(row, arm), ENDPOINTS)]
        row.update(score_receipt_sha256=sha(path), error_difference_from_prior_mm=parity)
        rows.append(row)
    closure = {resolution: read(scores / f"closure_{resolution}.json") for resolution in ("224x294", "392x518")}
    for resolution, audit in closure.items():
        if audit["manifest_sha256"] != plan["sources"][resolution]["input_manifest_sha256"] or len(audit["frames"]) != 60:
            raise ValueError(f"Unexpected raw closure coverage: {resolution}")
    source_hashes = [{(row["window"], row["frame"]): row["raw_sha256"] for row in audit["frames"]}
                     for audit in closure.values()]
    if source_hashes[0] != source_hashes[1]:
        raise ValueError("Raw RGB/depth/pose hashes differ between matched rasters")
    contrasts = [compare(rows, base, method) for base, method in CONTRASTS]
    groups = {}
    for field in ("recording", "stride_frames"):
        groups[field] = {}
        for value in sorted({row["window"][field] for row in rows}):
            subset = [row for row in rows if row["window"][field] == value]
            groups[field][str(value)] = [compare(subset, base, method) for base, method in CONTRASTS]
    costs = historical_costs(historical_execution, rows)
    cost_means = {name: mean(entry[name] for entry in costs.values())
                  for name in ("scene_seconds", "cold_seconds", "occupied_seconds")}
    cpu_medians = {name: median(median(row["cpu_output_side_latency_ms"][name]) for row in rows)
                   for name in ("native", "vertical_aspect", "high_frozen")}
    resolutions = focal_resolution(rows)
    gate = {}
    for arm in ("vertical_aspect", "high_frozen"):
        method_mean = list(map(mean, zip(*(errors(row, arm) for row in rows))))
        native_mean = list(map(mean, zip(*(errors(row, "native") for row in rows))))
        base_mean = list(map(mean, zip(*(errors(row, BASE) for row in rows))))
        supplied_mean = list(map(mean, zip(*(errors(row, "525_both") for row in rows))))
        gate[arm] = dict(improves_both_mean_errors_vs_native=all(x < y for x, y in zip(method_mean, native_mean)),
                         improves_both_mean_errors_vs_frozen_supplied=all(x < y for x, y in zip(method_mean, base_mean)),
                         within_5_percent_mean_error_on_both_vs_supplied_focal=all(
                             x <= 1.05 * y for x, y in zip(method_mean, supplied_mean)))
    scope = dict(geometry="Fixed original 525 px-based registered depth reference, mask, seed and evaluator for all rows.",
                 alignment="Each point cloud undergoes original Umeyama similarity and 0.1 m rigid ICP.",
                 camera_sets=dict(supplied="Metric supplied W2C and complete 525-derived K.",
                                  frozen="Frozen native W2C and native K; frozen trajectory/model units.",
                                  adapted="Adapted native W2C and native K; adapted trajectory/model units."),
                 depth_scale="For each target camera and each depth source, median target/native camera-center "
                             "baseline ratio over finite pairs longer than 1e-6 in their respective units. "
                             "Scale places depth in the target trajectory units before reconstruction.",
                 output_side_latency="Warm cached K manipulation and one CPU five-view FP32 unprojection, "
                                     "11 timed repeats per window; excludes disk reads, evaluator and all neural forwards. "
                                     "This CPU evidence was collected while other local study jobs could be active.",
                 historical_extra_pass="Observed fresh full-raster local frozen timings use Lanczos packets. "
                                       "Scene time is a warm-path proxy; cold/occupied time represents standalone cost.",
                 focal_interaction="The paired gain of the both-axis change, minus the sum of horizontal-only "
                                   "and vertical-only paired gains, all relative to the same native error.",
                 visibility="Office and Stairs center GT-valid pixels, with no alignment of axial residuals. "
                            "Support requires positive in-raster nearest projected neighbor with valid GT depth "
                            "within max(0.05 m, 0.03 projected depth).")
    result = dict(registration_sha256=registration, source_plan=plan["sources"],
                  source_registration_sha256=plan["registration_sha256"],
                  source_prediction_seal_sha256=plan["prediction_seal_sha256"],
                  historical_metrics_sha256=sha(historical_metrics), historical_execution_sha256=sha(historical_execution),
                  calibration_source_sha256={name: sha(ROOT / name) for name in (
                      "third_party/TCO/datasets/sevenscenes.py", "third_party/TCO/datasets/utils/cropping.py",
                      "scripts/prepare_tco_official_7scenes.py", "scripts/prepare_tco_matched_spacing.py")},
                  code_sha256=dict(code_hashes, report=sha(Path(__file__))), definitions=scope,
                  rows=rows, contrasts=contrasts, by_group=groups, advancement_gate=gate, closure=closure,
                  focal_interactions=focal_interactions(rows),
                  low_focal_ratios=low_focal_ratios(rows),
                  focal_resolution=resolutions, historical_extra_pass=costs, historical_extra_pass_mean_seconds=cost_means,
                  cpu_output_side_panel_median_ms=cpu_medians, new_model_forwards=0, rental_compute_usd=0)
    seal(output / "readouts.json", result)
    write_report(output / "README.md", result)


def write_report(path, result):
    rows, scope = result["rows"], result["definitions"]
    lines = ["# 7-Scenes calibration and cached camera readouts", "",
             f"All {len(rows)} fresh low-raster windows completed. Accuracy and completeness are "
             "given in that order throughout. The replay ran zero additional neural forwards.", "",
             "## Reference and camera closure", ""]
    for panel, audit in result["closure"].items():
        records = audit["frames"]
        focal = audit["hypotheses_transformed_k"]
        released = audit["released_loader_mapping_comparison"]
        lines.append(f"- **{panel}** verified {len(records)} raw RGB/depth/pose triplets and their packet hashes. "
                     f"Maximum valid-pixel reprojection residual {max(f['max_reprojection_error_px'] for f in records):.6f} px. "
                     f"Independent axis scaling gives {display([focal['525'][0][0], focal['525'][1][1]], 3)} px "
                     f"for 525 and {display([focal['554.256'][0][0], focal['554.256'][1][1]], 3)} px for the upstream "
                     f"loader's nominal 554.256 native px. Its uniform max-scale convention increases horizontal "
                     f"focal by {released['released_fx_excess_vs_axis_percent']:.2f}% and shifts the horizontal "
                     f"principal point by {released['released_cx_shift_vs_axis_pixels']:.2f} px relative to axis-aware 554.256.")
    max_parity = max(abs(value) for row in rows for pair in row["error_difference_from_prior_mm"].values() for value in pair)
    lines.extend(["", "The two focal hypotheses share the original 525-based registered depth and metric world "
                  "reference. The closure verifies resize and projection conventions. Physical RGB focal calibration "
                  "remains unresolved. The common scoring yardstick favors interpretations relative to its own "
                  "calibration assumptions.",
                  f"The maximum absolute difference from the historical low-raster native, focal-only and "
                  f"frozen/supplied errors is {max_parity:.6f} mm.",
                  "", "## Focal-only placement on adapted depth", "",
                  "Both native extrinsics and the decoder principal point remain identical across focal readouts. "
                  "Positive paired gain means lower error. The mean absolute errors and the mean of the paired "
                  "percentage gains answer different questions.",
                  "", "| Readout | Mean error (mm) | Gain vs frozen/supplied (%) | Gain vs adapted native (%) | Both improve vs frozen/supplied | Either >5% worse |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    by_pair = {(row["base"], row["method"]): row for row in result["contrasts"]}
    for arm in FOCAL_ARMS:
        baseline = by_pair[BASE, arm]
        native = by_pair.get(("native", arm))
        lines.append(f"| {LABELS[arm]} | {display(baseline['mean_mm'])} | "
                     f"{display(baseline['mean_paired_improvement_percent'])} | "
                     f"{display(native['mean_paired_improvement_percent']) if native else '—'} | "
                     f"{baseline['both_improved']}/{len(rows)} | {baseline['either_worse_over_5_percent']}/{len(rows)} |")
    inter_525 = display(result["focal_interactions"]["525"]["mean_percentage_points"])
    inter_554 = display(result["focal_interactions"]["554"]["mean_percentage_points"])
    lines.extend(["", "The frozen/supplied mean reference errors are "
                  + display(by_pair[BASE, "native"]["base_mean_mm"]) + " mm.",
                  "Native low-raster focal divided by supplied focal averaged "
                  + display(result["low_focal_ratios"]["frozen"]["mean_ratio"], 3) + " for frozen and "
                  + display(result["low_focal_ratios"]["adapted"]["mean_ratio"], 3) + " for adapted.",
                  f"Subtracting the sum of the single-axis gains from the both-axis gain yielded "
                  f"{inter_525} percentage points for the 525 hypothesis and {inter_554} points for 554.256. "
                  "These interactions use the native error as the common denominator.", "",
                  "| Readout | Improves both mean errors vs native | Improves both vs frozen/supplied | Within 5% on both vs 525 both |",
                  "| --- | --- | --- | --- |"])
    for arm, checks in result["advancement_gate"].items():
        keys = ("improves_both_mean_errors_vs_native", "improves_both_mean_errors_vs_frozen_supplied",
                "within_5_percent_mean_error_on_both_vs_supplied_focal")
        lines.append(f"| {LABELS[arm]} | " + " | ".join("Yes" if checks[key] else "No" for key in keys) + " |")
    means = [mean(row["mean_percent"][axis] for row in result["focal_resolution"]) for axis in (0, 1)]
    lines.extend(["", "With square source pixels, the vertical/aspect readout sets "
                  "`fx = fy × (294/640) / (224/480) = 0.984375 × fy` and leaves the adapted vertical focal intact. "
                  "The higher-resolution readout transports frozen focal by `294/518` horizontally and "
                  "`224/392` vertically, the scale factors from the exact half-pixel map into 224 × 294. "
                  f"Compared with the low-raster frozen focal, its mean paired horizontal / vertical change is "
                  f"{display(means)}%. All 12 historical high frozen outputs exist. Historical high adapted coverage "
                  f"is {sum(row['high_adapted_focal_xy_px'] is not None for row in rows)}/12. "
                  "The transported readout combines the high frozen focal with low adapted depth and poses.",
                  "", "## Same-camera depth comparison", "", scope["depth_scale"], scope["alignment"], "",
                  "| Target rig and units | Frozen error (mm) | Adapted error (mm) | Paired gain (%) | Both improve | Either >5% worse |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for key, description in scope["camera_sets"].items():
        score = by_pair[PAIRS[key]]
        lines.append(f"| {description} | {display(score['base_mean_mm'])} | {display(score['mean_mm'])} | "
                     f"{display(score['mean_paired_improvement_percent'])} | {score['both_improved']}/{len(rows)} | "
                     f"{score['either_worse_over_5_percent']}/{len(rows)} |")
    lines.extend(["", "## Cost of obtaining the focal", "", scope["output_side_latency"], "",
                  "| Readout | Median window CPU latency (ms) | Extra neural pass at deployment |",
                  "| --- | ---: | --- |"])
    costs = result["historical_extra_pass_mean_seconds"]
    for key, value in result["cpu_output_side_panel_median_ms"].items():
        extra = ("None" if key != "high_frozen" else
                 f"{costs['scene_seconds']:.2f} s mean scene, {costs['cold_seconds']:.2f} s cold, "
                 f"{costs['occupied_seconds']:.2f} s occupied on the local RTX 3080")
        lines.append(f"| {LABELS[key]} | {value:.3f} | {extra} |")
    lines.extend(["", scope["historical_extra_pass"], "",
                  "## Office and Stairs visibility", "", scope["visibility"], "",
                  "| Window | Supported (%) | Frozen / adapted median error with zero neighbors (mm) | Frozen / adapted median error with ≥1 neighbor (mm) | 525 both completeness gain (%) | Same supplied cameras completeness gain (%) |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in rows:
        if row["visibility"] is None:
            continue
        strata = row["visibility"]["strata"]
        unsupported, supported = (strata[key] for key in ("no_supported_neighbor", "any_supported_neighbor"))
        a, b = [[item["median_abs_axial_error_mm"][depth] for depth in ("frozen", "adapted")]
                for item in (unsupported, supported)]
        lines.append(f"| {row['window']['id']} | {100 * supported['fraction']:.1f} | "
                     f"{display(a) if None not in a else '—'} | "
                     f"{display(b) if None not in b else '—'} | "
                     f"{gains(row, BASE, '525_both')[1]:.2f} | {gains(row, *PAIRS['supplied'])[1]:.2f} |")
    lines.extend(["", "These descriptive residuals combine axial depth and pose-derived scale. Neighbor support "
                 "is an association observed under the fixed reference geometry.", "",
                  "## Per-window focal results", "",
                  "Absolute accuracy / completeness errors are in mm. Room and stride summaries, every paired "
                  "contrast and endpoint-level harm count are in [readouts.json](readouts.json).", "",
                  "| Window | Frozen/supplied | " + " | ".join(LABELS[arm] for arm in FOCAL_ARMS) + " |",
                  "| --- | " + " | ".join("---:" for _ in range(len(FOCAL_ARMS) + 1)) + " |"])
    for row in rows:
        lines.append(f"| {row['window']['id']} | " + " | ".join(
            display(errors(row, arm)) for arm in (BASE, *FOCAL_ARMS)) + " |")
    lines.extend(["", "## Per-window same-camera results", "",
                  "These are paired adapted-over-frozen percent gains. Both depth sources use the stated cameras.",
                  "", "| Window | Supplied cameras | Frozen native cameras | Adapted native cameras |",
                  "| --- | ---: | ---: | ---: |"])
    for row in rows:
        lines.append(f"| {row['window']['id']} | " + " | ".join(
            display(gains(row, *PAIRS[camera])) for camera in CAMERAS) + " |")
    lines.extend(["", "[Study registration](../../../docs/TCO_CAMERA_RELIABILITY.md) · "
                  "[Historical fresh-panel evidence](../../tco_fresh_focal_v1/README.md)"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
