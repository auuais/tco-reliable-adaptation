"""Recombine sealed native camera and depth operands on the original reference support."""

import argparse

from score_tco_official_7scenes import DATA_ROOT, file_sha256, np, score, upstream_program, write_json
from score_tco_official_7scenes_a40 import PILOT_SEQUENCES, RESULTS as BENCHMARK, read
from score_tco_official_7scenes_a40_diagnostic import INBOX, INSTRUMENTED_ENDPOINTS, POSTHOC_SEQUENCE, RESULTS


BASE, PACKED = INSTRUMENTED_ENDPOINTS


def unproject(depth, extrinsics, intrinsics):
    """Mirror the native axial-depth unprojection in FP32 on CPU."""
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    views, height, width = depth.shape
    if extrinsics.shape not in ((views, 3, 4), (views, 4, 4)) or intrinsics.shape != (views, 3, 3):
        raise ValueError("Camera and depth views differ")
    if not all(v.dtype == np.float32 and np.isfinite(v).all() for v in (depth, extrinsics, intrinsics)):
        raise ValueError("Expected finite native FP32 unprojection operands")
    u, v = np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)[:, None]
    fx, fy = intrinsics[:, 0, 0, None, None], intrinsics[:, 1, 1, None, None]
    cx, cy = intrinsics[:, 0, 2, None, None], intrinsics[:, 1, 2, None, None]
    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    cam = np.stack((x, y, depth), axis=-1).reshape(views, height * width, 3)
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3:4]
    inverse_shift = -(rotation.transpose(0, 2, 1) @ translation).transpose(0, 2, 1)
    return (cam @ rotation + inverse_shift).reshape(views, height, width, 3)


def native_operands(row, program, truth, mask):
    directory = INBOX / "cases/10" / row["sequence"] / row["arm"] / "attempt01"
    array_file = directory / "camera_depth.npz"
    pred_file = directory / "prediction.npz"
    for path, key in ((array_file, "camera_depth_sha256"), (pred_file, "predictions_sha256"),
                      (RESULTS / row["score_file"], "score_sha256")):
        if file_sha256(path) != row[key]:
            raise ValueError(f"Operand or score bytes changed: {path}")
    with np.load(array_file, allow_pickle=False) as arrays, np.load(pred_file, allow_pickle=False) as saved:
        depth = arrays["final_depth"][0]
        extrinsics = arrays["final_extrinsics"][0]
        intrinsics = arrays["final_intrinsics"][0]
        pred = saved["pred_pts"]
        replay = unproject(depth, extrinsics, intrinsics)
    if replay.shape != pred.shape or not np.allclose(replay, pred, rtol=3e-6, atol=3e-6):
        raise ValueError(f"Native point-map roundtrip failed: {directory}")
    delta = np.linalg.norm(replay - pred, axis=-1)
    replay_metrics, _ = score(replay, truth, mask, row["frames"], program)
    differences = {key: 1000 * (replay_metrics[key] - row["metrics"][key]) for key in ("Acc-mean", "Comp-mean")}
    return (depth, extrinsics, intrinsics), dict(max_native_coordinate_abs=float(np.abs(replay - pred).max()),
        max_point_difference_on_support=float(delta[mask].max()), replay_minus_native_mean_errors_mm=differences)


def camera_rig(extrinsics):
    rotation = extrinsics[:, :3, :3].astype(np.float64)
    t = extrinsics[:, :3, 3].astype(np.float64)
    centers = -(rotation.transpose(0, 2, 1) @ t[..., None])[..., 0]
    a, b = np.triu_indices(len(centers), 1)
    pair_distances = np.linalg.norm(centers[a] - centers[b], axis=1)
    return rotation, centers, a, b, pair_distances, float(np.sqrt(np.mean(pair_distances**2)))


def gauge(operands):
    depth, extrinsics, _ = operands
    *_, rms = camera_rig(extrinsics)
    positive = depth[depth > 0]
    if not len(positive) or not np.isfinite(rms):
        raise ValueError("Cannot define a gauge from nonfinite cameras or missing positive depth")
    median_depth = float(np.median(positive))
    return dict(rms_camera_span=rms, median_positive_axial_depth=median_depth,
                span_over_median_depth=rms / median_depth, tiny_baseline=rms / median_depth < 1e-4)


def against_priors(operands, priors, frames):
    _, extrinsics, intrinsics = operands
    prior_ext, prior_intr = priors
    r, center, left, right, distance, span = camera_rig(extrinsics)
    p, pc, _, _, prior_distance, prior_span = camera_rig(prior_ext)
    tiny_prediction = gauge(operands)["tiny_baseline"]
    focal = 100 * (intrinsics[:, [0, 1], [0, 1]] / prior_intr[:, [0, 1], [0, 1]] - 1)
    values = []
    for k, (i, j) in enumerate(zip(left, right)):
        measured_rotation = r[j] @ r[i].T
        supplied_rotation = p[j] @ p[i].T
        theta = float(np.degrees(np.arccos(np.clip((np.trace(measured_rotation @ supplied_rotation.T) - 1) / 2, -1, 1))))
        unstable = (tiny_prediction or prior_span < 0.05 or prior_distance[k] < 0.02
                    or prior_distance[k] < 0.10 * prior_span or distance[k] < 0.10 * span)
        direction, length_ratio = None, None
        if not unstable:
            direct = r[i] @ (center[j] - center[i]) / distance[k]
            reference = p[i] @ (pc[j] - pc[i]) / prior_distance[k]
            direction = float(np.degrees(np.arccos(np.clip(direct @ reference, -1, 1))))
            length_ratio = float((distance[k] / span) / (prior_distance[k] / prior_span))
        values.append(dict(frames=[frames[i], frames[j]], relative_rotation_error_deg=theta,
                           translation_direction_error_deg=direction, normalized_baseline_ratio=length_ratio,
                           prior_baseline_m=float(prior_distance[k]), predicted_baseline=float(distance[k]),
                           translation_ill_conditioned=bool(unstable)))
    usable = [row for row in values if not row["translation_ill_conditioned"]]
    return dict(prior_rms_baseline_m=prior_span, predicted_rms_baseline=span,
                prior_near_pure_rotation=prior_span < 0.05, predicted_tiny_baseline=tiny_prediction,
                translation_pairs_used=len(usable),
                translation_pairs_excluded=len(values) - len(usable),
                mean_relative_rotation_error_deg=float(np.mean([row["relative_rotation_error_deg"] for row in values])),
                median_translation_direction_error_deg=(float(np.median([row["translation_direction_error_deg"]
                                                                         for row in usable])) if usable else None),
                normalized_baseline_ratio_range=([min(ratios), max(ratios)] if (ratios := [
                    row["normalized_baseline_ratio"] for row in usable]) else None),
                mean_absolute_focal_error_pct=float(np.mean(np.abs(focal))),
                focal_error_pct_by_view=[dict(frame=frame, fx_pct=float(x), fy_pct=float(y))
                                         for frame, (x, y) in zip(frames, focal)], pairs=values)


def dominant(change):
    camera = (change["camera_effect_fp32_depth_mm"], change["camera_effect_packed_depth_mm"])
    depth = (change["depth_effect_fp32_cameras_mm"], change["depth_effect_packed_cameras_mm"])
    numerical = change["native_roundtrip_score_drift_mm"]
    for label, candidate, other in (("camera", camera, depth), ("depth", depth, camera)):
        if candidate[0] * candidate[1] > 0 and min(map(abs, candidate)) > max(numerical, *map(abs, other)):
            return label
    return "ambiguous"


def compare(seq, rows, benchmark_rows, program):
    ref_path = DATA_ROOT / f"{seq}.npz"
    gt_sha = file_sha256(ref_path)
    if any(row["ground_truth_sha256"] != gt_sha for row in rows):
        raise ValueError(f"Changed official reference: {seq}")
    with np.load(ref_path, allow_pickle=False) as ref:
        frames = ref["ind"].tolist()
        if any(r["frames"] != frames for r in rows):
            raise ValueError(f"Crossed native operand frame order: {seq}")
        truth, mask = ref["pointclouds"], ref["valid_mask"]
    (base, base_check), (packed, packed_check) = [native_operands(r, program, truth, mask) for r in rows]
    model_path = DATA_ROOT.parent / "model" / f"{seq}.npz"
    model_sha = file_sha256(model_path)
    if any(row["input_file_sha256"] != model_sha for row in rows):
        raise ValueError(f"Supplied priors differ from sealed model input: {seq}")
    with np.load(model_path, allow_pickle=False) as model:
        if model["ind"].tolist() != frames:
            raise ValueError(f"Supplied priors differ in view order: {seq}")
        priors = model["extrs"], model["intrs"]
    prior_agreement = {key: against_priors(operands, priors, frames)
                       for key, operands in (("fp32", base), ("packed", packed))}
    base_gauge, packed_gauge = gauge(base), gauge(packed)
    spans = base_gauge["rms_camera_span"], packed_gauge["rms_camera_span"]
    scale = spans[0] / spans[1] if min(spans) > 0 else None
    unstable = (scale is None or not 0.1 <= scale <= 10
                or base_gauge["tiny_baseline"] or packed_gauge["tiny_baseline"])
    modes = {}
    for mode, base_over_packed in (("naive", 1.0), ("rig_span_matched", scale)):
        if base_over_packed is None:
            continue
        effects = {}
        for label, donor, recipient, scale_factor in (
            ("fp32_cameras_packed_depth", packed, base, base_over_packed),
            ("packed_cameras_fp32_depth", base, packed, 1 / base_over_packed),
        ):
            points = unproject(donor[0] * np.float32(scale_factor), *recipient[1:])
            metrics, _ = score(points, truth, mask, frames, program)
            effects[label] = metrics
        contrasts = {}
        for metric in ("Acc-mean", "Comp-mean"):
            a, d = [1000 * r["metrics"][metric] for r in rows]
            b = 1000 * effects["packed_cameras_fp32_depth"][metric]
            c = 1000 * effects["fp32_cameras_packed_depth"][metric]
            numerical = max(abs(r["replay_minus_native_mean_errors_mm"][metric]) for r in (base_check, packed_check))
            change = dict(camera_effect_fp32_depth_mm=b-a, camera_effect_packed_depth_mm=d-c,
                          depth_effect_fp32_cameras_mm=c-a, depth_effect_packed_cameras_mm=d-b,
                          camera_depth_interaction_mm=(d-c)-(b-a), native_roundtrip_score_drift_mm=numerical)
            contrasts[metric] = dict(change, larger_consistent_effect=dominant(change))
        modes[mode] = dict(swapped_scores=effects, contrasts=contrasts)
    attribution = {}
    benchmark_reproduction = {}
    for metric in ("Acc-mean", "Comp-mean"):
        directions = {m["contrasts"][metric]["larger_consistent_effect"] for m in modes.values()}
        attribution[metric] = next(iter(directions)) if len(directions) == 1 and not unstable else "ambiguous"
        a, b = (1000 * r["metrics"][metric] for r in benchmark_rows)
        c, d = (1000 * r["metrics"][metric] for r in rows)
        benchmark_reproduction[metric] = dict(benchmark_packed_minus_tco_mm=b-a,
            instrumented_packed_minus_fp32_mm=d-c, same_direction=(b-a)*(d-c) > 0)
    return dict(sequence=seq, frames=frames, ground_truth_sha256=gt_sha, support=int(mask.sum()),
                operand_hashes={r["arm"]: r["camera_depth_sha256"] for r in rows},
                native_scores={"fp32": rows[0]["metrics"], "packed": rows[1]["metrics"]},
                native_roundtrips={"fp32": base_check, "packed": packed_check}, modes=modes,
                native_rig_gauge={"fp32": base_gauge, "packed": packed_gauge, "unstable": unstable,
                                  "fp32_over_packed_camera_span": scale}, attribution=attribution,
                supplied_prior_agreement=prior_agreement, model_packet_sha256=model_sha,
                shared_benchmark_comparison=benchmark_reproduction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--posthoc-office06", action="store_true")
    args = parser.parse_args()
    summary = read(RESULTS / "summary.json")
    scores = {(r["sequence"], r["arm"]): r for r in summary["measurements"] if "metrics" in r}
    benchmark = {(r["sequence"], r["arm"]): r for r in read(BENCHMARK / "measurements.json")["measurements"]
                 if r["attempt"] == "attempt01" and r["steps"] == 10 and "metrics" in r}
    program = upstream_program()
    sequences = (POSTHOC_SEQUENCE,) if args.posthoc_office06 else PILOT_SEQUENCES
    results = [compare(seq, [scores[seq, BASE], scores[seq, PACKED]],
                       [benchmark[seq, "TCO10"], benchmark[seq, "PackedStorage10"]], program) for seq in sequences]
    out = RESULTS / ("posthoc_office_seq06_camera_depth_swaps" if args.posthoc_office06 else "camera_depth_swaps")
    write_json(out / "swaps.json", dict(distance_unit="m", posthoc=args.posthoc_office06, comparisons=results))
    title = "# Post-hoc Office seq-06 camera and depth swaps" if args.posthoc_office06 else "# Camera and depth swap diagnostic"
    lines = [title, "",
             "Each native camera and axial depth pair roundtrips to its sealed point map before swapping. "
             "The offline hybrids combine operands from the instrumented 10-update endpoints. Every row uses "
             "the same reference-valid pixels and official alignment. Model confidence does not gate support. "
             "The rig-span match multiplies borrowed depth by the recipient’s RMS pairwise camera-center "
             "separation divided by the donor’s. This uses predicted cameras and depth only. Keeping each arm’s "
             "own depth and cameras has a unit multiplier and leaves its reprojection unchanged.", "",
             "| Recording | Swap convention | Camera operands | Depth operands | Accuracy, mm | Completeness, mm |",
             "|---|---|---|---|---:|---:|"]
    if args.posthoc_office06:
        lines[2:2] = ["Office seq-06 was selected after observing the full 10-update panel.", ""]
    for row in results:
        scores = [("Native", label, label, row["native_scores"][key])
                  for key, label in (("fp32", "FP32/native"), ("packed", "Packed"))]
        for mode, values in row["modes"].items():
            label = "Rig-span matched" if mode == "rig_span_matched" else "Naive"
            scores.extend(((label, "FP32/native", "Packed", values["swapped_scores"]["fp32_cameras_packed_depth"]),
                           (label, "Packed", "FP32/native", values["swapped_scores"]["packed_cameras_fp32_depth"])))
        for label, cams, depth, metrics in scores:
            lines.append(f"| {row['sequence']} | {label} | {cams} | {depth} | {1000 * metrics['Acc-mean']:.2f} | "
                         f"{1000 * metrics['Comp-mean']:.2f} |")
    lines.extend(["", "## Predicted camera gauges", "",
                  "Spans are in each model’s predicted world units. A span smaller than 0.01% of median positive "
                  "depth or a cross-rig multiplier outside 0.1× to 10× is flagged unstable.", "",
                  "| Recording | FP32/native span | Packed span | FP32 span / packed span | Unstable |",
                  "|---|---:|---:|---:|:---:|"])
    for row in results:
        g = row["native_rig_gauge"]
        ratio = "—" if g["fp32_over_packed_camera_span"] is None else f"{g['fp32_over_packed_camera_span']:.4f}×"
        lines.append(f"| {row['sequence']} | {g['fp32']['rms_camera_span']:.6f} | "
                     f"{g['packed']['rms_camera_span']:.6f} | {ratio} | "
                     f"{'Yes' if g['unstable'] else 'No'} |")
    lines.extend(["", "## Conditional error changes", "",
                  "Each change replaces FP32/native operands with PackedStorage operands while the other set of "
                  "operands stays fixed. All changes are in millimetres. Large interactions or effects that change "
                  "direction across settings leave attribution ambiguous.", "",
                  "| Recording | Swap convention | Error | Camera with FP32 depth | Camera with packed depth | "
                  "Depth with FP32 cameras | Depth with packed cameras | Interaction | Native replay drift |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"])
    for row in results:
        for mode, values in row["modes"].items():
            convention = "Rig-span matched" if mode == "rig_span_matched" else "Naive"
            for metric, label in (("Acc-mean", "Accuracy"), ("Comp-mean", "Completeness")):
                change = values["contrasts"][metric]
                fields = ("camera_effect_fp32_depth_mm", "camera_effect_packed_depth_mm", "depth_effect_fp32_cameras_mm",
                          "depth_effect_packed_cameras_mm", "camera_depth_interaction_mm")
                changes = " | ".join(f"{change[k]:+.3f}" for k in fields)
                lines.append(f"| {row['sequence']} | {convention} | {label} | {changes} | "
                             f"{change['native_roundtrip_score_drift_mm']:.4f} |")
    lines.extend(["", "A factor is identified only when its conditional effects agree in sign, both are larger "
                  "than the other factor’s effects and numerical replay drift, and the result persists across the "
                  "two swap conventions with a stable rig span.", ""])
    for row in results:
        lines.append(f"- {row['sequence']}. Accuracy {row['attribution']['Acc-mean']}, "
                     f"completeness {row['attribution']['Comp-mean']}.")
    lines.extend(["", "## Instrumented endpoints and the original benchmark", "",
                  "These direction checks compare independent runs. The FP32/native instrumented endpoint also "
                  "uses direct restoration. A mechanism inferred from a captured pair applies first to that pair. "
                  "A reversal against the original benchmark leaves the mechanism of its gap unresolved.", "",
                  "| Recording | Error | Original packed minus TCO, mm | Instrumented packed minus FP32/native, mm | Same direction |",
                  "|---|---|---:|---:|:---:|"])
    for row in results:
        for metric, label in (("Acc-mean", "Accuracy"), ("Comp-mean", "Completeness")):
            check = row["shared_benchmark_comparison"][metric]
            lines.append(f"| {row['sequence']} | {label} | {check['benchmark_packed_minus_tco_mm']:+.2f} | "
                         f"{check['instrumented_packed_minus_fp32_mm']:+.2f} | {'Yes' if check['same_direction'] else 'No'} |")
    lines.extend(["", "## Predicted cameras relative to supplied priors", "",
                  "Rotation uses relative pose for every view pair. Translation direction compares camera "
                  "baselines in the first view’s coordinates. Baseline ratios divide each rig’s pairwise length "
                  "by its own RMS span before comparison. Translation summaries omit pairs with supplied "
                  "separation below 2 cm or with either separation below 10% of its rig’s RMS span. "
                  "A prior RMS span below 5 cm or a collapsed predicted rig suppresses translation summaries. "
                  "Focal error averages "
                  "absolute percent differences for both axes over all views.", "",
                  "| Recording | Predicted arm | Prior RMS baseline, m | Mean relative rotation, ° | "
                  "Median direction, ° | Normalized baseline ratio range | Mean absolute focal error | "
                  "Translation pairs omitted |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for row in results:
        for arm, label in (("fp32", "FP32/native"), ("packed", "Packed")):
            priors = row["supplied_prior_agreement"][arm]
            heading = priors["median_translation_direction_error_deg"]
            direction = "—" if heading is None else f"{heading:.2f}"
            span = priors["normalized_baseline_ratio_range"]
            typical = "—" if span is None else f"{span[0]:.2f}–{span[1]:.2f}×"
            marker = " (near-pure rotation)" if priors["prior_near_pure_rotation"] else ""
            lines.append(f"| {row['sequence']} | {label} | {priors['prior_rms_baseline_m']:.3f}{marker} | "
                         f"{priors['mean_relative_rotation_error_deg']:.2f} | {direction} | {typical} | "
                         f"{priors['mean_absolute_focal_error_pct']:.2f}% | {priors['translation_pairs_excluded']} |")
    (out / "swaps.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
