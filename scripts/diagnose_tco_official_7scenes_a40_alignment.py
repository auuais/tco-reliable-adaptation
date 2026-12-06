"""Localize pilot error before and after the official alignment without rerunning adaptation."""

import argparse

from score_tco_official_7scenes import DATA_ROOT, file_sha256, np, o3d, upstream_program, write_json
from score_tco_official_7scenes_a40 import INBOX, RESULTS, PILOT_SEQUENCES, ARMS, read


OUTPUT = RESULTS.parent / "tco_official_7scenes_a40_diagnostic_v1" / "pilot_alignment"


def residual(points, truth):
    distances = 1000 * np.linalg.norm(points - truth, axis=1)
    return dict(mean_mm=float(distances.mean()), rms_mm=float(np.sqrt(np.mean(distances**2))),
                median_mm=float(np.median(distances)), p90_mm=float(np.percentile(distances, 90)))


def bidirectional(points, truth, context):
    a, a_median = context["accuracy"](truth, points)
    b, b_median = context["completion"](truth, points)
    return dict(accuracy_mean_mm=1000 * a, accuracy_median_mm=1000 * a_median,
                completeness_mean_mm=1000 * b, completeness_median_mm=1000 * b_median)


def diagnose(row, context):
    seq, arm, steps = row["sequence"], row["arm"], row["steps"]
    ref_file = DATA_ROOT / f"{seq}.npz"
    pred_file = INBOX / "cases" / str(steps) / seq / arm / "attempt01/prediction.npz"
    if (file_sha256(ref_file) != row["ground_truth_sha256"]
            or file_sha256(pred_file) != row["predictions_sha256"]):
        raise ValueError(f"Evidence changed for {seq} {arm}")
    score_path = RESULTS / row["score_file"]
    if file_sha256(score_path) != row["score_sha256"]:
        raise ValueError(f"Score changed for {seq} {arm}")
    score = read(score_path)
    with np.load(pred_file, allow_pickle=False) as packet, np.load(ref_file, allow_pickle=False) as ref:
        pred = packet["pred_pts"]
        truth = ref["pointclouds"]
        mask = ref["valid_mask"]
        if ref["ind"].tolist() != row["frames"]:
            raise ValueError(f"Frame mismatch for {seq} {arm}")

    sim, rotation, translation = context["umeyama"](pred[mask].T, truth[mask].T)
    reg = score["registration"]
    if (not np.isclose(sim, reg["umeyama_scale"], rtol=0, atol=1e-12)
            or not np.allclose(rotation, reg["umeyama_rotation"], rtol=0, atol=1e-12)
            or not np.allclose(translation.ravel(), reg["umeyama_translation"], rtol=0, atol=1e-12)):
        raise ValueError(f"Pinned Umeyama replay differs from scored registration: {seq} {arm}")
    coarse = (sim * np.einsum("nhwj, ij -> nhwi", pred, rotation) + translation.T)[mask]
    gt = truth[mask]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coarse))
    refined = np.asarray(cloud.transform(np.array(reg["icp_transform"])).points)
    before, after = bidirectional(coarse, gt, context), bidirectional(refined, gt, context)
    for key, metric in (("accuracy_mean_mm", "Acc-mean"), ("accuracy_median_mm", "Acc-med"),
                        ("completeness_mean_mm", "Comp-mean"), ("completeness_median_mm", "Comp-med")):
        if not np.isclose(after[key], 1000 * row["metrics"][metric], rtol=0, atol=1e-7):
            raise ValueError(f"Post-ICP distance replay differs from published score: {seq} {arm} {key}")

    single_view_fits, views, start = [], [], 0
    for i, frame in enumerate(row["frames"]):
        observed, target = pred[i][mask[i]], truth[i][mask[i]]
        stop = start + len(target)
        local_scale, local_rotation, local_shift = context["umeyama"](observed.T, target.T)
        local = local_scale * np.einsum("nj, ij -> ni", observed, local_rotation) + local_shift.T
        angle = np.arccos(np.clip((np.trace(local_rotation @ rotation.T) - 1) / 2, -1, 1))
        single_view_fits.append(local)
        views.append(dict(frame=frame, points=len(target),
                          global_similarity=residual(coarse[start:stop], target),
                          global_similarity_then_icp=residual(refined[start:stop], target),
                          separate_similarity=residual(local, target),
                          separate_over_global_scale=float(local_scale / sim),
                          rotation_from_global_degrees=float(np.degrees(angle)),
                          centroid_shift_from_global_mm=float(1000 * np.linalg.norm(
                              local.mean(axis=0) - coarse[start:stop].mean(axis=0)))))
        start = stop
    return dict(sequence=seq, arm=arm, steps=steps, frames=row["frames"],
                prediction_sha256=row["predictions_sha256"], published_score_sha256=row["score_sha256"],
                ground_truth_sha256=row["ground_truth_sha256"],
                global_similarity_scale=sim, before_icp=before, after_icp=after,
                icp_fitness=reg["icp_fitness"], icp_inlier_rmse_mm=1000 * reg["icp_inlier_rmse_m"],
                corresponding_points=dict(global_similarity=residual(coarse, gt),
                                          global_similarity_then_icp=residual(refined, gt),
                                          separate_similarity=residual(np.concatenate(single_view_fits), gt)),
                views=views)


def report(records, posthoc=False):
    title = "# Post-hoc A40 alignment diagnostic for Office seq-06" if posthoc else "# A40 pilot alignment diagnostic"
    selection = ("Office seq-06 was selected after observing the complete 10-update panel because both errors "
                 "had their largest absolute increase on this recording." if posthoc else
                 "These CPU measurements use the eight sealed pilot predictions.")
    lines = [title, "", f"{selection} The GPU model optimized using RGB "
             "and camera priors. Ground-truth depth and points were loaded after prediction export for evaluation. "
             "The before-ICP stage uses the official sequence-wide Umeyama transform and the same reference-valid "
             "pixels as the benchmark. The after-ICP stage reuses each score’s recorded ICP transform and "
             "reproduces both official distance directions.", "",
             "| Recording | Arm | Accuracy before → after ICP, mm | Completeness before → after ICP, mm | "
             "Corresponding-pixel RMS global Sim(3) → global Sim(3)+ICP → separate Sim(3), mm |",
             "|---|---|---:|---:|---:|"]
    for row in records:
        before, after = row["before_icp"], row["after_icp"]
        a, b = [f"{before[key]:.2f} → {after[key]:.2f}" for key in ("accuracy_mean_mm", "completeness_mean_mm")]
        rms = " → ".join(f"{r['rms_mm']:.2f}" for r in row["corresponding_points"].values())
        lines.append(f"| {row['sequence']} | {row['arm']} | {a} | {b} | {rms} |")
    lines.extend(["", "## Where the 10-update gap appears", ""])
    if not posthoc:
        lines.extend(["PackedStorage’s error is already higher after the global similarity fit on both recordings. "
                      "ICP narrows the gap in Office and widens it in Stairs. Independent view fits remove most of "
                      "the PackedStorage increase in corresponding-pixel RMS on both recordings.", ""])
    for sequence in dict.fromkeys(r["sequence"] for r in records):
        standard, packed = (next(r for r in records if r["sequence"] == sequence and r["arm"] == arm)
                            for arm in ("TCO10", "PackedStorage10"))
        a, b = max(zip(standard["views"], packed["views"]),
                   key=lambda pair: pair[1]["global_similarity"]["rms_mm"] - pair[0]["global_similarity"]["rms_mm"])
        global_a, global_b = (row["global_similarity"]["rms_mm"] for row in (a, b))
        local_a, local_b = (row["separate_similarity"]["rms_mm"] for row in (a, b))
        lines.append(f"- {sequence}, frame {a['frame']}. Global RMS rises from {global_a:.2f} to {global_b:.2f} mm. "
                     f"Separate-fit RMS changes from {local_a:.2f} to {local_b:.2f} mm.")
    lines.extend(["", "## Per-view corresponding-pixel residuals", "",
                  "Separate fits use one similarity transform per view and minimize squared point residuals. "
                  "A reduction indicates variation across views that a sequence-wide similarity cannot absorb. "
                  "The separate fits are diagnostic only. Their differences can reflect predicted camera, depth, "
                  "or both. The point maps alone cannot distinguish those sources.", "",
                  "| Recording | Arm | Frame | Valid pixels | Global RMS / median / p90, mm | "
                  "Post-ICP RMS / median / p90, mm | Separate-fit RMS / median / p90, mm | Separate/global scale |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for row in records:
        for view in row["views"]:
            numbers = [" / ".join(f"{view[stage][key]:.2f}" for key in ("rms_mm", "median_mm", "p90_mm"))
                       for stage in ("global_similarity", "global_similarity_then_icp", "separate_similarity")]
            lines.append(f"| {row['sequence']} | {row['arm']} | {view['frame']} | {view['points']} | "
                         f"{' | '.join(numbers)} | {view['separate_over_global_scale']:.3f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--posthoc-office06", action="store_true")
    args = parser.parse_args()
    _, context = upstream_program()
    rows = read(RESULTS / "measurements.json")["measurements"]
    cases = {(row["sequence"], row["arm"]): row for row in rows if row["attempt"] == "attempt01" and "metrics" in row}
    sequences, horizons = (("office/seq-06",), (10,)) if args.posthoc_office06 else (PILOT_SEQUENCES, (10, 40))
    records = [diagnose(cases[seq, f"{method}{steps}"], context) for seq in sequences
               for steps in horizons for method in ARMS]
    output = OUTPUT.with_name("posthoc_office_seq06_alignment") if args.posthoc_office06 else OUTPUT
    write_json(output / "alignment.json", dict(distance_unit="mm", posthoc=args.posthoc_office06, measurements=records))
    markdown = report(records, args.posthoc_office06)
    (output / "alignment.md").write_text(markdown, encoding="utf-8")
    print(markdown.split("## Per-view")[0], flush=True)


if __name__ == "__main__":
    main()
