"""Trace frozen camera differences across both sealed spacing panels on CPU."""
from pathlib import Path
from statistics import median

import numpy as np

from tco_final_ln_protocol import ROOT, read, seal, sha


RUNS = Path("E:/ResearchData/TCO/runs")
PANELS = {"392x518": ("five_view_spacing_3080_v1", "tco_matched_spacing_v1"),
          "224x294": ("five_view_spacing_3080_294_v1", "tco_matched_spacing_294_v1")}


def projection_error(points, camera, intrinsics, depth):
    height, width = depth.shape[-2:]
    y = np.linspace(0, height - 1, 17, dtype=int)
    x = np.linspace(0, width - 1, 17, dtype=int)
    camera_points = np.einsum("vij,vhwj->vhwi", camera[:, :, :3], points[:, y[:, None], x])
    camera_points += camera[:, None, None, :, 3]
    uvw = np.einsum("vij,vhwj->vhwi", intrinsics, camera_points)
    pixels = np.stack(np.meshgrid(x, y), axis=-1)
    pixel_error = np.linalg.norm(uvw[..., :2] / uvw[..., 2:] - pixels, axis=-1)
    depth_error = np.abs(camera_points[..., 2] / depth[:, y[:, None], x] - 1)
    return dict(sample_count=int(pixel_error.size), max_pixel_error=float(pixel_error.max()),
                max_relative_depth_error=float(depth_error.max()))


def camera_centers(extrinsics):
    return np.linalg.solve(extrinsics[:, :, :3], -extrinsics[:, :, 3:]).squeeze(-1)


def trajectory_error(predicted, supplied):
    source, target = [centers - centers.mean(axis=0) for centers in map(camera_centers, (predicted, supplied))]
    left, singular, right = np.linalg.svd(source.T @ target)
    signs = np.array([1., 1., np.linalg.det(left @ right)])
    rotation = (left * signs) @ right
    scale = (singular @ signs) / (source**2).sum()
    residual = scale * source @ rotation - target
    return float(np.sqrt((residual**2).sum() / (target**2).sum()))


def audit(panel):
    scratch, result_dir = PANELS[panel]
    scratch = RUNS / scratch
    summary_path = ROOT / "results" / result_dir / "results.json"
    summary = read(summary_path)
    rows = {r["window_id"]: r for r in summary["rows"] if r["method"] == "FrozenVGGT"}
    records = {}
    for w in summary["windows"]:
        row = rows[w["id"]]
        model = scratch / "cases" / w["dataset"] / row["job_id"] / "attempt01/model"
        packet = scratch / "inputs" / w["model_path"]
        pred_path, readout_path = model / "prediction.npz", model / "readouts.npz"
        if row["status"] != "completed" or sha(packet) != w["input_file_sha256"] or (
                sha(pred_path) != row["prediction_sha256"] or sha(readout_path) != row["readouts_sha256"]):
            raise ValueError(f"Changed frozen evidence in {panel}: {w['id']}")
        height, width = w["raster"]
        with np.load(packet, allow_pickle=False) as inp, np.load(pred_path, allow_pickle=False) as pred, \
                np.load(readout_path, allow_pickle=False) as readout:
            native_k = pred["intrinsics"].astype(float).reshape(5, 3, 3)
            supplied_k = inp["intrs"].astype(float)
            native_e = pred["extrinsics"].astype(float).reshape(5, -1, 4)[:, :3]
            supplied_e = inp["extrs"].astype(float).reshape(5, -1, 4)[:, :3]
            depth = pred["depth"].astype(float).reshape(5, height, width)
            projection = dict(native=projection_error(pred["canonical"], native_e, native_k, depth),
                              supplied=projection_error(readout["canonical_supplied"], supplied_e, supplied_k,
                                                        depth * row["final_predicted_scale"]["scale"]))
        normalization = np.array([width, height])
        native_f = np.diagonal(native_k, axis1=1, axis2=2)[:, :2] / normalization
        supplied_f = np.diagonal(supplied_k, axis1=1, axis2=2)[:, :2] / normalization
        records[w["id"]] = dict(recording=w["recording"], stride=w["stride_frames"], frames=w["frames"],
                                native_normalized_focal=native_f.tolist(),
                                supplied_normalized_focal=supplied_f.tolist(),
                                predicted_to_supplied_focal=(native_f / supplied_f).tolist(),
                                camera_center_sim3_relative_rms=trajectory_error(native_e, supplied_e),
                                mean_relative_rotation_error_deg=row["mean_relative_rotation_error_deg"],
                                reprojection=projection)
    return dict(results_sha256=sha(summary_path), windows=records)


def write(diagnostics):
    output = ROOT / "results/tco_matched_spacing_294_v1"
    seal(output / "camera_diagnostic.json", diagnostics)
    lines = ["# Post-hoc frozen camera diagnostic", "",
             "Both panels contain the same frame IDs. Focals are normalized by image width and height. "
             "Each entry summarizes 60 view instances per raster across 12 windows. The central frame repeats "
             "across the three spacings within each of the four recordings. The entries are descriptive.", "",
             "| Raster | Median predicted fx / width | Median predicted fy / height | Median supplied fx / width | Median supplied fy / height | Median predicted / supplied focal | Median camera-center residual |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for panel, evidence in diagnostics["panels"].items():
        rows = list(evidence["windows"].values())
        pairs = [np.concatenate([r[k] for r in rows]) for k in ("native_normalized_focal", "supplied_normalized_focal")]
        values = [float(v) for pair in pairs for v in np.median(pair, axis=0)]
        ratio = np.median(np.concatenate([r["predicted_to_supplied_focal"] for r in rows]), axis=0)
        rms = 100 * median(r["camera_center_sim3_relative_rms"] for r in rows)
        lines.append(f"| {panel} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} | {values[3]:.3f} | "
                     f"{ratio[0]:.3f} horizontal, {ratio[1]:.3f} vertical | {rms:.1f}% |")
    full, small = (panel["windows"] for panel in diagnostics["panels"].values())
    full_focal, small_focal = [np.concatenate([panel[key]["native_normalized_focal"] for key in full])
                              for panel in (full, small)]
    change = 100 * (small_focal / full_focal - 1)
    horizontal, vertical = ([float(v) for v in (row.min(), np.median(row), row.max())] for row in change.T)
    full_fov, small_fov = [np.median(np.rad2deg(2 * np.arctan(0.5 / focal)), axis=0)
                           for focal in (full_focal, small_focal)]
    lines += ["", f"Across all {len(change)} matched view instances, normalized horizontal focal fell by a median "
              f"{abs(horizontal[1]):.1f}% ({horizontal[0]:+.1f}% to {horizontal[2]:+.1f}%) and normalized vertical "
              f"focal rose by {vertical[1]:.1f}% ({vertical[0]:+.1f}% to {vertical[2]:+.1f}%). "
              f"The implied median horizontal and vertical fields of view changed from {full_fov[0]:.1f}° and "
              f"{full_fov[1]:.1f}° to {small_fov[0]:.1f}° and {small_fov[1]:.1f}°. The pinned decoder converts "
              "the predicted fields of view using the actual image width and height.", "",
              "The camera-center residual is the root mean square position residual under a best-fit proper "
              "similarity, divided by the root mean square spread of the five supplied camera centers. "
              "This controls for global position, orientation and scale only. The probe measures geometric agreement "
              "with the supplied trajectory on these views.", "", "| Raster | Readout | Sampled points | Maximum reprojection error (px) | Maximum relative axial-depth error |",
              "|---|---|---:|---:|---:|"]
    for panel, evidence in diagnostics["panels"].items():
        for readout in ("native", "supplied"):
            cells = [r["reprojection"][readout] for r in evidence["windows"].values()]
            count = sum(c["sample_count"] for c in cells)
            pixel, depth = (max(c[k] for c in cells) for k in ("max_pixel_error", "max_relative_depth_error"))
            lines.append(f"| {panel} | {readout} | {count} | {pixel:.6f} | {depth:.2g} |")
    lines += ["", "The reprojection check maps a uniform 17 × 17 grid per view from stored 3D points back into "
              "each readout's camera. It verifies consistency of the archived point maps and their own matrices. "
              "The raster also changes the predicted depth and camera trajectory. This diagnostic does not isolate "
              "the causal contribution of focal error to the surface scores.", ""]
    (output / "CAMERA_DIAGNOSTIC.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    panels = {name: audit(name) for name in PANELS}
    left, right = (p["windows"] for p in panels.values())
    if {k: r["frames"] for k, r in left.items()} != {k: r["frames"] for k, r in right.items()}:
        raise ValueError("Panels do not share the same views and ordering")
    write(dict(analysis="post-hoc frozen camera diagnostics", panels=panels))
