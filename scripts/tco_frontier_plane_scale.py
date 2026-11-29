"""Estimate one depth multiplier from overlap of five predicted point maps.

The public recipe is manifests/tco_frontier_plane_scale_v1.json. Only the
synthetic qualification program below has access to known scene geometry.
"""
import argparse
from itertools import combinations
import json
from time import perf_counter

import numpy as np


SCALES = np.linspace(0.85, 1.15, 41)
IDENTITY = 20
CYCLE = {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)}


def _plane_rows(points, grid, rotations, translations, centres, intrinsics, i, j):
    """Return columns b and d for the normalized signed residual b + a*d."""
    source = points[i][grid].astype(np.float64)
    finite = np.isfinite(source).all(axis=1)
    source = source[finite]
    source = source[(source @ rotations[i, 2] + translations[i, 2]) > 0]
    target_camera = source @ rotations[j].T + translations[j]
    front = target_camera[:, 2] > 0
    source, target_camera = source[front], target_camera[front]
    uvz = target_camera @ intrinsics[j].T
    uv = uvz[:, :2] / uvz[:, 2:3]
    height, width = points.shape[1:3]
    # Range-test before casting even very large projected coordinates to int.
    inside = ((uv >= 2.5) & (uv < [width - 3.5, height - 3.5])).all(axis=1)
    x, y = np.floor(uv[inside] + 0.5).astype(np.int64).T
    source, projected_z = source[inside], target_camera[inside, 2]
    plane = points[j]
    centre = plane[y, x].astype(np.float64)
    neighbours = np.stack([plane[y, x - 2], plane[y, x + 2],
                           plane[y - 2, x], plane[y + 2, x]], axis=1).astype(np.float64)
    valid = np.isfinite(centre).all(axis=1) & np.isfinite(neighbours).all(axis=(1, 2))
    source, centre, neighbours, projected_z = (v[valid] for v in (source, centre, neighbours, projected_z))
    depth = centre @ rotations[j, 2] + translations[j, 2]
    neighbour_depth = neighbours @ rotations[j, 2] + translations[j, 2]
    valid = ((depth > 0) & (neighbour_depth.min(axis=1) > 0)
             & (np.ptp(neighbour_depth, axis=1) <= 0.05 * depth)
             & (np.abs(projected_z - depth) <= 0.12 * depth))
    source, centre, neighbours, depth = (v[valid] for v in (source, centre, neighbours, depth))
    normal = np.cross(neighbours[:, 1] - neighbours[:, 0], neighbours[:, 3] - neighbours[:, 2])
    lengths = np.linalg.norm(normal, axis=1)
    usable = lengths > 0
    normal = normal[usable] / lengths[usable, None]
    source, centre, depth = (v[usable] for v in (source, centre, depth))
    baseline = centres[i] - centres[j]
    intercept = (normal @ baseline) / depth
    slope = np.sum(normal * (source - centre - baseline), axis=1) / depth
    return np.column_stack((intercept, slope))[np.abs(intercept) >= 0.03]


def correct(points, extrinsics, intrinsics):
    """Return corrected float32 world points and JSON-safe fit diagnostics.

    Inputs are five organized world point maps, five world-to-camera matrices
    (3x4 or 4x4) and five conventional 3x3 pixel intrinsic matrices. A
    rejected proposal returns the caller's original point array by identity.
    """
    begin = perf_counter()
    if not isinstance(points, np.ndarray) or points.ndim != 4 or points.shape[0] != 5 or points.shape[-1] != 3:
        raise ValueError("Expected five organized H x W x 3 world point arrays")
    rig = np.asarray(extrinsics, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    if rig.shape not in {(5, 3, 4), (5, 4, 4)} or k.shape != (5, 3, 3):
        raise ValueError("Expected five world-to-camera and five intrinsic matrices")
    rotations = rig[:, :3, :3]
    translations = rig[:, :3, 3]
    # Public cameras can be rounded near-rotations. This bound is only an
    # input-integrity check; it never changes the residual or acceptance rule.
    ortho_error = np.linalg.norm(rotations @ rotations.transpose(0, 2, 1) - np.eye(3), axis=(1, 2))
    if (not np.isfinite(rig).all() or not np.isfinite(k).all()
            or np.any(ortho_error > 1e-3)
            or np.any(np.linalg.det(rotations) <= 0) or not np.allclose(k[:, 2], [0, 0, 1])
            or np.any(k[:, [0, 1], [0, 1]] <= 0)):
        raise ValueError("Non-finite or invalid camera calibration")
    # The input point map uses R.T @ (camera - t), so its actual per-view
    # origin is -R.T @ t. Project back with the supplied nominal R @ world + t.
    centres = -np.einsum("vij,vi->vj", rotations, translations)
    height, width = points.shape[1:3]
    grid = np.meshgrid(np.arange(8, height - 8, 16), np.arange(8, width - 8, 16), indexing="ij")
    grid = tuple(axis.ravel() for axis in grid)
    edges = {}
    edge_losses = {}
    folds = {"fit": [], "validation": []}
    for i, j in combinations(range(5), 2):
        forward = _plane_rows(points, grid, rotations, translations, centres, k, i, j)
        reverse = _plane_rows(points, grid, rotations, translations, centres, k, j, i)
        key = f"{i}-{j}"
        fold = "fit" if (i, j) in CYCLE else "validation"
        count = len(forward) + len(reverse)
        edges[key] = dict(cameras=[i, j], fold=fold, forward=len(forward), reverse=len(reverse),
                          support=count, eligible=count >= 30)
        if count >= 30:
            intercept, slope = np.concatenate((forward, reverse)).T
            residuals = np.abs(intercept[:, None] + slope[:, None] * SCALES)
            edge_losses[key] = np.median(residuals, axis=0)
            edges[key]["identity_loss"] = float(edge_losses[key][IDENTITY])
            folds[fold].append(key)

    coverage = {}
    for name, keys in folds.items():
        cameras = sorted({camera for key in keys for camera in edges[key]["cameras"]})
        coverage[name] = dict(edges=keys, cameras=cameras, eligible=len(keys) >= 2 and len(cameras) >= 4)

    diag = dict(accepted=False, scale=1.0, proposed_scale=None, edges=edges, coverage=coverage,
                reason="insufficient_fold_coverage")
    result = points
    if all(f["eligible"] for f in coverage.values()):
        losses = {name: np.mean([edge_losses[key] for key in keys], axis=0) for name, keys in folds.items()}
        best = min(range(len(SCALES)), key=lambda i: (losses["fit"][i], abs(i - IDENTITY), i))
        scale = float(SCALES[best])
        diag["proposed_scale"] = scale
        for name, scores in losses.items():
            coverage[name].update(identity_loss=float(scores[IDENTITY]), proposed_loss=float(scores[best]))
            for key in folds[name]:
                edges[key]["proposed_loss"] = float(edge_losses[key][best])
        old, new = losses["validation"][[IDENTITY, best]]
        drop = float(old - new)
        diag["validation_absolute_reduction"] = drop
        diag["validation_relative_reduction"] = drop / float(old) if old > 0 else None
        if drop >= 0.001 and drop >= 0.05 * old:
            result = np.empty(points.shape, dtype=np.float32)
            origin = centres[:, None, None, :].astype(np.float32)
            np.subtract(points, origin, out=result)
            result *= np.float32(scale)
            result += origin
            diag.update(accepted=True, scale=scale, reason="accepted")
        else:
            diag["reason"] = "validation_gain_below_threshold"
    diag["cpu_seconds"] = perf_counter() - begin
    return result, diag


def _synthetic_scene(motion, bias):
    """Raycast two independent surfaces, then perturb predicted camera depth."""
    height, width = 208, 304
    intrinsic = np.array([[222, 0, 151.5], [0, 219, 103.5], [0, 0, 1.]])
    k = np.repeat(intrinsic[None], 5, axis=0)
    y, x = np.indices((height, width))
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    camera_rays = pixels @ np.linalg.inv(intrinsic).T
    centres = np.array([[-.16, .03, 0.0], [.11, -.10, .35], [-.05, .13, .74],
                        [.23, .05, -.32], [-.12, -.05, .19]])
    if motion == "rotation_only":
        centres[:] = [.18, -.1, .12]
    if motion == "tangential":
        centres[:, 2] = 0
    normals = np.array([[.09, -.15, 1.], [-.13, .07, 1.]])
    if motion == "tangential":
        normals[:, :2] = 0
    rigs, truth, predictions = [], [], []
    for i, origin in enumerate(centres):
        angle = (i - 2) * 0.025
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])
        rigs.append(np.column_stack((rotation, -rotation @ origin)))
        rays = camera_rays @ rotation
        # A near surface cut at world x=0 occludes an infinite, deeper surface.
        near_z = (3.05 - normals[0] @ origin) / (rays @ normals[0])
        far_z = (4.65 - normals[1] @ origin) / (rays @ normals[1])
        near_x = origin[0] + near_z * rays[..., 0]
        z = np.where(near_x < 0, near_z, far_z)
        truth.append(origin + z[..., None] * rays)
        predictions.append(origin + (bias * z)[..., None] * rays)
    return np.stack(predictions).astype(np.float32), np.stack(rigs), k, np.stack(truth)


def synthetic_qualification():
    cases = {}
    for name, motion, bias in [
        ("overestimated_depth", "observable", 1 / 0.9175),
        ("underestimated_depth", "observable", 1 / 1.09),
        ("unit_depth", "observable", 1.0),
        ("zero_baseline", "rotation_only", 1 / 0.9175),
        ("tangential_planes", "tangential", 1 / 0.9175),
    ]:
        points, rig, k, truth = _synthetic_scene(motion, bias)
        before = points.copy()
        output, diag = correct(points, rig, k)
        json.dumps(diag, allow_nan=False)
        assert np.array_equal(points, before), "Input world points were mutated"
        accept = motion == "observable" and bias != 1.0
        assert diag["accepted"] == accept, (name, diag)
        initial_error = float(np.mean(np.linalg.norm(points - truth, axis=-1)))
        corrected_error = float(np.mean(np.linalg.norm(output - truth, axis=-1)))
        if accept:
            assert abs(diag["scale"] - 1 / bias) < 1e-9, (name, diag["scale"])
            assert output.dtype == np.float32 and corrected_error < 2e-6
            assert corrected_error < initial_error / 100
            # An unrelated world coordinate frame must give the same correction.
            angle = 0.43
            c, s = np.cos(angle), np.sin(angle)
            axes = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
            shift = np.array([.8, -.42, .19])
            moved_rig = rig.copy()
            moved_rig[:, :, :3] = rig[:, :, :3] @ axes.T
            moved_rig[:, :, 3] -= moved_rig[:, :, :3] @ shift
            moved_points = (points @ axes.T + shift).astype(np.float32)
            moved, moved_diag = correct(moved_points, moved_rig, k)
            assert moved_diag["accepted"] and moved_diag["scale"] == diag["scale"]
            np.testing.assert_allclose(moved, output @ axes.T + shift, rtol=0, atol=2e-6)
        else:
            assert output is points and output.tobytes() == before.tobytes()
            if motion != "observable":
                assert all(edge["support"] == 0 for edge in diag["edges"].values())
            else:
                assert diag["proposed_scale"] == 1.0
        cases[name] = dict(accepted=diag["accepted"], scale=diag["scale"], reason=diag["reason"],
                           initial_mean_world_error=initial_error, corrected_mean_world_error=corrected_error,
                           retained_correspondences=sum(edge["support"] for edge in diag["edges"].values()))
    # Recreate the upstream map construction with independently rounded
    # extrinsics, including its nominal rotation transpose and translation.
    points, rig, k, _ = _synthetic_scene("observable", 1 / 0.9175)
    rounded = np.round(rig, 3)
    rotations = rounded[:, :, :3]
    defect = np.linalg.norm(rotations @ rotations.transpose(0, 2, 1) - np.eye(3), axis=(1, 2)).max()
    assert 1e-4 < defect < 1e-3
    remapped = []
    for world, exact, coarse in zip(points, rig, rounded):
        camera = world @ exact[:, :3].T + exact[:, 3]
        remapped.append((camera - coarse[:, 3]) @ coarse[:, :3])
    remapped = np.array(remapped, dtype=np.float32)
    output, diag = correct(remapped, rounded, k)
    assert diag["accepted"] and abs(diag["scale"] - 0.9175) < 1e-9
    centre = -(rotations.transpose(0, 2, 1) @ rounded[:, :, 3:4])[:, None, None, :, 0]
    np.testing.assert_allclose(output, centre + 0.9175 * (remapped - centre), rtol=0, atol=8e-7)
    cases["rounded_poses"] = dict(accepted=True, scale=diag["scale"], max_orthogonality_frobenius=float(defect))
    invalid = rounded.copy()
    invalid[:, 0, 0] *= 1.1
    try:
        correct(remapped, invalid, k)
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed camera calibration unexpectedly passed")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(synthetic_qualification(), indent=2, allow_nan=False))
