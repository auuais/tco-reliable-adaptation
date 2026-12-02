"""Measure five-view depth agreement in the native step-eight camera gauge."""

from itertools import combinations

import numpy as np


GRID_STRIDE = 12
MIN_OVERLAP = 0.20
MIN_BASELINE_TO_DEPTH = 0.005
MAX_TARGET_DEPTH_SPREAD = 0.08
THRESHOLD = 0.004


def _direction(source, cloud, target_depth, rotation, translation, intrinsics):
    """Compare target camera z with bilinear target depth at the projected pixel."""
    height, width = target_depth.shape
    camera = cloud @ rotation.T + translation
    z = camera[:, 2]
    positive = np.isfinite(z) & (z > 0)
    camera, z = camera[positive], z[positive]
    pixel = camera @ intrinsics.T
    x, y = (pixel[:, :2] / z[:, None]).T
    inside = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
    x, y, z = x[inside], y[inside], z[inside]
    left, top = x.astype(np.intp), y.astype(np.intp)
    corners = np.stack((target_depth[top, left], target_depth[top, left + 1],
                        target_depth[top + 1, left], target_depth[top + 1, left + 1]), axis=1)
    smallest, largest = corners.min(axis=1), corners.max(axis=1)
    smooth = (np.isfinite(largest) & (smallest > 0)
              & (largest - smallest <= MAX_TARGET_DEPTH_SPREAD * largest))
    overlap = float(smooth.sum() / source.size)
    if overlap < MIN_OVERLAP:
        return overlap, None
    a, b, c, d = corners[smooth].T
    dx, dy, z = x[smooth] - left[smooth], y[smooth] - top[smooth], z[smooth]
    sampled = (1 - dy) * ((1 - dx) * a + dx * b) + dy * ((1 - dx) * c + dx * d)
    # Keep both visibility signs. A median limits the contribution of genuine
    # occlusion while avoiding a residual-dependent mask that hides wrong geometry.
    return overlap, float(np.median(np.abs(sampled - z) / np.maximum(sampled, z)))


def evaluate_step8(depth, extrinsics, intrinsics):
    """Return a fail-closed decision from step-eight depth and native W2C cameras."""
    result = dict(stop_at_8=False, reason="invalid_readout", threshold=THRESHOLD,
                  score=None, supported_pairs=0, pairs=[])
    depth, ext, intr = (np.asarray(value) for value in (depth, extrinsics, intrinsics))
    if depth.ndim == 5 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if ext.ndim == 4 and ext.shape[0] == 1:
        ext = ext[0]
    if intr.ndim == 4 and intr.shape[0] == 1:
        intr = intr[0]
    if depth.ndim != 3 or depth.shape[0] != 5 or min(depth.shape[1:]) < GRID_STRIDE:
        return result
    if ext.shape not in ((5, 3, 4), (5, 4, 4)) or intr.shape != (5, 3, 3):
        return result
    if (not np.isfinite(ext).all() or not np.isfinite(intr).all()
            or not np.allclose(intr[:, 2], [0, 0, 1], atol=1e-6)
            or np.any(intr[:, (0, 1), (0, 1)] <= 0)
            or (ext.shape[1] == 4 and not np.allclose(ext[:, 3], [0, 0, 0, 1], atol=1e-6))):
        return result
    rotation, translation = ext[:, :3, :3].astype(np.float64), ext[:, :3, 3].astype(np.float64)
    if (not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-4)
            or np.any(np.abs(np.linalg.det(intr)) < 1e-12)):
        return result

    h, w = depth.shape[1:]
    y, x = np.mgrid[GRID_STRIDE // 2:h:GRID_STRIDE, GRID_STRIDE // 2:w:GRID_STRIDE]
    pixels = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    points, sampled_depth, depth_scale = [], [], []
    centers = (-rotation.transpose(0, 2, 1) @ translation[..., None])[..., 0]
    for view in range(5):
        sample = depth[view, y, x].ravel()
        valid = np.isfinite(sample) & (sample > 0)
        if valid.mean() < MIN_OVERLAP:
            return result
        camera = (pixels[valid] @ np.linalg.inv(intr[view].astype(np.float64)).T) * sample[valid, None]
        points.append((camera - translation[view]) @ rotation[view])
        sampled_depth.append(sample)
        depth_scale.append(float(np.median(sample[valid])))

    neighbors = [dict() for _ in range(5)]
    for i, j in combinations(range(5), 2):
        baseline = float(np.linalg.norm(centers[i] - centers[j]) / max(depth_scale[i], depth_scale[j]))
        if baseline < MIN_BASELINE_TO_DEPTH:
            continue
        overlap_ij, residual_ij = _direction(sampled_depth[i], points[i], depth[j],
                                              rotation[j], translation[j], intr[j])
        overlap_ji, residual_ji = _direction(sampled_depth[j], points[j], depth[i],
                                              rotation[i], translation[i], intr[i])
        pair_score = None
        if residual_ij is not None and residual_ji is not None:
            pair_score = max(residual_ij, residual_ji)
            neighbors[i][j] = neighbors[j][i] = pair_score
            result["supported_pairs"] += 1
        result["pairs"].append(dict(views=[i, j], baseline_to_depth=baseline,
                                    overlap=[overlap_ij, overlap_ji],
                                    median_relative_z=[residual_ij, residual_ji], score=pair_score))

    covered = {0}
    for _ in range(4):
        covered.update(j for i in tuple(covered) for j in neighbors[i])
    if len(covered) < 5:
        result["reason"] = "insufficient_connected_overlap"
        return result
    # Weight cameras equally and retain the weakest view. The per-view median
    # reduces sensitivity to one narrow overlap or one highly occluded pair.
    scores = [float(np.median(list(adjacent.values()))) for adjacent in neighbors]
    score = max(scores)
    stop = score <= THRESHOLD
    return dict(result, score=score, view_scores=scores, stop_at_8=stop,
                reason="agreement" if stop else "depth_disagreement")
