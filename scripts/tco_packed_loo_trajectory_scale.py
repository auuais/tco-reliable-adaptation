"""Leave-one-camera-out least-squares depth gauge for a five-view reconstruction."""
from itertools import combinations

import numpy as np


def centers(extrinsics):
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    if extrinsics.shape not in ((5, 3, 4), (5, 4, 4)):
        raise ValueError("Expected five W2C camera matrices")
    return -np.einsum("vji,vj->vi", extrinsics[:, :3, :3], extrinsics[:, :3, 3])


def scale(supplied_extrinsics, predicted_extrinsics, ordinary_scale):
    """Fit a through-origin distance slope in each four-camera subset."""
    supplied, predicted = centers(supplied_extrinsics), centers(predicted_extrinsics)
    estimates = []
    for omitted in range(5):
        pairs = np.array(list(combinations((view for view in range(5) if view != omitted), 2)))
        i, j = pairs.T
        expected = np.linalg.norm(supplied[i] - supplied[j], axis=1)
        estimated = np.linalg.norm(predicted[i] - predicted[j], axis=1)
        denominator = float(estimated @ estimated)
        estimate = float(estimated @ expected) / denominator if denominator > 0 else np.nan
        estimates.append(estimate if np.isfinite(estimate) and estimate > 0 else None)
    return (float(np.median(estimates)), estimates) if None not in estimates else (ordinary_scale, estimates)


def replace_scale(points, supplied_extrinsics, ordinary_scale, candidate_scale):
    """Apply the gauge change along every original supplied-camera ray."""
    ratio = np.float32(candidate_scale / ordinary_scale)
    camera_centers = centers(supplied_extrinsics).astype(np.float32)[:, None, None, :]
    return points + (ratio - 1) * (points - camera_centers)
