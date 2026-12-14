"""Evaluate the frozen five-view camera and cross-view depth gates on CPU."""

from time import perf_counter

import numpy as np

from score_tco_camera_reliability_policy_noise import agreement, decision
from tco_step8_depth_agreement import evaluate_step8


CAMERA_RULE = {"rotation_threshold_deg": 1.0, "focal_threshold_factor": 1.10}
MIN_BASELINE = 1e-6
MIN_SCALE_PAIRS = 2


def _centres(w2c):
    w2c = np.asarray(w2c, dtype=np.float64)
    if w2c.ndim == 4 and w2c.shape[0] == 1:
        w2c = w2c[0]
    if w2c.shape not in ((5, 3, 4), (5, 4, 4)) or not np.isfinite(w2c).all():
        return None
    rotation, translation = w2c[:, :3, :3], w2c[:, :3, 3]
    if (not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-4)
            or (w2c.shape[1] == 4 and not np.allclose(w2c[:, 3], [0, 0, 0, 1], atol=1e-6))):
        return None
    return -(rotation.transpose(0, 2, 1) @ translation[..., None])[..., 0]


def evaluate_disagreement(depth, native_w2c, supplied_w2c, supplied_intrinsics):
    """Reproject frozen axial depths with the supplied raster cameras and rig scale."""
    result = dict(score=None, reason="invalid_camera", scale=None, scale_pairs=0,
                  supported_pairs=0, pairs=[])
    native, supplied = _centres(native_w2c), _centres(supplied_w2c)
    if native is None or supplied is None:
        return result
    i, j = np.triu_indices(5, 1)
    predicted = np.linalg.norm(native[i] - native[j], axis=1)
    expected = np.linalg.norm(supplied[i] - supplied[j], axis=1)
    support = (np.isfinite(expected) & np.isfinite(predicted)
               & (expected > MIN_BASELINE) & (predicted > MIN_BASELINE))
    ratios = expected[support] / predicted[support]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    result.update(reason="unobservable_scale", scale_pairs=len(ratios))
    if len(ratios) < MIN_SCALE_PAIRS:
        return result
    scale = float(np.median(ratios))
    # Reuse only the earlier five-view geometry and support rules.
    geometry = evaluate_step8(np.asarray(depth, dtype=np.float64) * scale,
                              supplied_w2c, supplied_intrinsics)
    result.update(scale=scale, scale_range=[float(ratios.min()), float(ratios.max())],
                  score=geometry["score"], supported_pairs=geometry["supported_pairs"],
                  pairs=geometry["pairs"], reason=geometry["reason"])
    if geometry["score"] is not None:
        result.update(reason="supported", view_scores=geometry["view_scores"])
    return result


def evaluate_signal(frozen, packet, policy):
    """Return the camera-only and combined choices using only pre-adaptation inputs."""
    threshold = float(policy["depth_threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid cross-view depth threshold")
    start = perf_counter()
    features = agreement(frozen, packet)
    camera_adapt = decision(features, CAMERA_RULE)
    result = dict(camera_features=features, camera_adapt=camera_adapt,
                  depth=None, depth_threshold=threshold, adapt=camera_adapt,
                  decision_reason="camera_disagreement", cpu_camera_seconds=perf_counter() - start,
                  cpu_depth_seconds=0.0)
    if camera_adapt:
        return result
    start = perf_counter()
    depth = evaluate_disagreement(frozen["depth"], frozen["extrinsics"], packet["extrs"], packet["intrs"])
    elapsed = perf_counter() - start
    score = depth["score"]
    if score is None:
        reason = "unsupported_depth"
    elif score > threshold:
        reason = "depth_disagreement"
    else:
        reason = "below_or_at_depth_threshold"
    return dict(result, depth=depth, cpu_depth_seconds=elapsed,
                adapt=reason == "depth_disagreement", decision_reason=reason)
