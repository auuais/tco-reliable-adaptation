"""Score native and normalized full-original-rig reconstructions in CPU Docker."""

from pathlib import Path

import numpy as np
import torch

from run_tco_camera_reliability_policy_noise import checked_file, load_npz, signature
from score_tco_camera_reliability_policy_noise import measure, model_input, render, score_prediction
from tco_final_ln_protocol import read, seal


METRICS = ("accuracy_mm", "completeness_mm")


def frozen_scale(packet, frozen):
    from tco_fixed_camera_policy import gauge, homogeneous

    prior_pose = homogeneous(torch.from_numpy(packet["extrs"]).reshape(1, 5, -1, 4))
    frozen_pose = torch.from_numpy(frozen["extrinsics"]).reshape(1, 5, -1, 4)
    scale, _ = gauge(prior_pose, frozen_pose)
    return float(scale)


def parity(scores, archive):
    output = {}
    for name, historical in (("native", "FrozenNative"), ("full_supplied_normalized", "FrozenSupplied")):
        observed, published = scores[name], archive["candidates"][historical]
        differences = {metric: observed[metric] - published[metric] for metric in METRICS}
        if (observed["valid_points"] != published["valid_points"]
                or any(abs(value) > 1e-4 for value in differences.values())):
            raise ValueError(f"Archived {historical} does not reproduce: {observed} vs {published}")
        output[name] = dict(published=published, difference_mm=differences, tolerance_mm=1e-4)
    return output


def adapted_prediction(model, receipt_sha, task):
    receipt_file = model / "complete.json"
    checked_file(receipt_file, receipt_sha)
    receipt = read(receipt_file)
    if any(receipt.get(key) != value for key, value in task.items()):
        raise ValueError("Adapted worker job differs from the score specification")
    checked_file(model / "prediction.npz", receipt["predictions_sha256"])
    checked_file(model / "readouts.npz", receipt["readouts_sha256"])
    prediction = load_npz(model / "prediction.npz")
    readouts = load_npz(model / "readouts.npz")
    if (signature(prediction) != receipt["output_sha256"]
            or signature(readouts) != receipt["readouts_array_sha256"]
            or not np.array_equal(prediction["canonical"], readouts["canonical_native"])):
        raise ValueError("Adapted decoded prediction or native readout digest differs")
    return prediction, receipt["predictions_sha256"]


def normalized_prediction(adapted, frozen):
    current = adapted["depth"].astype(np.float64)
    anchor = frozen["depth"].astype(np.float64)
    if current.shape != anchor.shape:
        raise ValueError("Paired depth shapes differ")
    valid = np.isfinite(anchor) & (anchor > 0) & np.isfinite(current) & (current > 0)
    if not valid.any():
        return None, dict(unavailable="no paired positive finite depth")
    ratio = float(np.median(current[valid] / anchor[valid]))
    if not np.isfinite(ratio) or ratio <= 0:
        return None, dict(unavailable="adapted-to-frozen depth ratio is unobservable")
    normalization = dict(median_adapted_to_frozen_ratio=ratio, positive_finite_paired_pixels=int(valid.sum()),
                         packet_pixels=int(valid.size))
    return dict(adapted, extrinsics=frozen["extrinsics"], depth=(current / ratio).astype(frozen["depth"].dtype)), normalization


def worker():
    folder = Path("/scoring")
    spec = read(folder / "spec.json")
    task = spec["job"]
    archive = Path("/published-frozen.json")
    checked_file(archive, spec["published_frozen_score_sha256"])
    published = read(archive)
    row = spec["row"]
    packet, truth = model_input(Path("/inputs/room.npz"), Path("/inputs/reference.npz"), row)
    frozen, source = score_prediction(Path("/predictions/frozen"), spec["frozen_receipt_sha256"])
    if source["prediction_sha256"] != published["frozen"]["prediction_sha256"]:
        raise ValueError("Frozen scorer source differs from historical prediction")
    scale = frozen_scale(packet, frozen)
    result = dict(spec=spec, frozen_prediction_sha256=source["prediction_sha256"], scores={})
    scores = result["scores"]
    if not task:
        scores.update(native=measure(frozen["canonical"], truth),
                      full_supplied_normalized=measure(render(frozen, packet, "supplied"), truth))
        result["published_score_parity"] = parity(scores, published)
        result["normalization"] = dict(frozen_depth_to_rig_scale=scale, median_adapted_to_frozen_ratio=1.0)
    else:
        baseline_file = Path("/frozen-baseline.json")
        checked_file(baseline_file, spec["baseline_sha256"])
        baseline = read(baseline_file)
        if (baseline["spec"]["row"] != row or baseline["frozen_prediction_sha256"] != source["prediction_sha256"]
                or baseline["normalization"]["frozen_depth_to_rig_scale"] != scale):
            raise ValueError("Changed original-rig baseline or frozen depth-to-rig scale")
        adapted, prediction_sha = adapted_prediction(Path("/predictions/adapted"), spec["model_receipt_sha256"], task)
        scores["native"] = measure(adapted["canonical"], truth)
        normalized, normalization = normalized_prediction(adapted, frozen)
        scores["full_supplied_normalized"] = (measure(render(normalized, packet, "supplied"), truth)
                                              if normalized is not None else None)
        result["normalization"] = dict(normalization, frozen_depth_to_rig_scale=scale)
        result["prediction_sha256"] = prediction_sha
    seal(folder / "score.json", result)


if __name__ == "__main__":
    worker()
