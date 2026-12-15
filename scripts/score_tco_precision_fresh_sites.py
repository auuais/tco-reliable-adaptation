"""Score fresh-site native geometry and readouts from the original supplied cameras."""

from pathlib import Path

import numpy as np

from run_tco_camera_reliability_policy_noise import checked_file, load_npz, signature
from score_tco_camera_reliability_policy_noise import agreement, measure, model_input, render, score_prediction
from score_tco_coordinate import METRICS, adapted_prediction, frozen_scale, normalized_prediction
from tco_final_ln_protocol import read, seal


ROOT = Path("/workspace")
PREDICTIONS = Path("/predictions")
READOUTS = ("native", "full_supplied_normalized", "full_supplied_frozen_scale", "full_supplied_raw")


def frozen_prediction(spec):
    model = PREDICTIONS / "frozen"
    frozen, provenance = score_prediction(model, spec["frozen_receipt_sha256"])
    receipt = read(model / "complete.json")
    if any(receipt.get(key) != value for key, value in spec["frozen_job"].items()):
        raise ValueError("Frozen worker job differs from the score specification")
    checked_file(model / "readouts.npz", receipt["readouts_sha256"])
    readouts = load_npz(model / "readouts.npz")
    if (signature(readouts) != receipt["readouts_array_sha256"]
            or not np.array_equal(frozen["canonical"], readouts["canonical_native"])):
        raise ValueError("Frozen native readout differs from the stored frozen prediction")
    return frozen, provenance["prediction_sha256"]


def validate(scores, truth):
    valid_points = int(truth["valid_mask"].sum())
    for key, score in scores.items():
        if score is None and key != "native":
            continue
        if (score["valid_points"] != valid_points
                or any(not np.isfinite(score[metric]) or score[metric] <= 0 for metric in METRICS)
                or not np.isfinite(score["align_scale"]) or score["align_scale"] <= 0):
            raise ValueError(f"Invalid score or reference support: {key}")


def available_scale(packet, prediction):
    try:
        scale = frozen_scale(packet, prediction)
    except ValueError as exc:
        if not str(exc).startswith("Unobservable camera scale"):
            raise
        return None, str(exc)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Depth-to-rig scale must be finite and positive when available")
    return scale, None


def worker():
    folder = Path("/scoring")
    spec = read(folder / "spec.json")
    job, row = (spec[key] for key in ("job", "row"))
    for relative, digest in spec["score_source_files"].items():
        checked_file(ROOT / relative, digest)
    packet, truth = model_input(Path("/inputs/room.npz"), Path("/inputs/reference.npz"), row)
    frozen = frozen_sha = scale = None
    scale_unavailable = "Missing admitted frozen baseline"
    if spec["frozen_receipt_sha256"]:
        frozen, frozen_sha = frozen_prediction(spec)
        scale, scale_unavailable = available_scale(packet, frozen)

    if job["role"] == "frozen":
        if job != spec["frozen_job"] or spec["model_receipt_sha256"] != spec["frozen_receipt_sha256"]:
            raise ValueError("Invalid frozen score specification")
        native = measure(frozen["canonical"], truth)
        supplied = measure(render(frozen, packet, "supplied"), truth) if scale is not None else None
        raw = normalized = supplied
        raw_scale, raw_unavailable = scale, scale_unavailable
        prediction_sha = frozen_sha
        _, normalization = normalized_prediction(frozen, frozen)
    else:
        adapted, prediction_sha = adapted_prediction(PREDICTIONS / "adapted", spec["model_receipt_sha256"], job)
        native = measure(adapted["canonical"], truth)
        raw_scale, raw_unavailable = available_scale(packet, adapted)
        raw = measure(render(adapted, packet, "supplied"), truth) if raw_scale is not None else None
        normalized = supplied = None
        normalization = dict(unavailable="Missing admitted frozen baseline")
        if frozen is not None:
            baseline_file = Path("/frozen-baseline.json")
            checked_file(baseline_file, spec["baseline_sha256"])
            baseline = read(baseline_file)
            if (baseline["spec"]["row"] != row or baseline["spec"]["job"] != spec["frozen_job"]
                    or baseline["spec"]["model_receipt_sha256"] != spec["frozen_receipt_sha256"]
                    or baseline["frozen_prediction_sha256"] != frozen_sha
                    or baseline["normalization"]["frozen_depth_to_rig_scale"] != scale):
                raise ValueError("Changed frozen baseline or original-rig scale")
            normalized_depth, normalization = normalized_prediction(adapted, frozen)
            if scale is not None:
                supplied = measure(render(dict(adapted, extrinsics=frozen["extrinsics"]), packet, "supplied"), truth)
                if normalized_depth is not None:
                    normalized = measure(render(normalized_depth, packet, "supplied"), truth)

    scores = dict(zip(READOUTS, (native, normalized, supplied, raw), strict=True))
    validate(scores, truth)
    if scale_unavailable:
        normalization["frozen_scale_unavailable"] = scale_unavailable
    if raw_unavailable:
        normalization["raw_scale_unavailable"] = raw_unavailable
    result = dict(spec=spec, frozen_prediction_sha256=frozen_sha, prediction_sha256=prediction_sha,
                  scores=scores, normalization=dict(normalization, frozen_depth_to_rig_scale=scale,
                                                    output_depth_to_rig_scale=raw_scale))
    if job["role"] == "frozen":
        result["camera_agreement"] = agreement(frozen, packet)
    seal(folder / "score.json", result)


if __name__ == "__main__":
    worker()
