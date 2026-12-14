"""Freeze a cross-view depth threshold using six exposed camera-policy sites."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

import tco_cross_view_depth_signal as signal
import tco_step8_depth_agreement as geometry
from run_tco_camera_reliability_policy_noise import (
    PROTOCOL, PUBLIC, ROOT, SCRATCH, checked_file, committed, completed,
    make_job, policy_windows,
)
from tco_final_ln_protocol import read, seal, sha


STUDY = "tco_cross_view_depth_policy_v1"
FALLBACK = 0.01
SITES = {
    "arkit__426147__42898570": 426147,
    "arkit__426152__42898538": 426152,
    "arkit__426161__42898519": 426161,
    "hypersim__ai_021_001__cam_00": "ai_021",
    "hypersim__ai_022_001__cam_00": "ai_022",
    "hypersim__ai_023_005__cam_00": "ai_023",
}


def development_row(row):
    task, _ = make_job("policy", row, "FrozenVGGT")
    model = completed(SCRATCH / "policy" / task["id"], task)
    if model is None:
        raise ValueError(f"Missing admitted frozen prediction for {row['slug']}")
    receipt_path, prediction_path = model / "complete.json", model / "prediction.npz"
    receipt = read(receipt_path)
    checked_file(prediction_path, receipt["predictions_sha256"])
    with np.load(row["packet"], allow_pickle=False) as saved_packet:
        packet = {key: saved_packet[key] for key in ("extrs", "intrs")}
    with np.load(prediction_path, allow_pickle=False) as saved_prediction:
        frozen = {key: saved_prediction[key] for key in ("depth", "extrinsics", "intrinsics")}
    if frozen["depth"].shape != (1, 5, 392, 518, 1):
        raise ValueError(f"Unexpected frozen depth raster in {prediction_path}")
    result = signal.evaluate_signal(frozen, packet, {"depth_threshold": FALLBACK})
    return dict(site=row["slug"], site_group=row["site_group"], dataset=row["dataset"], frames=row["frames"],
                input_sha256=row["input_sha256"], input_file_sha256=row["input_file_sha256"],
                frozen_receipt_sha256=sha(receipt_path), frozen_prediction_sha256=receipt["predictions_sha256"],
                camera_adapt=result["camera_adapt"], camera_features=result["camera_features"], depth=result["depth"])


def calibrate(plan):
    committed(plan)
    source_camera_rule = read(PROTOCOL)["policy"]
    if any(source_camera_rule[key] != threshold for key, threshold in signal.CAMERA_RULE.items()):
        raise ValueError("Source camera rule differs from the implementation")
    rows = sorted(policy_windows(), key=lambda row: row["slug"])
    roster = {row["slug"]: row["site_group"] for row in rows}
    if len(rows) != len(SITES) or roster != SITES or any(row["raster"] != [392, 518] for row in rows):
        raise ValueError("Development packets differ from the six registered sites")
    sites = [development_row(row) for row in rows]
    supported = [site for site in sites if not site["camera_adapt"] and site["depth"]["score"] is not None]
    scores = [site["depth"]["score"] for site in supported]
    fallback = len(scores) < 2
    threshold = FALLBACK if fallback else median(scores)
    sources = [plan, PROTOCOL, PUBLIC / "policy" / "arkit_packets.json",
               PUBLIC / "policy" / "hypersim_packets.json", Path(__file__),
               Path(signal.__file__), Path(geometry.__file__)]
    return dict(study=STUDY, schema="frozen_cross_view_depth_calibration_v1",
                depth_threshold=threshold, fallback_used=fallback, fallback_threshold=FALLBACK,
                camera_policy=signal.CAMERA_RULE, eligible_sites=[site["site"] for site in supported],
                selection="Median of finite supported camera-skip site scores, averaging the two middle values "
                          "when even. Use the fixed fallback when fewer than two eligible scores are available.",
                decision="Preserve the camera-only choice if the depth feature is unsupported. "
                         "For a camera-skip site with support, adapt when the score exceeds the frozen threshold.",
                exposure="Six previously exposed standard-resolution camera-policy sites. "
                         "Calibration uses only frozen predictions and the matching model packets.",
                sites=sites, sources_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in sources})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="Committed prospective plan inside the repository")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = calibrate(args.plan.resolve())
    seal(args.output, result)
    print(f"{args.output} SHA256 {sha(args.output)}")
    print(f"Depth threshold {result['depth_threshold']:.10g} with {len(result['eligible_sites'])} "
          f"eligible sites, fallback={result['fallback_used']}")


if __name__ == "__main__":
    main()
