"""Post-hoc geometry audit of the seven ARKitScenes camera-policy reference packets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PILOT = "tco_camera_reliability_v1"
FOLLOWUP = "tco_cross_view_depth_policy_v1"
OUTPUT = ROOT / "results/research_audit_2026_12_16/arkit_geometry.json"


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def geometry(path):
    with np.load(path, allow_pickle=False) as packet:
        xyz, valid = packet["pointclouds"], packet["valid_mask"]
    if valid.dtype != np.bool_ or valid.shape != (5, 392, 518) or xyz.shape != (*valid.shape, 3):
        raise ValueError(f"Unexpected reference layout in {path.name}")
    points = xyz[valid].astype(np.float64)
    if not np.isfinite(points).all() or not valid.any(axis=(1, 2)).all():
        raise ValueError(f"Invalid reference support in {path.name}")
    centered = points - points.mean(axis=0)
    values, axes = np.linalg.eigh(centered.T @ centered)
    if values[1] <= 0:
        raise ValueError(f"Degenerate plane fit in {path.name}")
    distances = np.abs(centered @ axes[:, 0])
    return dict(valid_points=len(points), points_within_10mm=int((distances <= .01).sum()),
                percent_within_10mm=round(100 * float((distances <= .01).mean()), 4),
                median_abs_distance_mm=round(1000 * float(np.median(distances)), 4),
                smallest_variance_fraction=round(float(values[0] / values.sum()), 10))


def panel(preparation, study):
    public = ROOT / "results" / study
    if study == PILOT:
        public /= "policy"
        roster = read(public / "arkit_packets.json")
        lock = checked(public / "arkit_window_lock.json", roster["window_lock_sha256"])
        rows, windows, expected = roster["windows"], read(lock)["windows"], 3
    else:
        roster = read(public / "fresh_packets.json")
        lock = checked(ROOT / "manifests" / f"{study}_sites.json", roster["source_lock_sha256"])
        rows = [r for r in roster["rooms"] if r["dataset"] == "arkitscenes"]
        windows, expected = read(lock)["arkitscenes"]["windows"], 4
    if len(rows) != expected or len(windows) != expected:
        raise ValueError(f"Unexpected roster count in {study}")
    results = []
    for row, window in zip(rows, windows):
        slug = f"arkit__{window['visit']}__{window['video']}"
        if row["slug"] != slug or row["frames"] != window["frames"]:
            raise ValueError(f"Source identity mismatch for {slug}")
        ref = preparation / study / "reference" / f"{slug}.npz"
        stats = geometry(checked(ref, row["reference_file_sha256"]))
        if study == PILOT:
            cell = read(public / "cells" / f"{slug}.json")
            features, model_sha = cell["features"], cell["inputs"]["model_file_sha256"]
        else:
            cell = read(public / "decisions" / f"{slug}.json")
            features, model_sha = cell["signal"]["camera_features"], cell["input_file_sha256"]
        if model_sha != row["input_file_sha256"]:
            raise ValueError(f"Camera features belong to a different packet for {slug}")
        results.append(dict(slug=slug, reference_file_sha256=row["reference_file_sha256"],
                            mean_abs_log_focal=round(features["absolute_log_focal"], 8), **stats))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preparation", type=Path, help="Directory containing <study>/reference/<slug>.npz")
    parser.add_argument("--check", action="store_true", help="Compare with the saved report without writing")
    args = parser.parse_args()
    report = dict(
        scope="Post-hoc reference diagnostic. No reference features enter either policy.",
        method="One orthogonal least-squares plane per visit, pooling all valid points from five views equally by point.",
        smallest_variance_fraction="Smallest eigenvalue of the centered XYZ covariance divided by its trace.",
        mean_abs_log_focal="Previously recorded frozen to supplied focal disagreement across five views and both axes.",
        studies={study: panel(args.preparation, study) for study in (PILOT, FOLLOWUP)},
    )
    if args.check:
        if report != read(OUTPUT):
            raise ValueError("Audit differs from saved report")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print("Verified seven ARKitScenes reference packets and", OUTPUT.name)


if __name__ == "__main__":
    main()
