"""Verify a sealed cohort and export its release-safe metric and receipt fields."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STUDY = Path("manifests/tco_six120_v1.json")
RESULTS = Path("results/tco_six120_v1")
DATASETS = ("kitti", "argoverse2", "arkitscenes", "scenenn", "sun3d", "tum_rgbd")
METHODS = {"Full10", "PackedStorage10", "AdaptiveStep8"}
ROW_FIELDS = (
    "dataset", "slug", "site_group", "recording", "dataset_manifest_sha256", "id",
    "deployment", "window_ordinal", "within_block_position", "status", "score_status",
    "seed", "raster", "input_sha256", "reference_sha256", "input_file_sha256",
    "reference_file_sha256", "predictions_sha256", "start_sha256", "terminal_sha256",
    "receipt_sha256", "score_sha256", "gate_prediction_sha256", "valid_reference_points_per_view",
    "completed_adam_updates", "readout_update", "allocation_retries", "oom_count",
    "cold_seconds", "scene_seconds", "occupied_seconds", "supplied_scene_seconds",
    "peak_allocated", "peak_reserved", "supplied_peak_allocated", "supplied_peak_reserved",
)


def read(path):
    payload = (ROOT / path).read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def select(row, fields):
    return {field: row[field] for field in fields if field in row}


def public_row(row):
    out = select(row, ROW_FIELDS)
    if row.get("geometry"):
        out["geometry"] = {
            camera: select(row["geometry"][camera], ("accuracy_mm", "completeness_mm", "emitted_points", "valid_points"))
            for camera in ("supplied", "native") if camera in row["geometry"]
        }
    if row.get("decision"):
        out["decision"] = select(row["decision"], ("stop_at_8", "reason", "score", "threshold", "supported_pairs"))
    if row.get("gate_timings"):
        out["gate_timings"] = select(row["gate_timings"], ("total_seconds",))
    return out


def cohort(dataset):
    study, study_sha = read(STUDY)
    roster, roster_sha = read(STUDY.with_suffix("") / "all_dataset_manifest_pins.json")
    manifest, manifest_sha = read(STUDY.with_suffix("") / (dataset + ".json"))
    predictions, predictions_sha = read(RESULTS / dataset / "predictions.json")
    rows, rows_sha = read(RESULTS / dataset / "rows.json")
    expected = [(window["slug"], method) for window, methods in manifest["schedule"] for method in methods]
    expected_count = study["windows_per_dataset"] * len(METHODS)
    if (
        roster["study_sha256"] != study_sha
        or roster["datasets"][dataset]["shard"]["sha256"] != manifest_sha
        or any(record["study_sha256"] != study_sha for record in (manifest, predictions, rows))
        or any(record["dataset"] != dataset for record in (manifest, predictions, rows))
        or any(record["dataset_manifest_sha256"] != manifest_sha for record in (predictions, rows))
        or rows["predictions_sha256"] != predictions_sha
        or len(expected) != expected_count
        or len(set(expected)) != expected_count
        or set(method for _, method in expected) != METHODS
    ):
        raise ValueError(f"Broken registration or seal for {dataset}")
    for record in (predictions, rows):
        observed = [(row["slug"], row["deployment"]) for row in record["rows"]]
        if observed != expected:
            raise ValueError(f"Outcome order differs from the registered schedule for {dataset}")
    if [r["id"] for r in predictions["rows"]] != [r["id"] for r in rows["rows"]]:
        raise ValueError(f"Score and prediction rows differ for {dataset}")
    return {
        "dataset": dataset,
        "source_support_protocol": manifest["gt_protocol"],
        "original_sha256": {
            "study": study_sha, "roster": roster_sha, "dataset_manifest": manifest_sha,
            "predictions": predictions_sha, "rows": rows_sha,
        },
        "rows": [public_row(row) for row in rows["rows"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    result = cohort(args.dataset)
    path = ROOT / RESULTS / "public" / (args.dataset + ".json")
    payload = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(exist_ok=True)
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"Published cohort already differs from source at {path.name}")
    path.write_bytes(payload)
    print(f"Verified and exported {len(result['rows'])} scheduled outcomes to {path.name}")


if __name__ == "__main__":
    main()
