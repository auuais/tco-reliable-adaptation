"""Export the two five-site panels without mixing GPU timing or pooling metric distances."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"7scenes": "7-Scenes", "eth3d": "ETH3D"}
LOCAL_GPU = "RTX 3080"
ARMS = ("Full10", "PackedStorage10")
ERROR_METRICS = ("accuracy_mm", "completeness_mm")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive(value):
    if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid surface or resource value {value}")
    return value


def geometry_deltas(values, room):
    if not all(values):
        return None, None
    full, packed = values
    if full["valid_points"] != packed["valid_points"] or full["protocol"] != packed["protocol"]:
        raise ValueError(f"Geometry support or scorer differs for {room}")
    return tuple(100 * (positive(packed[key]) / positive(full[key]) - 1) for key in ERROR_METRICS)


def dataset_rows(cohort):
    study = f"tco_ten_transfer_210_v1_{cohort}"
    result = ROOT / "results" / study
    manifest = ROOT / "manifests" / f"{study}.json"
    sealed, joined = result / "model_predictions.json", result / "rows.json"
    raw, scored, plan = read(sealed), read(joined), read(manifest)
    if raw["registration_sha256"] != digest(manifest) or scored["predictions_manifest_sha256"] != digest(sealed):
        raise ValueError(f"Broken input chain for {cohort}")
    if plan["evaluation"]["watchdog_seconds"] != 210 or any(
            len(rows) != 10 for rows in (plan["jobs"], raw["rows"], scored["rows"])):
        raise ValueError(f"Unexpected study dimensions for {cohort}")
    groups = {}
    for job, evidence, row in zip(plan["jobs"], raw["rows"], scored["rows"]):
        if any(row.get(key) != value for key, value in job.items()) or any(row.get(key) != value for key, value in evidence.items()):
            raise ValueError(f"Result disagrees with registered or sealed row {job['id']}")
        if job["dataset"] != cohort or job["steps"] != 10 or job["seed"] != 7 or len(job["frames"]) != 5:
            raise ValueError(f"Unexpected treatment for {job['id']}")
        if row["status"] == "completed" and (row["completed_adam_updates"] != 10 or row["occupied_seconds"] > 210):
            raise ValueError(f"Unqualified completion {job['id']}")
        room = groups.setdefault(job["room"], {})
        if row["arm"] in room:
            raise ValueError(f"Duplicate arm for {job['id']}")
        room[row["arm"]] = row
    if len(groups) != 5 or any(set(arms) != set(ARMS) for arms in groups.values()):
        raise ValueError(f"Five independent scene pairs required in {cohort}")
    return groups


def create(recoveries):
    panels, exports, used = [], [], set()
    for cohort, label in DATASETS.items():
        rows = []
        for room, pair in dataset_rows(cohort).items():
            full, packed = (pair[arm] for arm in ARMS)
            for field in ("frames", "input_sha256", "reference_sha256", "raster", "seed"):
                if full[field] != packed[field]:
                    raise ValueError(f"Mismatched {field} in {room}")
            label_room = room.split("/")[0].replace("_", " ").title().replace("Redkitchen", "Red Kitchen")
            record = {"dataset": label, "scene": room, "seed": full["seed"], "views": len(full["frames"]),
                      "frame_ids": " ".join(map(str, full["frames"])), "input_sha256": full["input_sha256"],
                      "reference_sha256": full["reference_sha256"], "prior_development_scene": room == "chess/seq-03"}
            sources, values, native_values, permutations = [], [], [], []
            native_columns = {}
            for arm, prefix in zip(ARMS, ("tco10", "packed")):
                result = pair[arm]
                complete = result["status"] == "completed"
                recovery = recoveries.get(result["id"])
                if recovery:
                    if complete or any(recovery[key] != result[key] for key in ("input_sha256", "reference_sha256", "seed")):
                        raise ValueError(f"Unmatched recovery for {result['id']}")
                    used.add(result["id"])
                if complete:
                    geometry = result["geometry"]["supplied"]
                    native = result["geometry"]["native"]
                    source_gpu = LOCAL_GPU
                elif recovery:
                    geometry = recovery["supplied"]
                    native = recovery.get("native", {})
                    source_gpu = recovery["gpu"]
                else:
                    geometry, native, source_gpu = {}, {}, ""
                values.append(geometry)
                native_values.append(native)
                for metric in ERROR_METRICS:
                    native_columns[f"{prefix}_native_{metric}"] = positive(native[metric]) if native else None
                sources.append(source_gpu)
                permutations.append(result["view_permutations"] if complete else
                                    (recovery["view_permutations"] if recovery else None))
                record.update({f"{prefix}_local_status": result["status"], f"{prefix}_geometry_gpu": source_gpu,
                               f"{prefix}_accuracy_mm": geometry.get("accuracy_mm"),
                               f"{prefix}_completeness_mm": geometry.get("completeness_mm"),
                               f"{prefix}_local_warm_s": result.get("supplied_scene_seconds"),
                               f"{prefix}_local_peak_live_bytes": result.get("supplied_peak_allocated"),
                               f"{prefix}_local_occupied_s": result["occupied_seconds"],
                               f"{prefix}_model_receipt_sha256": result.get("receipt_sha256") if complete else
                                   (recovery.get("receipt_sha256") if recovery else None)})
            speed = saving = None
            if all(values):
                if permutations[0] != permutations[1] or len(permutations[0]) != 10:
                    raise ValueError(f"View schedule differs or is incomplete for {room}")
            accuracy, completeness = geometry_deltas(values, room)
            native_accuracy, native_completeness = geometry_deltas(native_values, room)
            if all(source == LOCAL_GPU for source in sources):
                speed = positive(full["supplied_scene_seconds"]) / positive(packed["supplied_scene_seconds"])
                saving = 100 * (1 - positive(packed["supplied_peak_allocated"]) / positive(full["supplied_peak_allocated"]))
            rows.append(dict(room=label_room, accuracyDeltaPct=accuracy, completenessDeltaPct=completeness,
                             warmSpeedup=speed, peakLiveSavingPct=saving, resourceGPU=LOCAL_GPU if speed else None))
            record.update(accuracy_change_pct=accuracy, completeness_change_pct=completeness,
                          local_warm_speedup=speed, local_peak_live_saving_pct=saving)
            record.update(native_columns, native_accuracy_change_pct=native_accuracy,
                          native_completeness_change_pct=native_completeness)
            exports.append(record)
        scored = [r for r in rows if r["accuracyDeltaPct"] is not None]
        timed = [r for r in rows if r["warmSpeedup"] is not None]
        panels.append(dict(name=label, rows=rows, geometryPairs=len(scored), localResourcePairs=len(timed),
                           meanAccuracyDeltaPct=mean(r["accuracyDeltaPct"] for r in scored) if scored else None,
                           meanCompletenessDeltaPct=mean(r["completenessDeltaPct"] for r in scored) if scored else None,
                           equalSiteWarmSpeedup=1/mean(1/r["warmSpeedup"] for r in timed) if timed else None,
                           meanPeakLiveSavingPct=mean(r["peakLiveSavingPct"] for r in timed) if timed else None))
    if used != set(recoveries):
        raise ValueError("Unused recovery evidence")
    return panels, exports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--recoveries", type=Path, help="Optional verified remote scores, keyed by original case ID.")
    args = parser.parse_args()
    panels, rows = create(read(args.recoveries) if args.recoveries else {})
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    args.json.parent.mkdir(exist_ok=True, parents=True)
    with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.json.write_text(json.dumps({"datasets": panels}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
