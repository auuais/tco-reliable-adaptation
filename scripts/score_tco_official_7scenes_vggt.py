"""Score frozen VGGT point maps with the pinned official 7-Scenes evaluator."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from statistics import fmean
import time

from score_tco_official_7scenes import (
    DATA_ROOT, FRAME_MAP, REPO, REVISION, file_sha256, np, o3d, scipy, score,
    upstream_program, write_json,
)

STUDY = REPO / "results/tco_official_7scenes_a40_v1"
INPUT_AUDIT = REPO / "results/tco_official_7scenes_v1/input_audit.json"
READOUTS = {"point_head": "pred_pts", "predicted_depth_and_camera": "depth_pred_pts"}
DISTANCES = ("Acc-mean", "Comp-mean")
PAPER = ("https://openaccess.thecvf.com/content/CVPR2026/papers/"
         "Zhou_Learning_3D_Reconstruction_with_Priors_in_Test_Time_CVPR_2026_paper.pdf#page=6")
VERSIONS = {"numpy": np.__version__, "scipy": scipy.__version__, "open3d": o3d.__version__,
            "omp_num_threads": os.environ["OMP_NUM_THREADS"]}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def wait_for(path, deadline):
    while not path.exists() and time.time() < deadline:
        time.sleep(1)
    return read(path)


def score_sequence(task):
    sequence, pin, predictions, output, deadline = task
    frames = pin["frames"]
    prediction_path = predictions / f"{sequence}.npz"
    receipt = wait_for(prediction_path.with_suffix(".json"), deadline)
    prediction_hash = file_sha256(prediction_path)
    if receipt["input_file_sha256"] != pin["model_sha256"] or receipt["prediction_sha256"] != prediction_hash:
        raise ValueError(f"Changed inference input or prediction: {sequence}")
    gt_path = DATA_ROOT / f"{sequence}.npz"
    gt_hash = file_sha256(gt_path)
    if gt_hash != pin["gt_sha256"]:
        raise ValueError(f"Changed official ground truth: {sequence}")
    tco_path = STUDY / "scores/40" / sequence / "TCO40/attempt01.json"
    tco = read(tco_path)
    matching = {"frames": frames, "input_file_sha256": pin["model_sha256"],
                "ground_truth_sha256": gt_hash, "upstream_revision": REVISION, **VERSIONS}
    if any(tco.get(key) != value for key, value in matching.items()):
        raise ValueError(f"A40 TCO40 score differs in inputs or evaluator: {sequence}")
    provenance = dict(matching, sequence=sequence, predictions_sha256=prediction_hash,
                      tco40_score_sha256=file_sha256(tco_path))
    result_path = output / "scores" / f"{sequence}.json"
    if result_path.exists():
        cached = read(result_path)
        if cached["provenance"] == provenance:
            return cached
    program = upstream_program()
    metrics = {"TCO40": tco["metrics"]}
    registration = {}
    with np.load(prediction_path, allow_pickle=False) as pred, np.load(gt_path, allow_pickle=False) as gt:
        if (pred["ind"].tolist() != frames or gt["ind"].tolist() != frames
                or pred["input_file_sha256"].item() != pin["model_sha256"]):
            raise ValueError(f"Prediction or ground truth disagrees on official input: {sequence}")
        for label, key in READOUTS.items():
            points = pred[key]
            if points.dtype != np.float32:
                raise ValueError(f"Expected float32 {label} at {sequence}")
            metrics[label], registration[label] = score(
                points, gt["pointclouds"], gt["valid_mask"], frames, program)
    result = dict(provenance=provenance, metrics=metrics, registration=registration)
    write_json(result_path, result)
    print(f"Scored {sequence}", flush=True)
    return result


def room_bootstrap(rows):
    rooms = defaultdict(list)
    for row in rows:
        rooms[row["provenance"]["sequence"].split("/")[0]].append(row["metrics"])
    groups = [rooms[key] for key in sorted(rooms)]
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(groups), size=(10000, len(groups)))
    intervals = {}
    for baseline in READOUTS:
        intervals[baseline] = {}
        for key in DISTANCES:
            adapted = np.array([sum(metrics["TCO40"][key] for metrics in group) for group in groups])
            frozen = np.array([sum(metrics[baseline][key] for metrics in group) for group in groups])
            reductions = 100 * (1 - adapted[indices].sum(axis=1) / frozen[indices].sum(axis=1))
            intervals[baseline][key] = np.percentile(reductions, [2.5, 97.5]).tolist()
    return {"cluster": "room", "clusters": len(groups), "resamples": len(indices), "seed": 42,
            "method": "Paired room resampling with replacement, weighting sampled recordings equally",
            "percentile_95_interval_for_reduction_pct": intervals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--wait-seconds", type=int, default=0, help="Allow overlapping GPU inference")
    args = parser.parse_args()
    frame_map = read(FRAME_MAP)
    manifest = STUDY / "model_packets.json"
    receipt_path = args.predictions / "inference.json"
    deadline = time.time() + args.wait_seconds
    pins = {entry["sequence"]: entry for entry in read(INPUT_AUDIT)["sequences"]}
    tasks = []
    for sequence, frames in frame_map.items():
        pin = pins[sequence]
        if [frame["id"] for frame in pin["frames"]] != frames:
            raise ValueError(f"Input audit differs from the authors' frame map: {sequence}")
        tasks.append((sequence, dict(pin, frames=frames), args.predictions, args.output, deadline))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(score_sequence, tasks))
    inference = wait_for(receipt_path, deadline)
    execution = read(STUDY / "execution.json")
    if (inference["model"] != "vggt.models.vggt.VGGT" or inference["inputs"] != ["images"]
            or inference["optimizer_updates"] != 0 or inference["autocast"] != "torch.bfloat16"
            or inference["packet_manifest_sha256"] != file_sha256(manifest)
            or inference["checkpoint_sha256"] != execution["checkpoint_sha256"]
            or set(inference["sequences"]) != set(frame_map)):
        raise ValueError("Inference receipt differs from the full frozen VGGT protocol")
    for row in rows:
        claim = row["provenance"]
        sequence = claim["sequence"]
        if (inference["sequences"][sequence]["prediction_sha256"] != claim["predictions_sha256"]
                or inference["sequences"][sequence]["input_file_sha256"] != claim["input_file_sha256"]):
            raise ValueError(f"Completed receipt differs from per-recording input or export: {sequence}")
    method_keys = ["TCO40", *READOUTS]
    means = {method: {key: fmean(row["metrics"][method][key] for row in rows) * 1000
                      for key in DISTANCES} for method in method_keys}
    published = {"Acc-mean": 46.0, "Comp-mean": 57.0}
    reduction = {baseline: {key: 100 * (1 - means["TCO40"][key] / baseline_values[key])
                            for key in DISTANCES}
                 for baseline, baseline_values in [("published_VGGT", published),
                                                  *((label, means[label]) for label in READOUTS)]}
    summary = {
        "recordings": len(rows), "views": sum(map(len, frame_map.values())),
        "mean_distances_mm_with_equal_recording_weight": means,
        "tco40_reduction_pct": reduction,
        "room_cluster_bootstrap": room_bootstrap(rows),
        "published_vggt_table_3_mm": published,
        "published_tco_vggt_table_3_mm": {"Acc-mean": 20.0, "Comp-mean": 26.0},
        "published_source": PAPER,
        "aggregation": "Arithmetic mean of per-recording mean errors",
        "scoring_revision": REVISION,
        "scoring_versions": VERSIONS,
        "frozen_inference_receipt_sha256": file_sha256(receipt_path),
        "frozen_inference": {key: value for key, value in inference.items() if key != "sequences"},
        "adapted_inference_gpu": execution["gpu_admission"]["gpu"],
        "tco40_profile": "Primary common retained taps, first attempt",
        "per_recording": {row["provenance"]["sequence"]: row["metrics"] for row in rows},
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "per_recording"}, indent=2))


if __name__ == "__main__":
    main()
