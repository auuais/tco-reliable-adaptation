"""Freeze, replay model-only depth consensus, then evaluate the ten transfer pairs."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_packed_depth_consensus import readout

STUDY = "tco_packed_depth_consensus_v1"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = ROOT / "reports" / STUDY
COHORTS = ("7scenes", "eth3d")
ERRORS = ("accuracy_mm", "completeness_mm")
METHOD = ROOT / "scripts/tco_packed_depth_consensus.py"
EVALUATOR = ROOT / "third_party/TCO/evaluation/mv_recon/utils.py"
PROTOCOL = PUBLIC / "protocol.json"
MODEL_SEAL = PUBLIC / "model_only.json"


def signature(arrays):
    """Match the archived input and readout digest convention."""
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        value = np.ascontiguousarray(value)
        digest.update(repr((name, value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def sources():
    for cohort in COHORTS:
        stem = f"tco_ten_transfer_210_v1_{cohort}"
        registration = ROOT / "manifests" / f"{stem}.json"
        predictions = ROOT / "results" / stem / "model_predictions.json"
        record, published = read(registration), read(predictions)
        if published["registration_sha256"] != sha(registration):
            raise ValueError(f"Invalid archived registration chain for {cohort}")
        for job, prediction in zip(record["jobs"], published["rows"]):
            if any(prediction.get(key) != value for key, value in job.items()):
                raise ValueError(f"Invalid model row for {job['id']}")
            if job["arm"] == "PackedStorage10":
                if prediction["status"] != "completed":
                    raise ValueError(f"Missing Packed prediction for {job['id']}")
                yield cohort, job, prediction, Path(record["packets"]), stem, registration, predictions


def pinned():
    sources_pin = {}
    for *_, registration, predictions in sources():
        for path in (registration, predictions):
            sources_pin[path.relative_to(ROOT).as_posix()] = sha(path)
    return {**sources_pin, **{path.relative_to(ROOT).as_posix(): sha(path)
            for path in (Path(__file__).resolve(), METHOD, EVALUATOR)}}


def freeze():
    rows = [dict(cohort=c, room=j["room"], seed=j["seed"], candidate_source_id=j["id"],
                 input_sha256=j["input_sha256"], reference_sha256=j["reference_sha256"],
                 source_predictions_sha256=p["predictions_sha256"], source_receipt_sha256=p["receipt_sha256"],
                 source_readouts_sha256=p["readouts_sha256"]) for c, j, p, *_ in sources()]
    if len(rows) != 10 or len({(r["cohort"], r["room"]) for r in rows}) != 10:
        raise ValueError("Expected all ten pre-existing transfer pairs")
    seal(PROTOCOL, dict(study=STUDY, frozen_utc=datetime.now(timezone.utc).isoformat(), roster=rows, pins=pinned(),
         candidate="One simultaneous robust axial depth update from sealed PackedStorage10 depths and supplied world-to-camera pinhole cameras. Use Packed final scale. Sample donor inverse depth bilinearly; accept forward and reverse depth agreements within log1p(0.08) and return within 2 px. Require at least two accepted donors within log1p(0.02) of their median log-depth update. Apply half of the median update, capped at log1p(0.02), without dropping points.",
         study_type="Retrospective method screen on the entire pre-existing paired roster. One seed per scene.",
         metric="Registered Umeyama followed by 0.1m point-to-point ICP and mean nearest-neighbor errors with the same reference masks; require Packed reproduction within 0.02mm before candidate scoring.",
         timing="Single-thread wall time from in-memory FP32 arrays through CPU candidate consensus and final ray update; includes all 20 reprojections and diagnostics, excludes model inference, input/output and reference scoring.",
         inference_inputs="PackedStorage10 depth, own final depth scale and supplied pose/intrinsics with the standard supplied point map. The generation stage does not open reference or Full10 artifacts.",
         success_rule="Require at least 1% lower equal-scene mean candidate/Packed error in both directions in each dataset, no increase in the count of scenes with either error more than 5% above Full10 in either dataset, no degradation above 2% versus Packed in either error on scenes where Packed was within 5% of Full10 in both errors, and median additional CPU readout time at most 1 second.",
         rental_compute_usd=0))
    print(sha(PROTOCOL), flush=True)


def load_npz(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Changed sealed file {path}")
    with np.load(path, allow_pickle=False) as packet:
        return dict(packet)


def verify_model(packet, job):
    relevant = dict(rgb=packet["images"], poses=packet["extrs"], intrinsics=packet["intrs"])
    if signature(relevant) != job["input_sha256"]:
        raise ValueError(f"Decoded model packet changed for {job['id']}")


def predict():
    rows = []
    for cohort, job, archived, packets, stem, *_ in sources():
        model = load_npz(packets / "model" / (job["slug"] + ".npz"), job["input_file_sha256"])
        verify_model(model, job)
        directory = ROOT / "reports" / stem / "cases" / archived["attempt_path"] / "model"
        receipt_path = directory / "complete.json"
        if sha(receipt_path) != archived["receipt_sha256"]:
            raise ValueError(f"Changed model receipt for {job['id']}")
        receipt = read(receipt_path)
        prediction = load_npz(directory / "prediction.npz", archived["predictions_sha256"])
        maps = load_npz(directory / "readouts.npz", archived["readouts_sha256"])
        if signature(prediction) != receipt["output_sha256"] or signature(maps) != receipt["readouts_array_sha256"]:
            raise ValueError(f"Decoded model result changed for {job['id']}")
        points = maps["canonical_supplied"]
        final_scale = receipt["final_predicted_scale"]["scale"]
        start = perf_counter()
        depth = prediction["depth"].reshape(points.shape[:-1]) * np.float32(final_scale)
        refined, diagnostics = readout(depth, model["extrs"], model["intrs"], points)
        elapsed = perf_counter() - start
        target = PRIVATE / "predictions" / (job["id"] + ".npy")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if not np.array_equal(np.load(target, allow_pickle=False), refined):
                raise ValueError(f"Existing candidate differs for {job['id']}")
        else:
            np.save(target, refined, allow_pickle=False)
        rows.append(dict(cohort=cohort, room=job["room"], id=job["id"], seal_sha256=sha(target),
                         valid_raster_points=int(depth.size), final_scale=final_scale,
                         source_readout_sha256=archived["readouts_sha256"], elapsed_seconds=elapsed,
                         per_view=diagnostics))
        print(job["id"], round(elapsed, 3), [d["changed_pixels"] for d in diagnostics], flush=True)
    seal(MODEL_SEAL, dict(protocol_sha256=sha(PROTOCOL), rows=rows))


def metric(points, truth, mask, seed):
    import open3d as o3d
    from evaluation.mv_recon.utils import umeyama

    if points.shape != truth.shape or mask.shape != points.shape[:-1] or points.dtype != np.float32:
        raise ValueError("Invalid FP32 scoring point map")
    scale, rotation, translation = umeyama(points[mask].T, truth[mask].T)
    aligned = scale * np.einsum("nhwj,ij->nhwi", points, rotation) + translation.T
    predicted = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(aligned[mask]))
    reference = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(truth[mask]))
    if hasattr(o3d.utility, "random"):
        o3d.utility.random.seed(seed)
    registration = o3d.pipelines.registration
    transform = registration.registration_icp(predicted, reference, .1, np.eye(4),
                                               registration.TransformationEstimationPointToPoint())
    predicted.transform(transform.transformation)
    distances = [np.asarray(left.compute_point_cloud_distance(right))
                 for left, right in ((predicted, reference), (reference, predicted))]
    if any(values.shape != (int(mask.sum()),) or not np.isfinite(values).all() for values in distances):
        raise ValueError("Incomplete scores")
    return dict(zip(ERRORS, (1000 * float(values.mean()) for values in distances)))


def score():
    sys.path.insert(0, str(ROOT / "third_party/TCO"))
    model_seal = read(MODEL_SEAL)
    if model_seal["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("Model-only outputs do not match frozen method")
    archived_rows = {}
    for cohort in COHORTS:
        directory = ROOT / "results" / f"tco_ten_transfer_210_v1_{cohort}"
        archive = read(directory / "rows.json")
        if archive["predictions_manifest_sha256"] != sha(directory / "model_predictions.json"):
            raise ValueError(f"Broken comparison chain for {cohort}")
        archived_rows.update({row["id"]: row for row in archive["rows"]})
    for (cohort, job, archived, packets, stem, *_), outcome in zip(sources(), model_seal["rows"]):
        target = PRIVATE / "predictions" / (job["id"] + ".npy")
        if outcome["id"] != job["id"] or sha(target) != outcome["seal_sha256"]:
            raise ValueError(f"Candidate prediction changed for {job['id']}")
        row_path = PUBLIC / "scene_scores" / (job["id"] + ".json")
        if row_path.exists():
            cached = read(row_path)
            if cached["model_only_sha256"] != sha(MODEL_SEAL):
                raise ValueError("Stale candidate score")
            continue
        published = archived_rows[job["id"]]["geometry"]["supplied"]
        reference = load_npz(packets / "reference" / (job["slug"] + ".npz"), job["reference_file_sha256"])
        truth, mask = reference["pointclouds"], reference["valid_mask"]
        if signature(dict(surface=truth, mask=mask)) != job["reference_sha256"] or int(mask.sum()) != published["valid_points"]:
            raise ValueError(f"Reference support changed for {job['id']}")
        path = ROOT / "reports" / stem / "cases" / archived["attempt_path"] / "model/readouts.npz"
        points = load_npz(path, archived["readouts_sha256"])["canonical_supplied"]
        reproduced = metric(points, truth, mask, job["seed"])
        difference = max(abs(reproduced[k] - published[k]) for k in ERRORS)
        if difference > .02:
            raise ValueError(f"Packed replay differs by {difference:.6f} mm for {job['id']}")
        measured = metric(np.load(target, allow_pickle=False), truth, mask, job["seed"])
        result = dict(outcome, valid_reference_points=int(mask.sum()), candidate=measured,
                      packed={k: published[k] for k in ERRORS}, packed_reproduced=reproduced,
                      maximum_replay_difference_mm=difference, model_only_sha256=sha(MODEL_SEAL),
                      open3d_version=sys.modules["open3d"].__version__)
        seal(row_path, result)
        print(job["id"], measured, flush=True)


def summarize(comparison):
    model_seal = read(MODEL_SEAL)
    rows = [read(PUBLIC / "scene_scores" / (row["id"] + ".json")) for row in model_seal["rows"]]
    full_rows = read(comparison)
    if isinstance(full_rows, dict):
        full_rows = full_rows["rows"]
    controls = {(r["dataset"], r["scene"], r["seed"]): r for r in full_rows}
    for row, frozen in zip(rows, read(PROTOCOL)["roster"]):
        label = {"7scenes": "7-Scenes", "eth3d": "ETH3D"}[row["cohort"]]
        full = controls[label, row["room"], 7]
        if any(full[key] != frozen[key] for key in ("input_sha256", "reference_sha256")):
            raise ValueError("Full10 control does not match the predeclared packet")
        row["full"] = {k: float(full["tco10_" + k]) for k in ERRORS}
        row["full_geometry_gpu"] = full["tco10_geometry_gpu"]
        row["full_receipt_sha256"] = full["tco10_model_receipt_sha256"]
        for name, numerator, denominator in (("packed_vs_full", "packed", "full"),
                                             ("candidate_vs_packed", "candidate", "packed"),
                                             ("candidate_vs_full", "candidate", "full")):
            row[name] = {k: 100 * (row[numerator][k] / row[denominator][k] - 1) for k in ERRORS}
    summary = {}
    for cohort in COHORTS:
        subset = [row for row in rows if row["cohort"] == cohort]
        mean_deltas = {name: {k: mean(row[name][k] for row in subset) for k in ERRORS}
                       for name in ("packed_vs_full", "candidate_vs_packed", "candidate_vs_full")}
        flags = {name: [r["room"] for r in subset if max(r[name].values()) > 5]
                 for name in ("packed_vs_full", "candidate_vs_full")}
        good = [row for row in subset if row["room"] not in flags["packed_vs_full"]]
        harmed = [r["room"] for r in good if max(r["candidate_vs_packed"].values()) > 2]
        summary[cohort] = dict(equal_scene_mean_change_percent=mean_deltas, scenes_gt_5pct_vs_full=flags,
                               good_packed_scenes=[r["room"] for r in good],
                               good_packed_scenes_harmed_gt_2pct=harmed)
    elapsed = median(row["elapsed_seconds"] for row in rows)
    succeeds = elapsed <= 1 and all(
        max(s["equal_scene_mean_change_percent"]["candidate_vs_packed"].values()) <= -1
        and len(s["scenes_gt_5pct_vs_full"]["candidate_vs_full"]) <= len(s["scenes_gt_5pct_vs_full"]["packed_vs_full"])
        and not s["good_packed_scenes_harmed_gt_2pct"] for s in summary.values())
    seal(PUBLIC / "results.json", dict(protocol_sha256=sha(PROTOCOL), model_only_sha256=sha(MODEL_SEAL),
         comparison_sha256=sha(comparison), rows=rows, summary=summary,
         median_additional_cpu_seconds=elapsed, passed_frozen_rule=succeeds, rental_compute_usd=0))
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "predict", "score", "summarize"))
    parser.add_argument("--comparison", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
        return
    if read(PROTOCOL)["pins"] != pinned():
        raise ValueError("Code or archive changed after protocol freeze")
    if args.stage == "predict":
        predict()
    elif args.stage == "score":
        score()
    elif args.comparison is not None:
        summarize(args.comparison)
    else:
        parser.error("summarize requires --comparison")


if __name__ == "__main__":
    main()
