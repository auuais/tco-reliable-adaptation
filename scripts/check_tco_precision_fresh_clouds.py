"""Remeasure two locked seed-7 pairs with a separate point-cloud distance routine."""

import argparse
import hashlib
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import open3d as o3d


STUDY = "tco_precision_fresh_sites_v1"
ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "results" / STUDY
SCRATCH = Path("E:/ResearchData/TCO")
ENDPOINTS = ("accuracy_mm", "completeness_mm")
DISTANCE_TOLERANCE_MM = 1e-4
RELATIVE_SCALE_TOLERANCE = 2e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arrays(path, expected_file, expected_arrays, rename=None):
    require(sha(path) == expected_file, f"Unexpected archive digest for {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    named = data if rename is None else {name: data[key] for name, key in rename.items()}
    digest = hashlib.sha256()
    for name, value in sorted(named.items()):
        digest.update(repr((name, value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes(order="C"))
    require(digest.hexdigest() == expected_arrays, f"Unexpected decoded array digest for {path.name}")
    return data


def prediction(scratch, job, expected_receipt, expected_prediction):
    directory = scratch / "fits" / job["id"]
    matching = [path for path in directory.glob("attempt_*/model/complete.json") if sha(path) == expected_receipt]
    require(len(matching) == 1, f"Expected one admitted fit receipt for {job['id']}")
    path, = matching
    record = read(path)
    require(all(key in record and record[key] == value for key, value in job.items()), f"Fit identity mismatch for {job['id']}")
    require(record["predictions_sha256"] == expected_prediction, f"Prediction link mismatch for {job['id']}")
    pred = arrays(path.with_name("prediction.npz"), expected_prediction, record["output_sha256"])
    readout = arrays(path.with_name("readouts.npz"), record["readouts_sha256"], record["readouts_array_sha256"])
    require(np.array_equal(pred["canonical"], readout["canonical_native"]), f"Native cloud mismatch for {job['id']}")
    return pred


def camera_center(extrinsics):
    rotations = extrinsics[:, :3, :3].transpose(0, 2, 1)
    return -(rotations @ extrinsics[:, :3, 3:4])[:, :, 0]


def frozen_baseline_scale(supplied_extrinsics, frozen_extrinsics):
    pairs = np.triu_indices(5, 1)
    supplied = camera_center(supplied_extrinsics.astype(np.float32))
    frozen = camera_center(frozen_extrinsics.reshape(5, -1, 4).astype(np.float32))
    prior_distance = np.linalg.norm(supplied[pairs[0]] - supplied[pairs[1]], axis=1)
    frozen_distance = np.linalg.norm(frozen[pairs[0]] - frozen[pairs[1]], axis=1)
    good = (prior_distance > 1e-6) & (frozen_distance > 1e-6)
    ratios = prior_distance[good] / frozen_distance[good]
    ratios = ratios[np.isfinite(ratios)]
    require(len(ratios) >= 2, "Frozen gauge lacks two valid camera baseline ratios")
    return float(np.median(ratios)), len(ratios)


def normalize(current, anchor):
    a, b = (x.astype(np.float64) for x in (current, anchor))
    require(a.shape == b.shape, "Adapted and frozen depth layouts differ")
    good = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    require(good.any(), "No positive finite depth agreement support")
    ratio = float(np.median(a[good] / b[good]))
    return np.asarray(a / ratio, dtype=anchor.dtype), ratio, int(good.sum()), int(good.size)


def supplied_points(depth, extrinsics, intrinsics, mask, scale):
    """Unproject the original pixel coordinates with the registered FP32 operation order."""
    result = []
    for z, w2c, k, support in zip(depth.reshape(mask.shape), extrinsics, intrinsics, mask, strict=True):
        v, u = np.nonzero(support)
        axial = (z[v, u] * np.float32(scale)).astype(np.float32)
        camera = np.column_stack(((u.astype(np.float32) - k[0, 2]) * axial / k[0, 0],
                                  (v.astype(np.float32) - k[1, 2]) * axial / k[1, 1], axial))
        rotation = w2c[:3, :3]
        centre = -(rotation.T @ w2c[:3, 3])
        result.append(camera @ rotation + centre)
    return np.concatenate(result, axis=0)


def similarity(pred, reference):
    pred_mean, ref_mean = pred.mean(axis=0), reference.mean(axis=0)
    pred_shifted, ref_shifted = pred - pred_mean, reference - ref_mean
    covariance = ref_shifted.T @ pred_shifted / len(pred)
    left, singular, right = np.linalg.svd(covariance)
    correction = np.ones(3)
    if np.linalg.det(left) * np.linalg.det(right) < 0:
        correction[-1] = -1
    rotation = (left * correction) @ right
    scale = (singular @ correction) / np.sum(pred_shifted ** 2, axis=1).mean()
    translation = ref_mean - scale * (rotation @ pred_mean)
    return scale * np.einsum("nj,ij->ni", pred, rotation) + translation, float(scale)


def measure(prediction_points, reference_points, reference_cloud, official):
    require(prediction_points.shape == reference_points.shape and np.isfinite(prediction_points).all(),
            "Masked prediction geometry is invalid")
    aligned, scale = similarity(prediction_points, reference_points)
    pred_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(aligned))
    registration = o3d.pipelines.registration
    icp = registration.registration_icp(pred_cloud, reference_cloud, 0.1, np.eye(4),
                                       registration.TransformationEstimationPointToPoint())
    pred_cloud.transform(icp.transformation)
    accuracy = 1000 * np.asarray(pred_cloud.compute_point_cloud_distance(reference_cloud)).mean()
    completeness = 1000 * np.asarray(reference_cloud.compute_point_cloud_distance(pred_cloud)).mean()
    measured = dict(accuracy_mm=float(accuracy), completeness_mm=float(completeness),
                    align_scale=scale, valid_points=len(reference_points))
    deltas = {key: measured[key] - official[key] for key in (*ENDPOINTS, "align_scale", "valid_points")}
    agrees = (deltas["valid_points"] == 0 and abs(deltas["align_scale"]) <= RELATIVE_SCALE_TOLERANCE * official["align_scale"]
              and all(abs(deltas[key]) <= DISTANCE_TOLERANCE_MM for key in ENDPOINTS))
    return dict(agrees=agrees, measured=measured, official={key: official[key] for key in measured},
                delta=deltas, icp_fitness=float(icp.fitness), icp_inlier_rmse_m=float(icp.inlier_rmse))


def check_site(row, plan, manifest_sha, scratch, prep):
    slug = row["slug"]
    packet = arrays(prep / "model" / (slug + ".npz"), row["input_file_sha256"], row["input_sha256"],
                    {"rgb": "images", "poses": "extrs", "intrinsics": "intrs"})
    reference = arrays(prep / "reference" / (slug + ".npz"), row["reference_file_sha256"], row["reference_sha256"],
                       {"surface": "pointclouds", "mask": "valid_mask"})
    mask, points = reference["valid_mask"], reference["pointclouds"]
    counts = mask.sum(axis=(1, 2)).tolist()
    require(mask.dtype == np.bool_ and counts == row["reference_pixels_per_frame"], "Fixed mask count does not match roster")
    reference_points = points[mask]
    reference_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(reference_points))
    frozen_path = scratch / "scores" / f"{slug}_frozen.json"
    frozen_score = read(frozen_path)
    frozen_spec = frozen_score["spec"]
    require(frozen_spec["row"] == row and frozen_spec["manifest_sha256"] == manifest_sha, "Frozen score link mismatch")
    frozen = prediction(scratch, frozen_spec["job"], frozen_spec["model_receipt_sha256"], frozen_score["prediction_sha256"])
    admitted_scale = frozen_score["normalization"]["frozen_depth_to_rig_scale"]
    rebuilt_scale, pairs = frozen_baseline_scale(packet["extrs"], frozen["extrinsics"])
    require(abs(rebuilt_scale / admitted_scale - 1) <= RELATIVE_SCALE_TOLERANCE, "Recomputed frozen scale differs from receipt")
    official_frozen_sha = sha(frozen_path)
    arms = {}
    for arm in plan["arms"]:
        job_id = f"{slug}_7_original_{arm}"
        path = scratch / "scores" / f"{job_id}.json"
        official = read(path)
        spec = official["spec"]
        require(spec["row"] == row and spec["manifest_sha256"] == manifest_sha
                and spec["baseline_sha256"] == official_frozen_sha and spec["frozen_job"] == frozen_spec["job"]
                and spec["frozen_receipt_sha256"] == frozen_spec["model_receipt_sha256"]
                and official["frozen_prediction_sha256"] == frozen_score["prediction_sha256"], "Score provenance does not match roster/frozen fit")
        job = spec["job"]
        require((job["id"], job["slug"], job["arm"], job["role"], job["seed"], job["steps"], job["origin_m"])
                == (job_id, slug, arm, "primary", 7, 10, [0, 0, 0]), f"Unexpected fit for {job_id}")
        adapted = prediction(scratch, job, spec["model_receipt_sha256"], official["prediction_sha256"])
        depth, ratio, valid, size = normalize(adapted["depth"], frozen["depth"])
        norm = official["normalization"]
        require((norm["frozen_depth_to_rig_scale"], norm["positive_finite_paired_pixels"], norm["packet_pixels"])
                == (admitted_scale, valid, size) and np.isclose(ratio, norm["median_adapted_to_frozen_ratio"], rtol=1e-12, atol=0),
                f"Depth normalization differs for {job_id}")
        native = measure(adapted["canonical"][mask], reference_points, reference_cloud, official["scores"]["native"])
        normalized = supplied_points(depth, packet["extrs"], packet["intrs"], mask, admitted_scale)
        common = measure(normalized, reference_points, reference_cloud, official["scores"]["full_supplied_normalized"])
        arms[arm] = dict(id=job_id, official_score_sha256=sha(path), fit_receipt_sha256=spec["model_receipt_sha256"],
                         prediction_sha256=official["prediction_sha256"], positive_finite_paired_pixels=valid,
                         paired_depth_packet_pixels=size, recomputed_median_adapted_to_frozen_ratio=ratio,
                         readouts=dict(native=native, full_supplied_normalized=common))
        print(row["room"], arm, native["delta"], common["delta"], flush=True)
    return dict(dataset=row["dataset"], site_rank=row["site_rank"], room=row["room"], reference_pixels_per_frame=counts,
                frozen_score_sha256=official_frozen_sha, frozen_fit_receipt_sha256=frozen_spec["model_receipt_sha256"],
                frozen_prediction_sha256=frozen_score["prediction_sha256"], rig_baseline_pairs=pairs,
                official_frozen_depth_to_rig_scale=admitted_scale, recomputed_frozen_depth_to_rig_scale=rebuilt_scale, arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=SCRATCH / "runs" / STUDY)
    parser.add_argument("--prep", type=Path, default=SCRATCH / "preparation" / STUDY)
    parser.add_argument("--output", type=Path, default=PUBLIC / "cloud_crosscheck.json")
    args = parser.parse_args()
    plan_path, roster_path = ROOT / "manifests" / (STUDY + ".json"), PUBLIC / "fresh_packets.json"
    plan, roster = read(plan_path), read(roster_path)
    manifest_sha = sha(plan_path)
    selected = [row for row in roster["rooms"] if row["site_rank"] == 1]
    require(len(selected) == 2 and {row["dataset"] for row in selected} == set(plan["domains"]), "Missing domain rank-1 site")
    sites = [check_site(row, plan, manifest_sha, args.scratch, args.prep) for row in selected]
    readouts = [row for site in sites for arm in site["arms"].values() for row in arm["readouts"].values()]
    result = dict(study=STUDY, matches_all=all(row["agrees"] for row in readouts), compared_readouts=len(readouts),
                  matched_readouts=sum(row["agrees"] for row in readouts),
                  max_absolute_endpoint_delta_mm=max(abs(row["delta"][key]) for row in readouts for key in ENDPOINTS),
                  endpoint_tolerance_mm=DISTANCE_TOLERANCE_MM, relative_scale_tolerance=RELATIVE_SCALE_TOLERANCE,
                  registration_sha256=manifest_sha, roster_sha256=sha(roster_path), seed=7, role="primary", sites=sites,
                  versions=dict(numpy=np.__version__, open3d=o3d.__version__),
                  shared=["Admitted native, adapted, frozen and supplied arrays with fixed original reference mask",
                          "Published frozen scale after independent numerical verification",
                          "Open3D rigid point-to-point ICP with the registered 0.1 m cutoff and default criteria"],
                  independent=["File and named-array hash checks, fixed support count, baseline ratios and depth median",
                               "NumPy FP32 pinhole unprojection and paired-point similarity fit",
                               "Open3D point-cloud distance search in both directions, versus the official SciPy KDTree means"])
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    require(result["matches_all"], "One or more readouts exceeded the parity tolerance")


if __name__ == "__main__":
    main()
