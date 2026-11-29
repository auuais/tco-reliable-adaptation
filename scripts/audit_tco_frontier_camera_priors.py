"""Compare sealed camera predictions with their matched supplied camera packets."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_components import camera_centres
from tco_frontier_score_snapshot import snapshot


PUBLIC = ROOT / "results/tco_frontier_v1"
PRIVATE = ROOT / "reports/tco_frontier_v1"
ARCHIVES = (ROOT / "reports/tco_fixed_camera_cache10_v1/archive",
            Path("E:/ResearchData/TCO/research_results/tco_fixed_camera_cache10_v1/archive"))
DATA = Path("E:/ResearchData/TCO/data")
INVENTORY = ROOT / "results/tco_fixed_camera_cache10_v1/archive_inventory.json"
ASSET_HASHES = ROOT / "manifests/tco_full40_recompute_locked_v1.json"
REGISTER = ROOT / "manifests/tco_frontier_40step_jobs.json"
TEN_ANCHOR = PUBLIC / "four_arm_pareto/comparison.json"
SEEDS = (17, 117, 1017)
PAIR = np.triu_indices(5, 1)
IDENTITY = ("dataset", "room", "frames", "input_sha256", "reference_sha256")
ARMS = {"Full10": "stage1_gpu", "PackedStorage10": "depth_storage",
        "Full40": "forty_step", "PackedStorage40": "forty_step"}


def finite_pose(value):
    pose = np.asarray(value, dtype=np.float64)
    if pose.ndim == 4 and pose.shape[0] == 1:
        pose = pose[0]
    if (pose.shape not in ((5, 3, 4), (5, 4, 4)) or not np.isfinite(pose).all() or
            pose.shape[-2] == 4 and not np.allclose(pose[:, 3], [0, 0, 0, 1], atol=1e-7, rtol=0)):
        raise ValueError("Expected five finite world-to-camera matrices with Euclidean bottom rows")
    rot = pose[:, :3, :3]
    orthogonality = np.linalg.norm(rot @ rot.transpose(0, 2, 1) - np.eye(3), axis=(1, 2))
    det = np.linalg.det(rot)
    if np.max(orthogonality) > 0.005 or np.max(abs(det - 1)) > 0.005:
        raise ValueError("Invalid camera rotations")
    return pose[:, :3], dict(orthogonality_frobenius=orthogonality.tolist(),
                             rotation_determinants=det.tolist())


def finite_intrinsics(value, raster):
    k = np.asarray(value, dtype=np.float64)
    if k.shape == (1, 5, 3, 3):
        k = k[0]
    h, w = raster
    if (k.shape != (5, 3, 3) or not np.isfinite(k).all() or
            not np.allclose(k[:, 2], [0, 0, 1], rtol=0, atol=1e-7) or
            np.any(k[:, (0, 1), (0, 1)] <= 0) or np.any(k[:, :2, 2] < 0) or
            np.any(k[:, :2, 2] >= [w, h])):
        raise ValueError("Invalid focal lengths, pinhole row, or principal point")
    return k


def angle_between(left, right):
    sine = np.linalg.norm(np.cross(left, right), axis=-1)
    cosine = np.sum(left * right, axis=-1)
    return np.rad2deg(np.arctan2(sine, cosine))


def rotation_angles(value):
    skew = np.stack((value[:, 2, 1] - value[:, 1, 2], value[:, 0, 2] - value[:, 2, 0],
                     value[:, 1, 0] - value[:, 0, 1]), axis=-1)
    cosine = (np.trace(value, axis1=1, axis2=2) - 1) / 2
    return np.rad2deg(np.arctan2(np.linalg.norm(skew, axis=1) / 2, cosine))


def camera_differences(prediction, supplied, frames, raster):
    poses, pred_k = prediction
    reference_poses, ref_k = supplied
    poses, sanity = finite_pose(poses)
    reference_poses, _ = finite_pose(reference_poses)
    pred_k, ref_k = (finite_intrinsics(k, raster) for k in (pred_k, ref_k))
    i, j = PAIR
    centres, reference_centres = camera_centres(poses), camera_centres(reference_poses)
    baselines = centres[j] - centres[i]
    reference_baselines = reference_centres[j] - reference_centres[i]
    length = np.linalg.norm(baselines, axis=1)
    reference_length = np.linalg.norm(reference_baselines, axis=1)
    if np.any(length <= 1e-6) or np.any(reference_length <= 1e-6):
        raise ValueError("Unobservable direction or length on a camera pair")
    ratios = reference_length / length
    linear_scale = np.median(ratios)
    relative_length = linear_scale * length / reference_length - 1
    r, expected_r = poses[:, :3, :3], reference_poses[:, :3, :3]
    relative_r = r[j] @ r[i].transpose(0, 2, 1)
    expected_relative_r = expected_r[j] @ expected_r[i].transpose(0, 2, 1)
    rotations = rotation_angles(relative_r @ expected_relative_r.transpose(0, 2, 1))
    directions = np.stack([angle_between((r[endpoint] @ baselines[..., None])[..., 0],
                                          (expected_r[endpoint] @ reference_baselines[..., None])[..., 0])
                           for endpoint in (i, j)], axis=1)

    # Align only the centers by their best proper rotation. This diagnostic
    # lets camera orientation errors affect the two endpoint angles above,
    # while keeping them out of this center-only angle.
    centered = centres - centres.mean(0)
    reference_centered = reference_centres - reference_centres.mean(0)
    u, _, vt = np.linalg.svd(reference_centered.T @ centered)
    u[:, -1] *= np.linalg.det(u @ vt)
    q = u @ vt
    center_angles = angle_between(baselines @ q.T, reference_baselines)
    center_rmse = np.sqrt(np.mean(np.sum((linear_scale * centered @ q.T - reference_centered) ** 2, axis=1)))

    f, f_ref = [matrix[:, (0, 1), (0, 1)] for matrix in (pred_k, ref_k)]
    principal_error = pred_k[:, :2, 2] - ref_k[:, :2, 2]
    h, w = raster
    per_pair = [dict(frames=[frames[a], frames[b]], supplied_length_m=float(reference_length[k]),
                     predicted_length=float(length[k]), required_depth_multiplier=float(ratios[k]),
                     relative_rotation_error_deg=float(rotations[k]),
                     camera_local_direction_error_deg=directions[k].tolist(),
                     center_aligned_direction_error_deg=float(center_angles[k]),
                     scaled_length_error_pct=float(100 * relative_length[k]))
                for k, (a, b) in enumerate(zip(i, j))]
    intrinsics = dict(predicted_focal_px=f.tolist(), supplied_focal_px=f_ref.tolist(),
                      predicted_focal_over_width_height=(f / [w, h]).tolist(),
                      supplied_focal_over_width_height=(f_ref / [w, h]).tolist(),
                      focal_error_pct=(100 * (f / f_ref - 1)).tolist(), principal_error_px=principal_error.tolist(),
                      centered_model_principal_point=bool(np.all(pred_k[:, :2, 2] == [w / 2, h / 2])))
    summary = dict(relative_rotation_median_deg=float(np.median(rotations)),
                   relative_rotation_max_deg=float(rotations.max()),
                   camera_local_direction_median_deg=float(np.median(directions)),
                   camera_local_direction_max_deg=float(directions.max()),
                   center_aligned_direction_median_deg=float(np.median(center_angles)),
                   center_aligned_direction_max_deg=float(center_angles.max()),
                   scaled_length_median_abs_pct=float(np.median(abs(100 * relative_length))),
                   scaled_length_max_abs_pct=float(np.max(abs(100 * relative_length))),
                   camera_center_rmse_after_median_scale_and_rotation_m=float(center_rmse),
                   focal_median_error_pct=np.median(100 * (f / f_ref - 1), axis=0).tolist(),
                   principal_max_abs_error_px=np.max(abs(principal_error), axis=0).tolist(),
                   depth_multiplier=float(linear_scale))
    return dict(pairs=per_pair, summary=summary, intrinsics=intrinsics, predicted_rotation_sanity=sanity)


def first_file(paths):
    return next((path for path in paths if path.is_file()), None)


def read_cameras(path):
    with np.load(path, allow_pickle=False) as data:
        return data["extrinsics"], data["intrinsics"]


def raw_calibration(room, prior, hashes):
    """Replay only camera-file parsing and the loader's intrinsics resize."""
    dataset, name, frames, raster = (room[key] for key in ("dataset", "room", "frames", "raster"))
    directory = DATA / dataset / name
    if not directory.is_dir():
        return dict(status="unavailable", reason="Prepared local calibration source directory is absent")
    h, w = raster
    extrs, ks, evidence = [], [], []
    if dataset == "eth3d":
        images = sorted((directory / "images/custom_undistorted").glob("*.JPG"))
        if len(images) <= max(frames):
            return dict(status="unavailable", reason="Prepared lexical image catalog is incomplete")
        file_paths = [(directory / "custom_undistorted_cam" / (images[frame].stem + ".npz"), images[frame])
                      for frame in frames]
    elif dataset == "7scenes":
        file_paths = [(directory / f"frame-{frame:06d}.pose.txt", directory / f"frame-{frame:06d}.color.png")
                      for frame in frames]
    else:
        raise ValueError(f"Unexpected dataset {dataset}")
    for frame, (camera_file, rgb_path) in zip(frames, file_paths):
        if not camera_file.is_file() or not rgb_path.is_file():
            return dict(status="unavailable", reason="Registered source image or camera file is absent")
        digest = sha(camera_file)
        expected = hashes.get(camera_file.relative_to(DATA).as_posix())
        if expected is not None and expected != digest:
            raise ValueError("Raw supplied calibration changed after earlier input lock")
        if dataset == "eth3d":
            with np.load(camera_file, allow_pickle=False) as camera:
                extrs.append(camera["extrinsics"][:3])
                k = camera["intrinsics"].copy()
            with Image.open(rgb_path) as image:
                input_wh = image.size
        else:
            c2w = np.loadtxt(camera_file)
            rot = c2w[:3, :3].T
            extrs.append(np.column_stack((rot, -rot @ c2w[:3, 3])))
            k = np.asarray([[554.2562584220408, 0, 320], [0, 554.2562584220408, 240], [0, 0, 1]], dtype=np.float32)
            input_wh = (640, 480)
        k[:2, 2] += 0.5
        resize_axis = np.asarray([w, h]) / np.asarray(input_wh, dtype=np.float32)
        k[:2] *= resize_axis.max()
        k[:2, 2] -= 0.5
        ks.append(k)
        evidence.append(dict(frame=frame, image=rgb_path.name, source_calibration_sha256=digest,
                             source_previously_hash_registered=expected is not None, source_width_height=list(input_wh),
                             actual_resize_per_axis=resize_axis.tolist(), loader_intrinsic_scale=float(resize_axis.max())))
    differences = [float(np.max(np.abs(a-b))) for a, b in zip((np.array(extrs), np.array(ks)), prior)]
    if differences[0] > 1e-6 or differences[1] > 5e-5:
        raise ValueError(f"Raw calibration fails the matched packet check for {name}: {differences}")
    return dict(status="matched", frames=evidence, largest_extrinsic_element_delta=differences[0],
                largest_intrinsic_element_delta_px=differences[1],
                absolute_extrinsic_tolerance=1e-6, absolute_intrinsic_tolerance_px=5e-5)


def frozen_case(room, inventory, prior):
    frozen = [row for row in inventory if row["room"] == room["room"] and row["arm"] == "ZERO" and
              row["registry"].startswith("historical") and row["status"] == "completed"]
    if len(frozen) != 3 or any(row["steps"] != 0 or
                              any(row[key] != room[key] for key in IDENTITY) for row in frozen):
        raise ValueError("Historical frozen reference or matching inputs changed")
    outputs = []
    for digest in sorted({row["source_file_sha256"] for row in frozen}):
        p = first_file(archive / "sources" / (digest + ".npz") for archive in ARCHIVES)
        if p is None:
            return dict(status="unavailable", reason="Frozen prediction archive absent")
        if sha(p) != digest:
            raise ValueError("Archived frozen camera payload changed")
        outputs.append(read_cameras(p))
    if any(not np.array_equal(a, b) for a_group in outputs[1:] for a, b in zip(a_group, outputs[0])):
        raise ValueError("Frozen camera entries differ across historical seeds")
    return dict(status="completed", seeds=sorted(row["seed"] for row in frozen),
                source_files=sorted({row["source_file_sha256"] for row in frozen}),
                **camera_differences(outputs[0], prior, room["frames"], room["raster"]))


def adapted_case(job, room, rows, prior):
    identifier = job["id"]
    found = [row for row in rows if row["id"] == identifier]
    if not found:
        return dict(status="unreleased", id=identifier)
    if any(any(r[key] != job[key] for key in (*IDENTITY, "steps", "arm", "seed")) or
           r["status"] != found[0]["status"] for r in found):
        raise ValueError("Released camera identity differs from the registered job")
    if found[0]["status"] != "completed":
        return dict(status=found[0]["status"], id=identifier)
    by_readout = {row["readout"]: row for row in found}
    if set(by_readout) != {"native", "supplied", "shared_s0"} or len(found) != 3:
        raise ValueError("Completed run omitted a scored camera readout")
    native = by_readout["native"]
    digest = native["model_receipt_sha256"]
    if any(row["model_receipt_sha256"] != digest or row["score_sha256"] != native["score_sha256"] for row in found):
        raise ValueError("Released readouts used different model or score receipts")
    attempt_dir = PRIVATE / ARMS[job["arm"]] / "cases" / identifier
    receipt_files = [path for path in attempt_dir.glob("attempt*/model/complete.json") if sha(path) == digest]
    if not receipt_files:
        return dict(status="unavailable", id=identifier, reason="Released model receipt absent from local storage")
    receipt_file, = receipt_files
    receipt = read(receipt_file)
    prediction = receipt_file.with_name("prediction.npz")
    if not prediction.is_file():
        return dict(status="unavailable", id=identifier, reason="Released prediction absent from local storage")
    if (sha(prediction) != native["predictions_sha256"] or receipt["predictions_sha256"] != native["predictions_sha256"] or
            receipt["input_file_sha256"] != room["model_file_sha256"] or receipt["readouts_sha256"] != native["readouts_sha256"] or
            any(receipt[key] != job[key] for key in (*IDENTITY, "steps", "arm", "seed")) or
            receipt["completed_adam_updates"] != job["steps"] or receipt["provided_renderer_calls"] != 0 or
            receipt["camera_head_calls"] != job["steps"] + 2 or receipt["rental_compute_usd"] != 0):
        raise ValueError(f"Camera output differs from pinned data and predicted-camera execution: {identifier}")
    metrics = camera_differences(read_cameras(prediction), prior, room["frames"], room["raster"])
    estimate = metrics["summary"]["depth_multiplier"]
    if not math.isclose(estimate, receipt["final_predicted_scale"]["scale"], rel_tol=1e-5, abs_tol=1e-7):
        raise ValueError("Camera-only replay does not recover the logged depth gauge")
    return dict(status="completed", id=identifier, model_receipt_sha256=digest,
                prediction_sha256=native["predictions_sha256"], score_sha256=native["score_sha256"],
                initial_depth_multiplier=receipt["initial_scale"]["scale"],
                final_depth_multiplier=receipt["final_predicted_scale"]["scale"],
                published_surface_mm={key: {metric: row[metric] for metric in ("accuracy_mm", "completeness_mm")}
                                      for key, row in by_readout.items()},
                **metrics)


def run(pairs):
    release = PUBLIC / "forty_step" / f"pairs_{pairs:02d}.json"
    report = PUBLIC / "forty_step" / f"reports_{pairs:02d}.json"
    files = (INVENTORY, ASSET_HASHES, REGISTER, TEN_ANCHOR, release, report, Path(__file__).resolve())
    committed(*files)
    forty, summary, register = read(release), read(report), read(REGISTER)
    if (sha(release) != summary["gpu_rows_sha256"] or sha(REGISTER) != forty["registration_sha256"] or
            summary["registration_sha256"] != forty["registration_sha256"] or
            summary["gpu_rows_file"] != release.name or forty["rental_compute_usd"] != 0 or
            summary["scored_pairs"] != pairs):
        raise ValueError("Released forty-update score and registry disagree")
    prior = read(INVENTORY)
    raw_hashes = read(ASSET_HASHES)["input_source_sha256"]
    provenance = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    ten_rows = {}
    earlier = read(TEN_ANCHOR)["sources"]
    for arm in ("Full10", "PackedStorage10"):
        src = PUBLIC / ARMS[arm] / "gpu_rows.json"
        key = src.relative_to(ROOT).as_posix()
        table, provenance[key] = snapshot(src, earlier[key])
        ten_rows[arm] = table["rows"]
    room_output = {}
    for label in register["rooms"]:
        room, = [row for row in prior["rooms"] if row["room"] == label]
        packet = first_file(archive / "packets/model" / (room["slug"] + ".npz") for archive in ARCHIVES)
        if packet is None:
            room_output[label] = dict(status="unavailable", reason="Prepared camera packet is absent")
            continue
        if sha(packet) != room["model_file_sha256"]:
            raise ValueError("Camera model packet differs from the archive inventory")
        with np.load(packet, allow_pickle=False) as arrays:
            cameras = arrays["extrs"], arrays["intrs"]
        pose, sanity = finite_pose(cameras[0])
        k = finite_intrinsics(cameras[1], room["raster"])
        centers = camera_centres(pose)
        i, j = PAIR
        results = {}
        for job in (row for row in register["jobs"] if row["room"] == label):
            if any(job[key] != room[key] for key in (*IDENTITY, "raster")):
                raise ValueError("Forty-update registry conflicts with matched supplied camera archive")
            model = job["arm"]
            model10 = "Full10" if model == "Full40" else "PackedStorage10"
            slots = results.setdefault(str(job["seed"]), {})
            slots[model] = adapted_case(job, room, forty["rows"], cameras)
            job10 = dict(job, id=job["original_10_id"], steps=10, arm=model10)
            slots[model10] = adapted_case(job10, room, ten_rows[model10], cameras)
        room_output[label] = dict(status="matched_packet", input_sha256=room["input_sha256"], frames=room["frames"],
                                  raster=room["raster"], raw_calibration=raw_calibration(room, cameras, raw_hashes),
                                  supplied=dict(focal_px=k[:, (0, 1), (0, 1)].tolist(),
                                                principal_px=k[:, :2, 2].tolist(), sanity=sanity,
                                                camera_baselines_m=np.linalg.norm(centers[j]-centers[i], axis=1).tolist()),
                                  frozen=frozen_case(room, prior["rows"], cameras), cases=results)
    return dict(
        study="frontier_camera_priors", source_pairs=pairs, rooms=room_output, provenance=provenance,
        semantics={
            "adaptation": "Packed and ordinary arms use predicted W2C cameras and intrinsics for rendering during adaptation. Supplied W2C and K supervise pose and intrinsics losses.",
            "native_readout": "Final depth with the final predicted W2C and K.",
            "supplied_readout": "Same final depth multiplied by the median supplied/final predicted center-distance ratio and unprojected with supplied W2C and K.",
            "shared_s0_readout": "Same final depth multiplied by the starting camera-center distance ratio and unprojected with the same supplied W2C and K.",
            "metric": "Pair relative rotation is R_j R_i^T; camera-local baseline directions use C_j-C_i expressed in each physical endpoint camera. The center-only diagnostic aligns the five centers with a proper rotation, independently of camera orientation.",
            "scope": "Packet and public-source consistency do not independently validate the real-world calibration. Rotation, translation and focal discrepancies compare a model to its supplied priors. Published surface scores are joined by existing receipts; this audit performs no surface scoring.",
        },
        rental_compute_usd=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=int, choices=range(1, 16), metavar="N")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    result = run(args.pairs)
    if args.publish:
        seal(PUBLIC / "camera_prior_audit" / f"pilot_{args.pairs:02}.json", result)
    for room, row in result["rooms"].items():
        if row["status"] == "matched_packet":
            count = sum(case["status"] == "completed" for cell in row["cases"].values() for case in cell.values())
            print(room, "source", row["raw_calibration"]["status"], "adapted outputs", count, flush=True)
        else:
            print(room, row["reason"], flush=True)


if __name__ == "__main__":
    main()
