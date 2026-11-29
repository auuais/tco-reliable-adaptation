"""Separate camera components in a shared world frame without changing the depth estimate."""
import numpy as np


def camera_centres(pose):
    return -(pose[:, :3, :3].transpose(0, 2, 1) @ pose[:, :3, 3:4])[:, :, 0]


def metric_poses(own, supplied, scale):
    """Return own rotations and centres expressed in the coordinate system of the supplied rig."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Camera baseline scale must be positive")
    rotations = own[:, :3, :3].astype(np.float64)
    prior_rotations = supplied[:, :3, :3].astype(np.float64)
    u, _, vt = np.linalg.svd((prior_rotations.transpose(0, 2, 1) @ rotations).sum(axis=0))
    u[:, -1] *= np.linalg.det(u @ vt)
    world_rotation = u @ vt
    centres = camera_centres(own.astype(np.float64))
    prior_centres = camera_centres(supplied.astype(np.float64))
    aligned_centres = scale * (centres - centres.mean(axis=0)) @ world_rotation.T + prior_centres.mean(axis=0)
    return rotations @ world_rotation.T, aligned_centres, prior_centres


def make_pose(rotations, centres):
    pose = np.tile(np.eye(4, dtype=rotations.dtype), (len(centres), 1, 1))
    pose[:, :3, :3] = rotations
    pose[:, :3, 3] = -(rotations @ centres[:, :, None])[:, :, 0]
    return pose.astype(np.float32)


def verify_geometry():
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(317)
    own = make_pose(Rotation.random(5, random_state=rng).as_matrix(), rng.normal(size=(5, 3)))
    rotation = Rotation.from_rotvec([0.8, -0.4, 0.3]).as_matrix()
    scale = 2.41
    centres = scale * camera_centres(own) @ rotation.T + [3.4, 0.9, -1.2]
    supplied = make_pose(own[:, :3, :3] @ rotation.T, centres)
    estimated_r, estimated_c, supplied_c = metric_poses(own, supplied, scale)
    np.testing.assert_allclose(estimated_r, supplied[:, :3, :3], atol=2e-7)
    np.testing.assert_allclose(estimated_c, supplied_c, atol=1e-6)
    np.testing.assert_allclose(make_pose(estimated_r, estimated_c), supplied, atol=1e-6)


def generate(job):
    from pathlib import Path
    import torch
    import run_experiment  # initializes the pinned upstream geometry path
    from utils.geometry import unproject_depth_to_world_points_torch
    from tco_final_ln_protocol import read, seal, sha
    from tco_fixed_camera_archive_worker import check, get_model, packet_signature, save_points
    from tco_one_percent_geometry import scene_scale

    check(not Path("/reference").exists() and not torch.cuda.is_available(), "Reference-free CPU generation required")
    folder = Path("/points") / job["group"]
    folder.mkdir(parents=True, exist_ok=True)
    _, supplied_k, supplied = get_model(job["slug"], job["model_file_sha256"], job["input_sha256"])
    source = Path("/sources") / (job["source"]["file_sha256"] + ".npz")
    check(sha(source) == job["source"]["file_sha256"], "Prediction file hash")
    with np.load(source, allow_pickle=False) as z:
        arrays = dict(z)
    check(packet_signature(arrays) == job["source"]["array_sha256"], "Prediction array fingerprint")
    receipt = folder / "prediction.json"
    if receipt.exists():
        proof = read(receipt)
        check(proof["source"] == job["source"] and proof["input_sha256"] == job["input_sha256"], "Stale prediction")
        return
    own = arrays["extrinsics"][0]
    if supplied.shape[-2] == 3:
        bottom = np.tile(np.array([[[0, 0, 0, 1]]], dtype=supplied.dtype), (len(supplied), 1, 1))
        supplied = np.concatenate((supplied, bottom), axis=1)
    tensor = torch.from_numpy
    scale, fit = scene_scale(tensor(supplied).float(), tensor(own).float())
    check(scale is not None and fit["pairs"] >= 2, "Unobservable gauge")
    rot, centre, prior_centre = metric_poses(own, supplied, float(scale))
    depth = tensor(arrays["depth"]).float()
    k = arrays["intrinsics"][0]
    designs = dict(rotation_only=(make_pose(supplied[:, :3, :3], centre), k, True),
                   centres_only=(make_pose(rot, prior_centre), k, True),
                   intrinsics_only=(own, supplied_k, False))
    if job["check_endpoint"]:
        designs["supplied_check"] = (supplied, supplied_k, True)
    hashes = {}
    for name, (pose, calibration, metric) in designs.items():
        points = unproject_depth_to_world_points_torch(depth * scale if metric else depth,
                                                      tensor(pose)[None].float(), tensor(calibration)[None].float())[0].numpy()
        check(points.shape == arrays["canonical"].shape, "Support must stay fixed")
        hashes[name] = save_points(folder / (name + ".npy"), points)
    seal(receipt, dict(group=job["group"], input_sha256=job["input_sha256"], source=job["source"],
                       gauge=fit, scores_input_hashes=hashes))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from tco_final_ln_protocol import read
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("test", "generate", "score"))
    args = p.parse_args()
    verify_geometry()
    if args.action != "test":
        from tco_fixed_camera_archive_worker import score
        jobs = read("/plan.json")["jobs"]
        for index, job in enumerate(jobs):
            if args.action == "generate":
                generate(job)
            else:
                score(job)
            print(f"{index+1}/{len(jobs)} {args.action} {job['group']}", flush=True)
