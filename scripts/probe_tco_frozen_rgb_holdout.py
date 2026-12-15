"""CPU-only RGB audit. Run `score` before opening outcomes with `join`."""

import argparse
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np


STUDY = "tco_cross_view_depth_policy_v1"
ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "results" / STUDY
SETTINGS = dict(log_depth_step=0.05, grid_stride=8, patch_radius=2,
                source_texture_min=0.025, patch_depth_max_ratio=1.10,
                full_displacement_min_pixels=0.25, visibility_relative_tolerance=0.02,
                target_separation_min_rig_diameter=0.50, min_joint_patches=50,
                descriptor_std_floor=0.02, absolute_residual_cap=2.0)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def camera_centers(poses):
    return -(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, 3:4])[..., 0]


def project(source_xyz, rotation, translation, intrinsics):
    camera_xyz = source_xyz @ rotation.T + translation
    raster_xyz = camera_xyz @ intrinsics.T
    return raster_xyz[..., :2] / raster_xyz[..., 2:3], camera_xyz[..., 2]


def in_frame(uv, z, height, width):
    return ((z > 0) & np.isfinite(z) & np.isfinite(uv).all(axis=-1)
            & (uv[..., 0] >= 1) & (uv[..., 0] <= width - 2)
            & (uv[..., 1] >= 1) & (uv[..., 1] <= height - 2))


def descriptor(patches):
    return ((patches - patches.mean(axis=1, keepdims=True))
            / np.maximum(patches.std(axis=1, keepdims=True), SETTINGS["descriptor_std_floor"]))


def neighbor_cost(source, target, images, xyz, patches, descriptors, poses, intrinsics):
    height, width = images.shape[1:3]
    rotation = poses[target, :3, :3] @ poses[source, :3, :3].T
    translation = poses[target, :3, 3] - rotation @ poses[source, :3, 3]
    projection = (rotation, translation, intrinsics[target])
    full_uv, full_z = project(xyz, *projection)
    visible = in_frame(full_uv, full_z, height, width)
    nearest = np.full((height, width), np.inf)
    rounded = np.rint(full_uv[visible]).astype(int)
    np.minimum.at(nearest, (rounded[:, 1], rounded[:, 0]), full_z[visible])
    # Inspect the nearest splat in a 3x3 footprint, at the frozen projection only.
    nearest = cv2.erode(nearest, np.ones((3, 3), np.uint8))
    candidates = xyz[patches[..., 1], patches[..., 0]]
    probes = [project(candidates * np.exp(step), *projection) for step in
              (-SETTINGS["log_depth_step"], 0, SETTINGS["log_depth_step"])]
    supported = np.logical_and.reduce([in_frame(uv, z, height, width).all(axis=1) for uv, z in probes])
    indices = np.flatnonzero(supported)
    baseline_uv, baseline_z = probes[1]
    pixels = np.rint(baseline_uv[indices]).astype(int)
    unoccluded = baseline_z[indices] <= (
        nearest[pixels[..., 1], pixels[..., 0]] * (1 + SETTINGS["visibility_relative_tolerance"]))
    displacement = np.linalg.norm(probes[2][0][:, 12] - probes[0][0][:, 12], axis=-1)
    kept = indices[unoccluded.all(axis=1) &
                   (displacement[indices] >= SETTINGS["full_displacement_min_pixels"])]
    costs = np.full((3, len(patches)), np.nan)
    if len(kept):
        for k, (uv, _) in enumerate(probes):
            u, v = np.moveaxis(uv[kept].astype(np.float32), -1, 0)
            warped = cv2.remap(images[target], u, v, cv2.INTER_LINEAR)
            residual = np.abs(descriptor(warped) - descriptors[kept])
            costs[k, kept] = np.minimum(residual, SETTINGS["absolute_residual_cap"]).mean(axis=(1, 2))
    return costs, displacement


def audit(images, depth, poses, intrinsics, native):
    images = np.ascontiguousarray(images.transpose(0, 2, 3, 1), dtype=np.float32)
    views, height, width, _ = images.shape
    supplied_centers, native_centers = camera_centers(poses), camera_centers(native)
    distances = np.linalg.norm(supplied_centers[:, None] - supplied_centers, axis=2)
    native_distances = np.linalg.norm(native_centers[:, None] - native_centers, axis=2)
    valid_scale = (distances > 1e-6) & (native_distances > 1e-6)
    scale = np.median(distances[valid_scale] / native_distances[valid_scale])
    yy, xx = np.indices((height, width))
    grid = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    radius, stride = SETTINGS["patch_radius"], SETTINGS["grid_stride"]
    anchors = grid[radius:-radius:stride, radius:-radius:stride, :2].reshape(-1, 1, 2)
    offsets = np.array([(x, y) for y in range(-radius, radius + 1) for x in range(-radius, radius + 1)])
    patches = anchors + offsets
    px, py = np.moveaxis(patches, -1, 0)
    scores, support = [], []
    for source in range(views):
        z = depth[source] * scale
        patch_z = z[py, px]
        colors = images[source, py, px]
        texture = colors.std(axis=1).mean(axis=1)
        clean = (np.isfinite(patch_z).all(axis=1) & (patch_z.min(axis=1) > 0)
                 & (patch_z.max(axis=1) <= patch_z.min(axis=1) * SETTINGS["patch_depth_max_ratio"])
                 & (texture >= SETTINGS["source_texture_min"]))
        xyz = (grid @ np.linalg.inv(intrinsics[source]).T) * z[..., None]
        neighbors = {target: neighbor_cost(source, target, images, xyz, patches[clean],
                                            descriptor(colors[clean]), poses, intrinsics)
                     for target in range(views) if target != source}
        pairs = sorted(combinations(neighbors, 2), key=lambda pair: -distances[pair])
        row = dict(source=source, clean_patches=int(clean.sum()), target_support={
            str(k): int(np.isfinite(cost[1]).sum()) for k, (cost, _) in neighbors.items()})
        support.append(row)
        for a, b in pairs:
            if distances[a, b] < distances.max() * SETTINGS["target_separation_min_rig_diameter"]:
                break
            cost_a, disp_a = neighbors[a]
            cost_b, disp_b = neighbors[b]
            joint = np.isfinite(cost_a[1]) & np.isfinite(cost_b[1])
            if joint.sum() < SETTINGS["min_joint_patches"]:
                continue
            a_minus, a_zero, a_plus = cost_a[:, joint]
            b_minus, b_zero, b_plus = cost_b[:, joint]
            # Each target picks a sign per patch. The other target scores that
            # sign against its frozen warp. Reverse their roles and average.
            a_sign = np.sign(a_minus - a_plus)
            b_sign = np.sign(b_minus - b_plus)
            a_gain = np.select([b_sign < 0, b_sign > 0], [a_zero - a_minus, a_zero - a_plus])
            b_gain = np.select([a_sign < 0, a_sign > 0], [b_zero - b_minus, b_zero - b_plus])
            gain = (a_gain + b_gain) / 2
            row.update(targets=[a, b], joint_patches=int(joint.sum()),
                       target_separation_rig_diameter=float(distances[a, b] / distances.max()),
                       median_full_displacement_px=[float(np.median(d[joint])) for d in (disp_a, disp_b)],
                       baseline_cost=float(np.mean((a_zero + b_zero) / 2)),
                       held_out_gain=float(np.mean(gain)),
                       positive_gain_fraction=float(np.mean(gain > 0)),
                       sign_agreement=float(np.mean((a_sign == b_sign) & (a_sign != 0))))
            scores.append(gain)
            break
    return dict(scale=float(scale), supported_sources=len(scores),
                joint_patches=sum(len(s) for s in scores),
                score=float(np.mean([s.mean() for s in scores])) if scores else None,
                support=support)


def score(data_root, destination):
    cv2.setNumThreads(1)
    sites = read(PUBLIC / "fresh_packets.json")["rooms"]
    rows = []
    for site in sites:
        slug = site["slug"]
        decision_path = PUBLIC / "decisions" / f"{slug}.json"
        decision = read(decision_path)
        if decision["signal"]["decision_reason"] != "depth_disagreement":
            continue
        packet_path = data_root / "preparation" / STUDY / "model" / f"{slug}.npz"
        model_home = data_root / "runs" / STUDY / "models" / slug / "FrozenVGGT"
        files = list(model_home.glob("attempt_*/model/prediction.npz"))
        frozen_sha = decision["frozen"]["prediction_sha256"]
        prediction_path, = (f for f in files if digest(f) == frozen_sha)
        if digest(packet_path) != site["input_file_sha256"]:
            raise ValueError(f"Packet does not match registered hash: {slug}")
        with np.load(packet_path) as packet, np.load(prediction_path) as prediction:
            images = packet["images"]
            outcome = audit(images, prediction["depth"].reshape(images.shape[0], *images.shape[2:]),
                            packet["extrs"], packet["intrs"], prediction["extrinsics"][0])
        row = dict(slug=slug, dataset=site["dataset"], packet_sha256=site["input_file_sha256"],
                   frozen_sha256=frozen_sha, decision_sha256=digest(decision_path), **outcome)
        rows.append(row)
        print(slug, row["score"], row["joint_patches"], flush=True)
    if len(rows) != 12:
        raise ValueError(f"Expected 12 triggered sites, found {len(rows)}")
    write(destination, dict(settings=SETTINGS, method_sha256=digest(Path(__file__)), rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("E:/ResearchData/TCO"))
    parser.add_argument("score_path", type=Path)
    args = parser.parse_args()
    score(args.data_root, args.score_path)


if __name__ == "__main__":
    main()
