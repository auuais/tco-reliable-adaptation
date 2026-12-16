"""Independently close Faro reference packets and measure native cross-view geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp


def load_depth(path, shape):
    with Image.open(path) as png:
        depth = np.array(png)
    if depth.shape != shape or depth.dtype.kind not in "iu" or np.any((depth < 0) | (depth > 65535)):
        raise ValueError(f"Invalid native depth raster: {path}")
    return depth


def pinhole(path, shape):
    values = np.loadtxt(path)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError(f"Malformed pincam: {path}")
    width, height, fx, fy, cx, cy = values
    if (height, width) != shape or min(fx, fy) <= 0:
        raise ValueError(f"Invalid pincam dimensions or focal length: {path}")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def trajectory(path):
    samples = np.loadtxt(path, ndmin=2)
    if samples.shape[1] != 7 or not np.isfinite(samples).all():
        raise ValueError(f"Malformed trajectory: {path}")
    times = np.asarray([int(f"{value:.3f}".replace(".", "")) for value in samples[:, 0]])
    if (np.diff(times) <= 0).any():
        raise ValueError(f"Unsorted or duplicate trajectory milliseconds: {path}")
    return times, samples[:, 1:]


def world_to_camera(raw, time):
    times, values = raw
    right = np.searchsorted(times, time)
    if right < len(times) and times[right] == time:
        indices = [right]
    elif 0 < right < len(times) and times[right] - times[right - 1] <= 150:
        indices = [right - 1, right]
    else:
        raise ValueError(f"Missing usable publisher trajectory bracket: {time}")
    rotations = np.stack([cv2.Rodrigues(values[idx, :3])[0] for idx in indices])
    translations = values[indices, 3:]
    if len(indices) == 1:
        return np.column_stack((rotations[0], translations[0])), [int(time)]
    c2w = rotations.transpose(0, 2, 1)
    centers = -(c2w @ translations[..., None])[..., 0]
    bracket = times[indices]
    fraction = (time - bracket[0]) / (bracket[1] - bracket[0])
    center = (1 - fraction) * centers[0] + fraction * centers[1]
    w2c = Slerp(bracket, Rotation.from_matrix(c2w))(time).as_matrix().T
    return np.column_stack((w2c, -w2c @ center)), bracket.tolist()


def camera_xyz(uv, depth, intrinsic):
    rays = (uv - intrinsic[:2, 2]) / intrinsic.diagonal()[:2]
    return np.column_stack((rays, np.ones(len(rays)))) * depth[:, None]


def to_world(camera, extrinsic):
    return np.linalg.solve(extrinsic[:, :3], (camera - extrinsic[:, 3]).T).T


def to_camera(world, extrinsic):
    return world @ extrinsic[:, :3].T + extrinsic[:, 3]


def project(camera, intrinsic):
    return camera[:, :2] / camera[:, 2, None] * intrinsic.diagonal()[:2] + intrinsic[:2, 2]


def in_bounds(uv, shape, margin=0):
    return ((uv >= margin) & (uv < np.asarray(shape[::-1]) - margin)).all(axis=1)


def depth_valid(mm):
    return (mm >= 200) & (mm <= 10000)


def check_reference(depth, high, low, extrinsic, points, mask, rounded_k=None):
    height, width = mask.shape
    sx, sy = width / 256, height / 192
    affine = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
    model = affine @ low
    ray_grid = model if rounded_k is None else rounded_k.astype(np.float64)
    xy = np.indices(mask.shape)[::-1].reshape(2, -1).T
    native_uv = project(camera_xyz(xy, np.ones(len(xy)), ray_grid), high)
    nearest = np.floor(native_uv + .5).astype(np.int64)
    inside = in_bounds(nearest, depth.shape)
    sampled = np.zeros(len(xy), dtype=depth.dtype)
    sampled[inside] = depth[nearest[inside, 1], nearest[inside, 0]]
    valid = depth_valid(sampled)
    np.testing.assert_array_equal(mask.ravel(), valid)
    np.testing.assert_array_equal(points[~mask], 0)
    if not valid.any():
        return model, dict(valid_pixels=0, in_frame_pixels=int(inside.sum()))
    actual = points.reshape(-1, 3)[valid]
    expected = to_world(camera_xyz(nearest[valid], sampled[valid] * .001, high), extrinsic)
    np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=0)
    local = to_camera(actual, extrinsic)
    native_error = np.max(np.abs(project(local, high) - nearest[valid]))
    model_error = np.max(np.abs(project(local, ray_grid) - xy[valid]))
    uv_bound = .5 * np.max(ray_grid.diagonal()[:2] / high.diagonal()[:2])
    depth_error = np.max(np.abs(local[:, 2] - sampled[valid] * .001))
    if depth_error > 5e-6 or native_error > .01 or model_error > uv_bound + .01:
        raise ValueError("Native axial depth or reprojection exceeded its closure bound")
    return model, dict(valid_pixels=int(valid.sum()), in_frame_pixels=int(inside.sum()),
                       max_native_reprojection_px=float(native_error),
                       max_model_reprojection_px=float(model_error), model_bound_px=float(uv_bound + .01),
                       max_depth_error_m=float(depth_error),
                       max_world_component_error_m=float(np.max(np.abs(actual - expected))))


def smooth(depth, uv):
    neighborhood = np.stack([depth[uv[:, 1] + dy, uv[:, 0] + dx]
                             for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    return depth_valid(neighborhood).all(axis=0) & (np.ptp(neighborhood, axis=0) <= 50)


def adjacent(source, target):
    depth, ks, es = source
    destination, kt, et = target
    ys = np.arange(12, depth.shape[0] - 1, 12)
    xs = np.arange(12, depth.shape[1] - 1, 12)
    xy = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    stable = xy[smooth(depth, xy)]
    source_depth = depth[stable[:, 1], stable[:, 0]] * .001
    local = to_camera(to_world(camera_xyz(stable, source_depth, ks), es), et)
    front = local[local[:, 2] > 0]
    target_uv = np.floor(project(front, kt) + .5).astype(np.int64)
    in_frame = in_bounds(target_uv, destination.shape, margin=1)
    uv, z = target_uv[in_frame], front[in_frame, 2]
    keys = uv[:, 1] * destination.shape[1] + uv[:, 0]
    ordered = np.lexsort((z, keys))
    foremost = ordered[np.r_[True, np.diff(keys[ordered]) != 0]] if len(ordered) else ordered
    uv, z = uv[foremost], z[foremost]
    accept = smooth(destination, uv)
    observed = destination[uv[accept, 1], uv[accept, 0]] * .001
    residual = 1000 * (z[accept] - observed)
    behind, ahead = residual > 50, residual < -50
    visible = residual[~behind]
    return dict(sampled_source=len(xy), smooth_source=len(stable), positive_target_z=len(front),
                in_frame=int(in_frame.sum()),
                unique_foremost=len(uv), comparable=len(residual), conditioned_count=len(visible),
                behind_50mm=int(behind.sum()), in_front_50mm=int(ahead.sum()),
                behind_fraction=float(behind.mean()) if len(residual) else None,
                in_front_fraction=float(ahead.mean()) if len(residual) else None,
                median_abs_mm=float(np.median(np.abs(residual))) if len(residual) else None,
                conditioned_median_abs_mm=float(np.median(np.abs(visible))) if len(visible) else None,
                conditioned_p90_abs_mm=float(np.quantile(np.abs(visible), .9)) if len(visible) else None)


def file_sha(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def verify_window(native, model_path, reference, video, frames):
    if len(frames) != 5 or sorted(set(frames)) != frames:
        raise ValueError("Expected five unique ascending timestamps")
    raw = trajectory(native / "lowres_wide.traj")
    with np.load(model_path, allow_pickle=False) as packet, np.load(reference, allow_pickle=False) as truth:
        ks, es = packet["intrs"], packet["extrs"]
        surface, masks = truth["pointclouds"], truth["valid_mask"]
    if (ks.shape != (5, 3, 3) or es.shape != (5, 3, 4) or masks.shape != (5, 392, 518)
            or masks.dtype != bool or surface.shape != (*masks.shape, 3)):
        raise ValueError("Unexpected audit packet shape or mask type")
    checks, native_geometry = [], []
    for i, time in enumerate(frames):
        stem = f"{video}_{time // 1000}.{time % 1000:03d}"
        depth = load_depth(native / "highres_depth" / f"{stem}.png", (1440, 1920))
        high = pinhole(native / "wide_intrinsics" / f"{stem}.pincam", (1440, 1920))
        low = pinhole(native / "lowres_wide_intrinsics" / f"{stem}.pincam", (192, 256))
        extrinsic, bracket = world_to_camera(raw, time)
        np.testing.assert_allclose(es[i], extrinsic, atol=5e-7, rtol=0)
        np.testing.assert_allclose(extrinsic[:, :3] @ extrinsic[:, :3].T, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(np.linalg.det(extrinsic[:, :3]), 1, atol=1e-10)
        model, report = check_reference(depth, high, low, es[i].astype(np.float64), surface[i], masks[i], ks[i])
        np.testing.assert_array_equal(ks[i], model.astype(ks.dtype))
        checks.append(dict(time_ms=time, trajectory_bracket_ms=bracket, **report))
        native_geometry.append((depth, high, extrinsic))
    pairs = []
    for i in range(4):
        for source, target in ((i, i + 1), (i + 1, i)):
            pairs.append(dict(source_ms=frames[source], target_ms=frames[target],
                              **adjacent(native_geometry[source], native_geometry[target])))
    return dict(video=video, model_sha256=file_sha(model_path), reference_sha256=file_sha(reference),
                frames=checks, directed_adjacent=pairs)


def fixture():
    depth = np.full((60, 60), 2500, dtype=np.uint16)
    k = np.array([[40, 0, 30], [0, 45, 30], [0, 0, 1.]])
    exact, interpolated = 0, 50
    raw = np.array([0, 100]), np.array([[0, 0, 0, 0, 0, 0], [0, 0, 0, -.2, 0, 0]])
    first, _ = world_to_camera(raw, exact)
    second, bracket = world_to_camera(raw, interpolated)
    np.testing.assert_array_equal(second[:, 3], [-.1, 0, 0])
    assert bracket == [0, 100]
    # A world-to-camera quarter turn about a stationary camera center must not move it.
    moving = np.array([[0, 0, 0, -1, 0, 0], [0, 0, np.pi / 2, 0, -1, 0]])
    quarter, _ = world_to_camera((raw[0], moving), interpolated)
    np.testing.assert_allclose(to_camera(np.array([[1., 0, 0]]), quarter), 0, atol=1e-12)
    np.testing.assert_allclose(quarter[:2, 0], np.sqrt(.5), atol=1e-12)
    half_pixel = np.array([[518 / 256, 0, (518 / 256 - 1) / 2],
                           [0, 392 / 192, (392 / 192 - 1) / 2], [0, 0, 1.]])
    high = np.eye(3)
    low = np.linalg.solve(half_pixel, high)
    low[0, 2] -= .25 / half_pixel[0, 0]
    source = np.array([[0, 200, 10001, 10000]], dtype=np.uint16)
    mask = np.zeros((392, 518), dtype=bool)
    mask[0, [1, 3]] = True
    points = np.zeros((392, 518, 3), dtype=np.float32)
    points[0, 1] = [.3, 0, .2]
    points[0, 3] = [30.1, 0, 10]
    check_reference(source, high, low, second, points, mask)
    report = adjacent((depth, k, first), (depth, k, second))
    assert report["comparable"] > 0 and report["median_abs_mm"] == 0
    report = adjacent((depth, k, first), (depth + 100, k, second))
    assert report["in_front_fraction"] == 1 and np.isclose(report["conditioned_median_abs_mm"], 100)
    report = adjacent((depth + 100, k, first), (depth, k, second))
    assert report["behind_fraction"] == 1 and report["conditioned_count"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--video")
    parser.add_argument("--frames", nargs=5, type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    fixture()
    if args.fixture:
        print("Synthetic geometry fixture passed")
        return
    if not all((args.native, args.model, args.reference, args.video, args.frames, args.output)):
        parser.error("audit requires --native --model --reference --video --frames --output")
    result = verify_window(args.native, args.model, args.reference, args.video, args.frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
