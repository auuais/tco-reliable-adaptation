"""Stage the locked 7-Scenes five-view spacing panel using CPU only."""

import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image

from prepare_tco_final_ln_data import array_signature, save_npz, sha_file, write_json
from prepare_tco_official_7scenes import register_depth


RECORDINGS = {"office/seq-07": 1000, "pumpkin/seq-01": 1000,
              "redkitchen/seq-03": 1000, "stairs/seq-01": 500}
CENTER = 250
STRIDES = (4, 20, 80)
RASTER = (392, 518)
NATIVE_K = np.array([[525., 0, 320.], [0, 525., 240.], [0, 0, 1.]])
FILE_KINDS = ("color.png", "depth.png", "pose.txt")
FILE_PATTERN = re.compile(r"frame-(\d{6})\.(color\.png|depth\.png|pose\.txt)")


def assert_complete(folder, count):
    actual = set()
    for path in folder.iterdir():
        match = FILE_PATTERN.fullmatch(path.name)
        if match and path.is_file():
            actual.add((int(match[1]), match[2]))
    if actual != {(frame, kind) for frame in range(count) for kind in FILE_KINDS}:
        raise ValueError(f"Incomplete native RGB, raw depth or pose inventory in {folder}")


def rays(x, y, k):
    return np.stack([(x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1], np.ones_like(x)], axis=-1)


def read_frame(root, recording, frame):
    files = {kind: root / recording / f"frame-{frame:06d}.{kind}" for kind in FILE_KINDS}
    with Image.open(files["color.png"]) as image, Image.open(files["depth.png"]) as depth:
        if image.mode != "RGB" or image.size != (640, 480) or depth.size != image.size:
            raise ValueError(f"Unexpected sensor raster in {files['color.png']}")
        raw = np.array(depth)
        height, width = RASTER
        rgb8 = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))
        rgb = rgb8.transpose(2, 0, 1).astype(np.float32) / 255
    pose = np.loadtxt(files["pose.txt"])
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.array_equal(pose[3], [0, 0, 0, 1]):
        raise ValueError(f"Invalid camera-to-world pose in {files['pose.txt']}")
    rotation = pose[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3, rtol=0)
            or abs(np.linalg.det(rotation) - 1) > 1e-3):
        raise ValueError(f"Invalid camera-to-world pose in {files['pose.txt']}")
    left, _, right = np.linalg.svd(rotation)
    rotation = left @ right
    pose[:3, :3] = rotation
    if raw.dtype.kind not in "ui" or raw.min() < 0 or raw.max() > 65535:
        raise ValueError(f"Invalid millimetre depth encoding in {files['depth.png']}")
    raw[raw == 65535] = 0
    depth_m = register_depth(raw).astype(np.float64) / 1000
    depth_m[depth_m > 10] = 0
    sy, sx = height / 480, width / 640
    affine = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    k = affine @ NATIVE_K
    y, x = np.indices(RASTER)
    depth_out = depth_m[np.floor((y + .5) / sy).astype(int), np.floor((x + .5) / sx).astype(int)]
    valid = depth_out > 0
    if valid.sum() < 1000:
        raise ValueError(f"Insufficient valid reference pixels in {files['depth.png']}")
    world = (rays(x, y, k) * depth_out[..., None]) @ rotation.T + pose[:3, 3]
    world[~valid] = 0
    extr = np.linalg.inv(pose)[:3]
    source = {kind: {"path": path.relative_to(root).as_posix(), "sha256": sha_file(path)}
              for kind, path in files.items()}
    return dict(rgb=rgb, k=k, extr=extr, pose=pose, depth=depth_m, world=world, valid=valid, source=source)


def geometry(frames):
    center = frames[2]
    y, x = np.nonzero(center["depth"][::4, ::4] > 0)
    y, x = 4 * y, 4 * x
    center_pose = center["pose"]
    world = (rays(x, y, NATIVE_K) * center["depth"][y, x, None]) @ center_pose[:3, :3].T + center_pose[:3, 3]
    centers = np.stack([entry["pose"][:3, 3] for entry in frames])
    distances, angles, inside_rates, consistent_rates = [], [], [], []
    for index in (0, 1, 3, 4):
        entry = frames[index]
        distances.append(np.linalg.norm(centers[index] - centers[2]))
        trace = np.trace(center_pose[:3, :3].T @ entry["pose"][:3, :3])
        angles.append(np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))))
        extr = entry["extr"]
        camera = world @ extr[:, :3].T + extr[:, 3]
        z = camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.rint((camera @ NATIVE_K.T)[:, :2] / z[:, None])
        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
        u, v = uv[inside].astype(int).T
        depth = entry["depth"][v, u]
        consistent = (depth > 0) & (abs(depth - z[inside]) <= np.maximum(.05, .03 * z[inside]))
        inside_rates.append(float(inside.mean()))
        consistent_rates.append(float(consistent.sum() / len(z)))
    return dict(center_to_source_baselines_m=distances,
                mean_center_to_source_baseline_m=float(np.mean(distances)),
                endpoint_baseline_m=float(np.linalg.norm(centers[-1] - centers[0])),
                adjacent_baselines_m=np.linalg.norm(np.diff(centers, axis=0), axis=1).tolist(),
                center_to_source_rotation_deg=angles,
                mean_center_to_source_rotation_deg=float(np.mean(angles)),
                center_to_source_in_frame_fraction=inside_rates,
                center_to_source_depth_consistent_fraction=consistent_rates,
                center_depth_samples=len(world))


def prepare(source, output):
    windows, files = [], {}
    for recording, count in RECORDINGS.items():
        assert_complete(source / recording, count)
        available = {}
        for stride in STRIDES:
            ids = [CENTER + stride * offset for offset in range(-2, 3)]
            for frame in ids:
                if frame not in available:
                    available[frame] = read_frame(source, recording, frame)
            frames = [available[frame] for frame in ids]
            paths = [f"{recording}/frame-{frame:06d}" for frame in ids]
            files.update({path: entry["source"] for path, entry in zip(paths, frames)})
            slug = f"{recording.replace('/', '_')}_c{CENTER:06d}_s{stride:03d}"
            model = {key: np.stack([f[entry] for f in frames]).astype(np.float32)
                     for key, entry in (("images", "rgb"), ("extrs", "extr"), ("intrs", "k"))}
            points = np.stack([f["world"] for f in frames]).astype(np.float32)
            mask = np.stack([f["valid"] for f in frames])
            model_path, reference_path = f"model/{slug}.npz", f"reference/{slug}.npz"
            windows.append(dict(id=slug, slug=slug, dataset="7scenes", recording=recording,
                                room=recording, site_group=recording.split("/")[0], raster=list(RASTER),
                                center_frame_id=CENTER, center_view_index=2, stride_frames=stride,
                                frame_ids=ids, frames=ids, temporal_span_frames=4 * stride,
                                source_frame_ids=paths, model_path=model_path, reference_path=reference_path,
                                valid_reference_points_per_view=mask.sum(axis=(1, 2)).tolist(),
                                input_sha256=array_signature(dict(rgb=model["images"], poses=model["extrs"],
                                                                   intrinsics=model["intrs"])),
                                reference_sha256=array_signature(dict(surface=points, mask=mask)),
                                input_file_sha256=save_npz(output / model_path, model),
                                reference_file_sha256=save_npz(output / reference_path,
                                                               dict(pointclouds=points, valid_mask=mask)),
                                geometry=geometry(frames)))
            print(f"Staged {slug}: {ids} and {windows[-1]['valid_reference_points_per_view']} valid points", flush=True)
    return dict(schema_version=1, dataset="Microsoft 7-Scenes", recording_frame_counts=RECORDINGS,
                dataset_url="https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/",
                selection="Four rooms and midpoint index of the shortest recording fixed before model runs. "
                          "Offsets are [-2, -1, 0, 1, 2] times the exact native stride.",
                calibration=dict(native_image_raster=[480, 640], native_rgb_k=NATIVE_K.tolist(),
                                 poses="Released camera-to-world tracking poses. Rotation blocks within 1e-3 of "
                                       "SO(3) are orthogonalized by SVD, with translation preserved. "
                                       "The resulting poses are inverted for the model packet.",
                                 rgb_resize="Lanczos 518x392; separate x/y half-pixel intrinsics resize",
                                 depth="Raw 1-mm units, 65535 and zero invalid. Existing nominal depth-to-RGB "
                                       "registration and z-buffer, then nearest center resize and 10 m cap. "
                                       "Reference packet contains metric world XYZ and valid mask.",
                                 nominal_geometry="Uses the nominal RGB focal 525 shared with depth registration. "
                                                  "The release loader uses a different pinhole approximation."),
                overlap_definition="Every fourth native RGB pixel in x and y with valid center depth, projected "
                                   "into each source in chronological order (excluding center). Shares use all "
                                   "sampled valid center pixels. Depth consistency requires an in-raster forward "
                                   "source pixel with valid depth within max(0.05 m, 3% of projected depth).",
                prior_exposure=["The official kf200 experiment used these recordings at different frame IDs. "
                                "This is a matched-window comparison on known recordings.",
                                "The source_frame_spacing study used Chess/03, Fire/03 and Heads/01, with "
                                "other center IDs and offsets, frozen VGGT and depth-update diagnostics."],
                source_files=files, windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    manifest = prepare(args.source, args.output)
    write_json(args.output / "manifest.json", manifest)
    if args.manifest:
        write_json(args.manifest, manifest)


if __name__ == "__main__":
    main()
