"""Close fresh 7-Scenes packets to native RGB, registered depth and poses."""

from pathlib import Path

import numpy as np
from PIL import Image

from calibration_audit import NOMINAL_FOCAL, mapping_findings
from prepare_tco_official_7scenes import DEPTH_TO_RGB, register_depth
from prepare_tco_matched_spacing import NATIVE_K
from tco_final_ln_protocol import sha


def resize_affine(height, width):
    sx, sy = width / 640, height / 480
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


def projection(points, pose, k):
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    uv = camera @ k.T
    return uv[:, :2] / uv[:, 2:]


def raw_closure(manifest, packet_root, native_root):
    """Verify the persisted camera geometry independently of model scores."""
    frames = []
    for row in manifest["windows"]:
        h, w = row["raster"]
        affine = resize_affine(h, w)
        model = packet_root / row["model_path"]
        reference = packet_root / row["reference_path"]
        if sha(model) != row["input_file_sha256"] or sha(reference) != row["reference_file_sha256"]:
            raise ValueError(f"Sealed packet changed: {row['id']}")
        with np.load(model, allow_pickle=False) as packet, np.load(reference, allow_pickle=False) as ref:
            images, extrinsics, intrinsics = (packet[key] for key in ("images", "extrs", "intrs"))
            mask, surface = (ref[key] for key in ("valid_mask", "pointclouds"))
        grid_y, grid_x = np.indices((h, w))
        x_native, y_native, _ = np.linalg.solve(affine, np.stack(
            (grid_x, grid_y, np.ones_like(grid_x))).reshape(3, -1)).reshape(3, h, w)
        native_pixels = np.stack((x_native, y_native, np.ones_like(x_native)), axis=-1)
        rays = native_pixels @ np.linalg.inv(NATIVE_K).T
        for i, frame in enumerate(row["source_frame_ids"]):
            records = manifest["source_files"][frame]
            paths = {kind: native_root / entry["path"] for kind, entry in records.items()}
            if any(sha(path) != records[kind]["sha256"] for kind, path in paths.items()):
                raise ValueError(f"Raw source changed: {frame}")
            with Image.open(paths["color.png"]) as rgb, Image.open(paths["depth.png"]) as z:
                if rgb.mode != "RGB" or rgb.size != (640, 480) or z.size != rgb.size:
                    raise ValueError(f"Raw raster changed: {frame}")
                image = np.asarray(rgb.resize((w, h), Image.Resampling.LANCZOS))
                depth = np.array(z)
            np.testing.assert_array_equal(images[i], image.transpose(2, 0, 1).astype(np.float32) / 255)
            depth[depth == 65535] = 0
            depth = register_depth(depth).astype(np.float64) / 1000
            depth[depth > 10] = 0
            zen = depth[np.floor((grid_y + .5) / affine[1, 1]).astype(int),
                        np.floor((grid_x + .5) / affine[0, 0]).astype(int)]
            np.testing.assert_array_equal(mask[i], zen > 0)
            pose = np.loadtxt(paths["pose.txt"])
            np.testing.assert_array_equal(pose[3], [0, 0, 0, 1])
            rotation = pose[:3, :3].copy()
            left, _, right = np.linalg.svd(rotation)
            pose[:3, :3] = left @ right
            expect_k = (affine @ NATIVE_K).astype(np.float32)
            np.testing.assert_array_equal(expect_k, intrinsics[i])
            np.testing.assert_allclose(np.linalg.inv(pose)[:3], extrinsics[i], atol=5e-7, rtol=0)
            xyz = (rays * zen[..., None]) @ pose[:3, :3].T + pose[:3, 3]
            xyz[~mask[i]] = 0
            np.testing.assert_allclose(surface[i], xyz, atol=2e-6, rtol=0)
            valid = mask[i]
            xy = np.stack((grid_x[valid], grid_y[valid]), axis=-1)
            world = surface[i][valid].astype(np.float64)
            uv = projection(world, extrinsics[i].astype(np.float64), intrinsics[i].astype(np.float64))
            native = projection(world, extrinsics[i].astype(np.float64), NATIVE_K)
            uv_from_native = native * affine.diagonal()[:2] + affine[:2, 2]
            errors = np.linalg.norm(uv - xy, axis=1)
            if errors.max() >= .001:
                raise ValueError(f"Pixel closure failed: {frame}")
            frames.append(dict(frame=frame, window=row["id"], valid_points=int(valid.sum()),
                               raw_sha256={k: v["sha256"] for k, v in records.items()},
                               max_world_component_error_m=float(np.max(np.abs(surface[i] - xyz))),
                               max_reprojection_error_px=float(errors.max()),
                               max_resize_closure_error_px=float(np.linalg.norm(uv_from_native - uv, axis=1).max()),
                               raw_rotation_determinant=float(np.linalg.det(rotation)),
                               raw_rotation_orthogonality_max=float(np.abs(rotation.T @ rotation - np.eye(3)).max())))
    h, w = manifest["windows"][0]["raster"]
    affine = resize_affine(h, w)
    alt = NATIVE_K.copy()
    alt[0, 0] = alt[1, 1] = NOMINAL_FOCAL
    return dict(raster=[h, w], frames=frames, resize_affine=affine.tolist(), depth_to_rgb=DEPTH_TO_RGB.tolist(),
                fixed_reference_native_k=NATIVE_K.tolist(),
                hypotheses_transformed_k={"525": (affine @ NATIVE_K).tolist(), "554.256": (affine @ alt).tolist()},
                released_loader_mapping_comparison=mapping_findings(width=w, height=h),
                scope="Raw closure verifies the fixed reference pipeline and pixel convention; physical intrinsics "
                      "are unresolved and the 525-built scoring geometry is not independent physical ground truth.")
