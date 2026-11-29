"""Stage the frozen Courtyard window. Compose publisher undistortion and native nearest resize on the output lattice."""
import argparse
import ast
import importlib.util
import os
from pathlib import Path
import sys

# Each frame is processed sequentially. This job does not need a GPU or multithreaded BLAS.
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import cv2
import numpy as np
from PIL import Image
import PIL
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_fixed_camera_archive_worker import packet_signature

SELECTION = ROOT / "manifests/tco_view_bridge_selection_v1.json"
OLD = ROOT / "reports/tco_fixed_camera_cache10_v1/archive/packets"
DEST = ROOT / "reports/tco_frontier_v1/connected_context/packets"
PUBLIC = ROOT / "results/tco_frontier_v1/connected_context/packets.json"
HELPER_NAME = "vggt_omega_prepare_48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6.py"
HELPER_DIGEST = "6633766d56f68605de3576e2e4d60e7311dffcbb7bb2d7440e4b0beae98f6872"


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def native_geometry(path):
    """Execute only the original NumPy call graph, avoiding imports for unrelated GPU operations."""
    names = {"depth_to_world_coords_points", "depth_to_cam_coords_points", "closed_form_inverse_se3"}
    tree = ast.parse(path.read_bytes())
    functions = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    if {f.name for f in functions} != names:
        raise ValueError("Missing upstream geometry function")
    scope = {"np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope["depth_to_world_coords_points"]


def depth_samples(module, raw_file, src, dst, size):
    if raw_file.stat().st_size != 4 * src.width * src.height:
        raise ValueError("Publisher depth byte count does not match source camera")
    raw = np.memmap(raw_file, dtype="<f4", mode="r", shape=(src.height, src.width))
    w, h = size
    columns = cv2.resize(np.arange(dst.width, dtype=np.int32)[None], (w, 1), interpolation=cv2.INTER_NEAREST)[0]
    rows = cv2.resize(np.arange(dst.height, dtype=np.int32)[:, None], (1, h), interpolation=cv2.INTER_NEAREST)[:, 0]
    x, y = np.meshgrid(columns.astype(np.float64) + 0.5, rows.astype(np.float64) + 0.5, indexing="xy")
    rays = np.stack(((x-dst.cx)/dst.fx, (y-dst.cy)/dst.fy, np.ones_like(x)), axis=-1)
    pixels = np.floor(module._project_fisheye(rays, src)).astype(np.int64)
    col, row = pixels[..., 0], pixels[..., 1]
    valid = (col >= 0) & (row >= 0) & (col < src.width) & (row < src.height)
    out = np.zeros((h, w), dtype=np.float32)
    out[valid] = raw[row[valid], col[valid]]
    np.nan_to_num(out, copy=False, nan=0, posinf=0, neginf=0)
    return out


def save_packet(path, arrays):
    if path.is_file():
        with np.load(path, allow_pickle=False) as f:
            if sorted(arrays) != sorted(f.files) or any(not np.array_equal(f[k], v) for k, v in arrays.items()):
                raise ValueError("A different packet already exists")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        with temp.open("xb") as f:
            np.savez_compressed(f, **arrays)
        temp.replace(path)
    return sha(path)


def process(data):
    cv2.setNumThreads(1)
    design = read(SELECTION)
    graph = ROOT / design["selection_source"]["file"]
    if sha(graph) != design["selection_source"]["sha256"]:
        raise ValueError("Frozen graph evidence changed")
    source = read(graph)["scenes"]["courtyard"]["selected_inputs"]
    stage = data / "preparation/tco_one_percent_eth3d"
    helper_path = stage / HELPER_NAME
    if sha(helper_path) != HELPER_DIGEST:
        raise ValueError("Publisher preparation module changed")
    helper = module_from_file("bridge_publisher_prepare", helper_path)
    crop_path = ROOT / "third_party/TCO/datasets/utils/cropping.py"
    cropping = module_from_file("bridge_tco_crop", crop_path)
    geometry_file = ROOT / "third_party/TCO/utils/geometry.py"
    unproject = native_geometry(geometry_file)
    raw = stage / "raw/courtyard/courtyard"
    calibration, cameras, views = {}, {}, {}
    for key in ("jpg", "undistorted"):
        prefix = raw / ("dslr_calibration_" + key)
        cameras[key] = helper._read_colmap_cameras(prefix / "cameras.txt")
        views[key] = {name.rsplit("/", 1)[-1]: row for name, row in helper._read_colmap_images(prefix / "images.txt").items()}
        calibration[key] = {n: sha(prefix/n) for n in ("images.txt", "cameras.txt")}

    original_reg = ROOT / "manifests/tco_frontier_40step_jobs.json"
    if sha(original_reg) != design["original_registration_sha256"]:
        raise ValueError("Parent registration changed")
    original = next(j for j in read(original_reg)["jobs"] if j["id"] == design["arm_order"][0]["original_id"])
    old = {}
    for kind, field in (("model", "input_file_sha256"), ("reference", "reference_file_sha256")):
        path = OLD / kind / "courtyard.npz"
        if sha(path) != original[field]:
            raise ValueError("Original packet does not match registration")
        with np.load(path, allow_pickle=False) as packet:
            old.update(dict(packet))

    frame_data, proofs, source_files = [], {}, {}
    for i in design["frames"]:
        info = source[str(i)]
        name = info["filename"]
        rgb = data / info["prepared_rgb_rel"]
        depth_file = raw / "ground_truth_depth/dslr_images" / name
        if sha(rgb) != design["input_images"][str(i)]["rgb_sha256"]:
            raise ValueError("RGB source changed")
        dcam = cameras["jpg"][views["jpg"][name]["camera_id"]]
        uview = views["undistorted"][name]
        ucam = cameras["undistorted"][uview["camera_id"]]
        pose = uview["extrinsic"][:3]
        if not (np.array_equal(pose, info["world_to_camera"]) and np.array_equal(ucam.intrinsic, info["undistorted_K"])):
            raise ValueError("Released camera disagrees with input-only selection")
        h, w = design["raster"]
        with Image.open(rgb) as original_image:
            if original_image.size != (ucam.width, ucam.height) or original_image.mode != "RGB":
                raise ValueError("Unexpected source raster")
            pixels = np.asarray(cropping.resize_image(original_image, (w,h)))
        intrinsic = ucam.intrinsic.copy()
        intrinsic[:2, 2] += .5
        intrinsic[:2, :] *= np.max(np.array([w,h]) / np.array([ucam.width,ucam.height],dtype=np.float32))
        intrinsic[:2, 2] -= .5
        z = depth_samples(helper, depth_file, dcam, ucam, (w,h))
        world, _, _ = unproject(z, pose, intrinsic)
        frame = dict(images=pixels.transpose(2,0,1).astype(np.float32) / np.float32(255),
                     extrs=pose, intrs=intrinsic, pointclouds=world, valid_mask=z > 1e-4)
        if not np.isfinite(world).all() or not frame["valid_mask"].any():
            raise ValueError("Invalid reference geometry")
        if i in design["shared_frames"]:
            j = design["original_frames"].index(i)
            errors = {k: float(np.max(np.abs(a.astype(np.float64) - old[k][j]))) for k,a in frame.items()}
            proofs[str(i)] = dict(regenerated_max_abs_difference=errors,
                                  old_index=j, new_index=design["frames"].index(i))
            if any(errors[k] != 0 for k in ("images","intrs","extrs","valid_mask")) or errors["pointclouds"] > 1e-10:
                raise ValueError("Native preprocessing positive control failed for frame "+str(i)+": "+str(errors))
            frame = {k:old[k][j] for k in frame}
        frame_data.append(frame)
        source_files[str(i)] = dict(filename=name, rgb_sha256=sha(rgb), distorted_depth_sha256=sha(depth_file),
                                    valid_pixels=int(frame["valid_mask"].sum()))
    arrays = {k: np.stack([f[k] for f in frame_data]) for k in frame_data[0]}
    for i in design["shared_frames"]:
        oi, ni = design["original_frames"].index(i),design["frames"].index(i)
        if not all(old[k][oi].tobytes("C")==arrays[k][ni].tobytes("C") for k in old):
            raise ValueError("Shared input/reference differs by a byte")
        proofs[str(i)]["shared_fields_bitwise_identical"] = sorted(old)
    slug=design["room_slug"]
    room=dict(dataset="eth3d",room="courtyard",slug=slug,frames=design["frames"],raster=design["raster"],
              input_sha256=packet_signature(dict(rgb=arrays["images"],poses=arrays["extrs"],intrinsics=arrays["intrs"])),
              reference_sha256=packet_signature(dict(surface=arrays["pointclouds"],mask=arrays["valid_mask"])),
              input_file_sha256=save_packet(DEST/"model"/(slug+".npz"),{k:arrays[k] for k in ("images","extrs","intrs")}),
              reference_file_sha256=save_packet(DEST/"reference"/(slug+".npz"),{k:arrays[k] for k in ("pointclouds","valid_mask")}))
    return dict(selection_sha256=sha(SELECTION),rooms=[room],shared_frames=proofs,sources=source_files,
                source_paths_relative_to_eth3d_archives={"rgb":"images/dslr_images_undistorted","raw_depth":"ground_truth_depth/dslr_images"},
                original_model_file_sha256=original["input_file_sha256"],original_reference_file_sha256=original["reference_file_sha256"],
                calibration_sha256=calibration,undistortion_code_sha256=sha(helper_path),geometry_code_sha256=sha(geometry_file),
                cropping_code_sha256=sha(crop_path),staging_code_sha256=sha(__file__),
                packages=dict(numpy=np.__version__,opencv=cv2.__version__,pillow=PIL.__version__),
                cloud_compute_usd=0,model_evaluations=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("E:/ResearchData/TCO"))
    args=parser.parse_args()
    seal(PUBLIC,process(args.data))
    print("Sealed",PUBLIC,sha(PUBLIC))
