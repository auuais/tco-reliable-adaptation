"""Stage disjoint TUM RGB-D views using released mocap, RGB and registered sensor depth."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import math
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

import cv2
import numpy as np
from PIL import Image

from prepare_tco_final_ln_data import apply_pose, array_signature, save_npz, sha_file, write_json
from prepare_tco_six120_kitti import digest, resize_intrinsic
from stage_tum_sparse_inputs import associations, interpolate


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "manifests/tco_six120_tum_rgbd_policy_v1.json"
DATA = Path("E:/ResearchData/TCO")
CALIBRATION = {
    "freiburg1": ([517.3, 516.5, 318.6, 255.3], [.2624, -.9531, -.0054, .0026, 1.1633]),
    "freiburg2": ([520.9, 521.0, 325.1, 249.7], [.2312, -.7849, -.0033, -.0001, .9172]),
    "freiburg3": ([535.4, 539.2, 320.1, 247.6], [0., 0., 0., 0., 0.]),
}


def metadata(path):
    names = {path.stem + "/" + label: label for label in ("rgb.txt", "depth.txt", "groundtruth.txt")}
    data = {}
    with tarfile.open(path, "r|gz") as tar:
        for entry in tar:
            if entry.name in names:
                if not entry.isfile():
                    raise ValueError(f"Non-file metadata member in {path}")
                data[names[entry.name]] = tar.extractfile(entry).read()
                if len(data) == 3:
                    break
    if len(data) != 3:
        raise ValueError(f"Incomplete publisher recording: {path}")
    return data


def read_index(raw, modality):
    rows = []
    for line in raw.decode("utf-8").splitlines():
        fields = line.split()
        if fields and not fields[0].startswith("#"):
            time, file = fields
            name = PurePosixPath(file)
            if len(name.parts) != 2 or name.parts[0] != modality or name.suffix != ".png":
                raise ValueError(f"Unexpected {modality} PNG path: {file}")
            rows.append((float(time), file))
    if len(rows) < 30 or np.any(np.diff([time for time, _ in rows]) <= 0):
        raise ValueError(f"Nonincreasing or insufficient {modality} timestamps")
    return rows


def make_eligible(data):
    rgb, depth = read_index(data["rgb.txt"], "rgb"), read_index(data["depth.txt"], "depth")
    truth = np.loadtxt(io.BytesIO(data["groundtruth.txt"]))
    if truth.ndim != 2 or truth.shape[1] != 8 or not np.isfinite(truth).all() or np.any(np.diff(truth[:, 0]) < 0):
        raise ValueError("Malformed TUM ground-truth trajectory")
    # Freiburg2 desk contains a repeated timestamp with two different measured poses.
    # Exclude both ambiguous records and retain the existing interpolation bracket limit.
    repeated = np.diff(truth[:, 0]) == 0
    dropped = np.r_[repeated, False] | np.r_[False, repeated]
    truth = truth[~dropped]
    eligible = {}
    for i, j, delta in associations(rgb, depth):
        rgb_pose, depth_pose = interpolate(truth, rgb[i][0]), interpolate(truth, depth[j][0])
        if rgb_pose is None or depth_pose is None:
            continue
        eligible[i] = dict(rgb=rgb[i], depth=depth[j], dt=delta, rgb_c2w=rgb_pose, depth_c2w=depth_pose)
    if len(eligible) < 100:
        raise ValueError("Insufficient paired RGB/depth timestamps with released mocap")
    return eligible, int(dropped.sum())


def candidate_windows(eligible, count):
    starts = sorted(eligible)
    boundaries = np.rint(np.linspace(starts[0], starts[-1] + 1, count+1)).astype(int)
    bins = []
    for lower, upper in zip(boundaries, boundaries[1:]):
        center = (lower + upper) / 2
        options = []
        by_center = sorted(range(lower, upper), key=lambda i: (abs(i-center), i))
        for i in by_center:
            if any(abs(i-option[0]) < 8 for option in options):
                continue
            for stride in (6, 10, 14, 20):
                frames = list(range(i, i+4*stride+1, stride))
                if frames[-1] >= upper or any(frame not in eligible for frame in frames):
                    continue
                poses = np.stack([eligible[f]["rgb_c2w"] for f in frames])
                cameras = poses[:, :3, 3]
                baseline = np.linalg.norm(cameras[-1] - cameras[0])
                adjacent = np.linalg.norm(np.diff(cameras, axis=0), axis=1)
                product = poses[0, :3, :3].T @ poses[-1, :3, :3]
                angle = math.degrees(math.acos(np.clip((np.trace(product)-1)/2, -1, 1)))
                if .05 <= baseline <= .9 and min(adjacent) >= .006 and angle <= 40:
                    options.append(frames)
                    break
            if len(options) == 5:
                break
        if not options:
            raise ValueError(f"No eligible synchronized five-view window in RGB bin {lower}:{upper}")
        bins.append(options)
    return bins


def extract(path, eligible, bins):
    frames = {frame for options in bins for sequence in options for frame in sequence}
    needed = {path.stem + "/" + eligible[frame][sensor][1] for frame in frames for sensor in ("rgb", "depth")}
    sources = {}
    with tarfile.open(path, "r|gz") as tar:
        for entry in tar:
            if entry.name in needed:
                if not entry.isfile() or entry.size > 5_000_000:
                    raise ValueError(f"Unexpected image in official archive: {entry.name}")
                sources[entry.name.split("/", 1)[1]] = tar.extractfile(entry).read()
                needed.remove(entry.name)
                if not needed:
                    break
    if needed:
        raise ValueError(f"Missing {len(needed)} registered source images from {path.name}")
    return sources


def camera(family):
    params, distortion = CALIBRATION[family]
    fx, fy, cx, cy = params
    native = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    D = np.asarray(distortion)
    raster, target = resize_intrinsic((640, 480), native)
    map_x, map_y = cv2.initUndistortRectifyMap(native, D, None, target, raster, cv2.CV_32FC1)
    pixels = np.stack(np.meshgrid(np.arange(640), np.arange(480)), axis=-1).astype(np.float64)
    normalized = cv2.undistortPoints(pixels.reshape(-1, 1, 2), native, D).reshape(480, 640, 2)
    rays = np.concatenate((normalized, np.ones((480, 640, 1))), axis=-1)
    return raster, native, target, D, map_x, map_y, rays


def decode_rgb(source, mx, my):
    with Image.open(io.BytesIO(source)) as image:
        if image.size != (640, 480) or image.mode != "RGB":
            raise ValueError("Expected native TUM RGB VGA PNG")
        original = np.asarray(image)
    remapped = cv2.remap(original, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    return remapped.transpose(2, 0, 1).astype(np.float32) / np.float32(255)


def decode_reference(source, rays, K, raster, rgb_from_depth, case_from_rgb, rgb_supported):
    with Image.open(io.BytesIO(source)) as image:
        raw = np.asarray(image)
        if image.size != (640, 480) or raw.ndim != 2 or raw.dtype.kind not in "ui" or raw.max() > 65535:
            raise ValueError("Expected native TUM registered 16-bit depth PNG")
    z = raw.astype(np.float64) / 5000.
    valid = (z >= .4) & (z <= 5.)
    p = apply_pose(rays[valid] * z[valid, None], rgb_from_depth)
    p = p[(p[:, 2] >= .4) & (p[:, 2] <= 5.)]
    projection = p @ K.T
    uv = projection[:, :2] / projection[:, 2:]
    nearest = np.rint(uv).astype(int)
    inside = ((nearest >= 0) & (nearest < raster)).all(axis=1)
    nearest, p = nearest[inside], p[inside]
    ids = nearest[:, 1] * raster[0] + nearest[:, 0]
    order = np.lexsort((np.arange(len(ids)), p[:, 2], ids))
    if not len(order):
        raise ValueError("No direct depth samples project onto the RGB lattice")
    choice = order[np.r_[True, np.diff(ids[order]) != 0]]
    u, v = nearest[choice].T
    available = rgb_supported[v, u]
    u, v, chosen = u[available], v[available], p[choice][available]
    world = np.zeros((*raster[::-1], 3), dtype=np.float32)
    depth = np.zeros(raster[::-1], dtype=np.float32)
    world[v, u] = apply_pose(chosen, case_from_rgb)
    depth[v, u] = chosen[:, 2]
    return world, depth


def overlap(first, second):
    p = first["pointclouds"][first["valid_mask"]][::59].astype(np.float64)
    c = apply_pose(p, second["extrs"])
    pos = c[:, 2] > 0
    c = c[pos]
    uvz = c @ second["intrs"].T
    pixels = np.rint(uvz[:, :2]/uvz[:, 2:]).astype(int)
    h, w = second["depth"].shape
    inside = ((pixels >= 0) & (pixels < [w, h])).all(axis=1)
    u, v = pixels[inside].T
    depth = second["depth"][v, u]
    close = (depth > 0) & (np.abs(depth - c[inside, 2]) <= .075)
    return float(np.sum(close) / len(p))


def stage_window(rec, number, frames, eligible, sources, calib, packet_root):
    raster, _, target, _, mx, my, rays = calib
    good_pixels = (mx >= 0) & (mx <= 639) & (my >= 0) & (my <= 479)
    case_from_world = np.linalg.inv(eligible[frames[0]]["rgb_c2w"])
    frame_meta, arrays = [], []
    for frame in frames:
        row = eligible[frame]
        rgb_time, rgb_id = row["rgb"]
        depth_time, depth_id = row["depth"]
        rgb = decode_rgb(sources[rgb_id], mx, my)
        rgb_from_world = np.linalg.inv(row["rgb_c2w"])
        case_from_rgb = case_from_world @ row["rgb_c2w"]
        rgb_from_depth = rgb_from_world @ row["depth_c2w"]
        points, depth = decode_reference(sources[depth_id], rays, target, raster, rgb_from_depth, case_from_rgb, good_pixels)
        valid = depth > 0
        if valid.mean() < .20:
            raise ValueError(f"Insufficient measured registered depth for {rgb_id}")
        model_pose = np.linalg.inv(case_from_rgb)[:3].astype(np.float32)
        model_K = target.astype(np.float32)
        measured_rgb = apply_pose(points[valid].astype(np.float64), model_pose.astype(np.float64))
        pixels = measured_rgb @ model_K.astype(np.float64).T
        vv, uu = np.where(valid)
        pixel_error = float(np.max(np.abs(pixels[:, :2] / pixels[:, 2:] - np.column_stack((uu, vv)))))
        z_error = float(np.max(np.abs(measured_rgb[:, 2] - depth[valid])))
        if pixel_error > .501 or z_error > .00002:
            raise ValueError(f"Invalid stored reference geometry for {rgb_id}")
        arrays.append(dict(images=rgb, extrs=model_pose, intrs=model_K, pointclouds=points, depth=depth, valid_mask=valid))
        frame_meta.append(dict(rgb_id=rgb_id, rgb_time=rgb_time, rgb_sha256=digest(sources[rgb_id]),
                               depth_id=depth_id, depth_time=depth_time, depth_sha256=digest(sources[depth_id]),
                               rgb_depth_offset_ms=1000.*(depth_time-rgb_time), valid_pixels=int(valid.sum()),
                               valid_fraction=float(valid.mean()), max_roundtrip_px=pixel_error,
                               max_roundtrip_m=z_error))
    consistent = [overlap(a, b) for a, b in zip(arrays, arrays[1:])]
    if min(consistent) < .10:
        raise ValueError("Less than 10% adjacent visible registered reference overlap at 75 mm")
    recording = rec["name"]
    slug = f"tum_rgbd__{recording}__w{number:02}"
    model = {k: np.stack([view[k] for view in arrays]) for k in ("images", "extrs", "intrs")}
    truth = {k: np.stack([view[k] for view in arrays]) for k in ("pointclouds", "valid_mask", "depth")}
    ids = [recording + "/" + item["rgb_id"] for item in frame_meta]
    return dict(dataset="tum_rgbd", slug=slug, room=slug, recording=recording, site_group=rec["site_group"],
                window=number, frames=ids, rgb_sha256={k: v["rgb_sha256"] for k, v in zip(ids, frame_meta)},
                raster=list(raster[::-1]), source_frames=frame_meta, source_rgb_indices=frames,
                input_sha256=array_signature(dict(rgb=model["images"], poses=model["extrs"], intrinsics=model["intrs"])),
                reference_sha256=array_signature(dict(surface=truth["pointclouds"], mask=truth["valid_mask"])),
                input_file_sha256=save_npz(packet_root/"model"/(slug+".npz"), model),
                reference_file_sha256=save_npz(packet_root/"reference"/(slug+".npz"), truth),
                adjacent_visible_reference_overlap_at_75mm=consistent,
                endpoint_baseline_m=float(np.linalg.norm(eligible[frames[-1]]["rgb_c2w"][:3, 3] - eligible[frames[0]]["rgb_c2w"][:3, 3])))


def stage_recording(rec, data, packet_root, smoke):
    name = rec["name"]
    path = data / "data/tum_rgbd" / ("rgbd_dataset_" + name + ".tgz")
    meta = metadata(path)
    eligible, repeated_pose_rows = make_eligible(meta)
    bins = candidate_windows(eligible, rec["windows"])
    if smoke:
        bins = bins[:1]
    sources = extract(path, eligible, bins)
    calib = camera(rec["family"])
    rows = []
    for i, options in enumerate(bins, 1):
        failure = None
        for frames in options:
            try:
                rows.append(stage_window(rec, i, frames, eligible, sources, calib, packet_root))
                break
            except ValueError as error:
                failure = str(error)
        else:
            raise ValueError(f"{name} bin {i} has no eligible measured-depth windows: {failure}")
        print(f"TUM RGB-D {name} {i}/{len(bins)} valid windows packed", flush=True)
    source_url = f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/{rec['family']}/{path.name}"
    return rows, dict(source_url=source_url, source_archive_bytes=path.stat().st_size,
                      source_archive_sha256=sha_file(path), metadata_sha256={k:digest(v) for k,v in meta.items()},
                      eligible_rgb_depth_pose_frames=len(eligible), ambiguous_mocap_timestamp_rows_removed=repeated_pose_rows,
                      native_intrinsic=calib[1].tolist(),
                      native_rgb_distortion=calib[3].tolist(), candidate_rgb_indices=bins)


def audit_prior(records, path, data):
    roots = [ROOT/part for part in ("configs", "docs", "manifests", "results")] + [data/"research_results"]
    pattern = "|".join(r['name'] for r in records)
    command = ["rg", "-il", "--glob", "*.json", "--glob", "*.md", "--glob", "*.csv", "--glob", "*.yaml",
               "--glob", "!**/tco_six120*", "--glob", "!**/tco_six120*/**", pattern, *map(str, roots)]
    process = subprocess.run(command, encoding="utf-8", errors="replace", capture_output=True)
    if process.returncode not in (0, 1):
        raise RuntimeError(process.stderr)
    matches = {p: sha_file(Path(p)) for p in process.stdout.splitlines()}
    write_json(path, dict(pattern=pattern, search_roots=list(map(str, roots)), matching_files=matches,
                          previously_used_recordings_excluded=["freiburg3_long_office_household", "freiburg3_structure_texture_far",
                                                                "freiburg3_nostructure_texture_near_withloop"],
                          scope="Observable prior project exposure. No claim about backbone pretraining."))
    if matches:
        raise ValueError(f"Review prior exposure: {path}")


def main(args):
    cv2.setNumThreads(1)
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    recordings = policy["recordings"]
    if args.recording:
        selected = [rec for rec in recordings if rec["name"] == args.recording]
        if not selected:
            raise ValueError("Unregistered TUM recording")
        name = "tum_rgbd_smoke"
    else:
        selected = recordings
        name = "tum_rgbd"
    packet_root = args.data / "preparation/tco_six120_v1/tum_rgbd"
    audit_file = args.output/(name+"_exposure.json")
    audit_prior(recordings, audit_file, args.data)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(stage_recording, rec, args.data, packet_root, bool(args.recording)): rec["name"]
                for rec in selected}
        combined = {jobs[job]: job.result() for job in as_completed(jobs)}
    windows = [win for row in selected for win in combined[row["name"]][0]]
    files = {key: val[1] for key, val in combined.items()}
    verify_unique = [set(), set()]
    for row in windows:
        for views in row["source_frames"]:
            for index, signal in enumerate(("rgb", "depth")):
                key = row["recording"] + "/" + views[signal+"_id"]
                if key in verify_unique[index]:
                    raise ValueError("Source RGB or depth reused across TUM windows")
                verify_unique[index].add(key)
    if len({h for row in windows for h in row["rgb_sha256"].values()}) != 5 * len(windows):
        raise ValueError("Exact RGB payload duplicate across TUM windows")
    write_json(args.output/(name+".json"), dict(dataset="tum_rgbd", packets=str(packet_root.resolve()),
              windows=windows, source_recordings=files, site_dependence=policy["physical_coverage"],
              selectors={str(p.resolve()): sha_file(p) for p in (POLICY, Path(__file__), audit_file)},
              gt_protocol=("Real registered TUM RGB-D 16-bit axial RGB-camera depth divided by 5,000. TUM publishes its depth-scale corrections in the existing images. "
                           "Use common pinhole output with publisher color intrinsics and lens model; Freiburg3 is already undistorted. "
                           "Use one-to-one RGB/depth association within 20 ms and supplied mocap C2W orientation/translation interpolated to each timestamp. "
                           "Transform actual depth returns into the RGB camera with both poses, keep nearest measured positive-z points on that RGB lattice (0.4–5 m) and mask missing returns. "
                           "Room windows share sites; apply site/recording-aware uncertainty rather than treating them as independent physical sites."),
              source_documentation=[policy["publisher_download_index"], policy["publisher_calibration"]],
              cloud_compute_usd=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT/"results/tco_six120_v1")
    parser.add_argument("--recording", help="Stage and verify the first window of one recording")
    main(parser.parse_args())
