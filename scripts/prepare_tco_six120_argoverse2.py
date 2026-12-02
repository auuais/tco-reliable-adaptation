"""Prepare disjoint Argoverse 2 Sensor validation windows from anonymous S3."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import combinations
import re
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from prepare_tco_final_ln_data import array_signature, save_npz, write_json
from tco_final_ln_protocol import ROOT, read, sha


DATASET = "argoverse2"
FILES = Path("E:/ResearchData/TCO/preparation/tco_six120_v1")
PACKETS = FILES / DATASET
SOURCE = FILES / "av2_source"
PUBLIC = ROOT / "results/tco_six120_v1"
INVENTORY = PUBLIC / "argoverse2_inventory.json"
SELECTION = PUBLIC / "argoverse2_selection.json"
EXPOSURE = PUBLIC / "argoverse2_exposure.json"
RELEASE = PUBLIC / "argoverse2_release.json"
S3 = "https://argoverse.s3.amazonaws.com/"
BASE = "datasets/av2/sensor/val/"
CAMERA = "ring_front_left"
WIDTH, HEIGHT = 518, 392
SITE_SEPARATION_M = 250.0
SUPPORT_MINIMUM = 1000
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
GUIDE = "https://argoverse.github.io/user-guide/datasets/sensor.html"
DOWNLOAD = "https://argoverse.github.io/user-guide/getting_started.html#download-the-datasets"
CITY_PATTERN = re.compile(r"_([A-Z]{3})_city_\d+\.json$")


@cache
def dependencies():
    local = FILES / "av2_python"
    if local.is_dir():
        sys.path.insert(0, str(local))
    import pyarrow.feather
    from scipy.spatial.transform import Rotation, Slerp

    return pyarrow.feather, Rotation, Slerp


def request(url):
    for attempt in range(4):
        try:
            return urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=30)
        except (URLError, TimeoutError) as exc:
            retryable = not isinstance(exc, HTTPError) or exc.code in (429, 500, 502, 503, 504)
            if attempt == 3 or not retryable:
                raise
            time.sleep(0.5 * 2**attempt)


def s3_list(prefix, delimiter=None):
    query = {"list-type": 2, "prefix": prefix}
    if delimiter:
        query["delimiter"] = delimiter
    keys, prefixes = {}, []
    while True:
        with request(S3 + "?" + urlencode(query)) as result:
            page = ET.fromstring(result.read())
        for row in page.findall("s3:Contents", NS):
            name = row.findtext("s3:Key", namespaces=NS)
            keys[name] = dict(size=int(row.findtext("s3:Size", namespaces=NS)), etag=row.findtext("s3:ETag", namespaces=NS))
        prefixes.extend(row.findtext("s3:Prefix", namespaces=NS) for row in page.findall("s3:CommonPrefixes", NS))
        next_token = page.findtext("s3:NextContinuationToken", namespaces=NS)
        if not next_token:
            return keys, prefixes
        query["continuation-token"] = next_token


def acquire(key, expected=None):
    if not key.startswith(BASE):
        raise ValueError(f"Unexpected Argoverse prefix: {key}")
    local = SOURCE / key.removeprefix(BASE)
    evidence = local.with_suffix(local.suffix + ".json")
    if not evidence.is_file():
        local.parent.mkdir(parents=True, exist_ok=True)
        temp = local.with_suffix(local.suffix + ".partial")
        with request(S3 + quote(key)) as stream:
            metadata = dict(size=int(stream.headers["Content-Length"]), etag=stream.headers["ETag"])
            if expected is not None and metadata != expected:
                raise ValueError(f"Publisher object differs from locked listing: {key}")
            data = stream.read(metadata["size"] + 1)
        if len(data) != metadata["size"]:
            raise ValueError(f"Truncated publisher object: {key}")
        temp.write_bytes(data)
        temp.replace(local)
        write_json(evidence, dict(key=key, sha256=sha(local), **metadata))
    saved = read(evidence)
    if (saved["key"] != key or saved["sha256"] != sha(local) or expected is not None
            and {name: saved[name] for name in ("size", "etag")} != expected):
        raise ValueError(f"Cached Argoverse object changed: {key}")
    return local, saved


def feather(path):
    library, _, _ = dependencies()
    return library.read_table(path).to_pydict()


def transform(record):
    _, rotation, _ = dependencies()
    result = np.eye(4)
    result[:3, :3] = rotation.from_quat([record[name] for name in ("qx", "qy", "qz", "qw")]).as_matrix()
    result[:3, 3] = [record[name] for name in ("tx_m", "ty_m", "tz_m")]
    return result


def interpolate(trajectory, queries):
    _, rotation, slerp = dependencies()
    ts = np.array(trajectory["timestamp_ns"], dtype=np.int64)
    origin = ts[0]
    time_seconds = (ts - origin) * 1e-9
    instant = (np.asarray(queries, dtype=np.int64) - origin) * 1e-9
    if (np.diff(ts) <= 0).any() or (instant < time_seconds[0]).any() or (instant > time_seconds[-1]).any():
        raise ValueError("Timestamp outside published pose interpolation")
    orientations = rotation.from_quat(np.column_stack([trajectory[key] for key in ("qx", "qy", "qz", "qw")]))
    result = np.broadcast_to(np.eye(4), (len(queries), 4, 4)).copy()
    result[:, :3, :3] = slerp(time_seconds, orientations)(instant).as_matrix()
    result[:, :3, 3] = np.column_stack([np.interp(instant, time_seconds, trajectory[key])
                                        for key in ("tx_m", "ty_m", "tz_m")])
    return result


def nearest_records(rgb, sweeps, bounds):
    times = np.array(sorted(rgb), dtype=np.int64)
    if not len(times):
        return []
    pairs = []
    for sweep in sorted(sweeps):
        image = int(times[np.argmin(np.abs(times - sweep))])
        if abs(image - sweep) <= 25_000_000 and all(bounds[0] <= ts <= bounds[1] for ts in (image, sweep)):
            pairs.append((image, sweep))
    return pairs


def choose_window(pairs, poses):
    centers, forwards = poses[:, :3, 3], poses[:, :3, 2]
    best = None
    for stride in range(1, 6):
        for start in range(len(pairs) - 4 * stride):
            indices = np.arange(start, start + 5 * stride, stride)
            timestamps = [pairs[index][0] for index in indices]
            if len(set(timestamps)) != 5 or timestamps[-1] - timestamps[0] > 2_500_000_000:
                continue
            xyz, unit_z = centers[indices], forwards[indices]
            adjacent = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
            endpoint = np.linalg.norm(xyz[-1] - xyz[0])
            angle = np.arccos(np.clip(np.sum(unit_z[1:] * unit_z[:-1], axis=1), -1, 1))
            if (adjacent < .65).any() or (adjacent > 3.).any() or not 4 <= endpoint <= 10 or (angle > np.deg2rad(10)).any():
                continue
            order = (abs(float(endpoint) - 6), abs(len(pairs) / 2 - indices[2]), start, stride)
            if best is None or order < best[0]:
                best = order, indices, adjacent, float(endpoint)
    return best


def timestamps(prefix, suffix):
    contents, _ = s3_list(prefix)
    return {int(PurePosixPath(key).stem): dict(key=key, **value) for key, value in contents.items() if key.endswith(suffix)}


def scout(path):
    log = PurePosixPath(path).name
    map_objects, _ = s3_list(path + "map/")
    city_files = [(key, CITY_PATTERN.search(key)) for key in map_objects if "log_map_archive_" in key]
    if len(city_files) != 1 or not city_files[0][1]:
        return dict(log=log, rejected="No unambiguous publisher city map key")
    city_key, match = city_files[0]
    pose_path, pose_source = acquire(path + "city_SE3_egovehicle.feather")
    calibration, calibration_source = acquire(path + "calibration/egovehicle_SE3_sensor.feather")
    trajectory = feather(pose_path)
    extrinsics = feather(calibration)
    i = extrinsics["sensor_name"].index(CAMERA)
    vehicle_camera = transform({name: values[i] for name, values in extrinsics.items()})
    rgb = timestamps(path + f"sensors/cameras/{CAMERA}/", ".jpg")
    lidar = timestamps(path + "sensors/lidar/", ".feather")
    pairs = nearest_records(rgb, lidar, (min(trajectory["timestamp_ns"]), max(trajectory["timestamp_ns"])))
    if len(pairs) < 5:
        return dict(log=log, rejected="Insufficient synchronized measurements")
    camera_to_city = interpolate(trajectory, [camera_ts for camera_ts, _ in pairs]) @ vehicle_camera
    best = choose_window(pairs, camera_to_city)
    if best is None:
        return dict(log=log, rejected="No five-view pose-eligible window")
    _, indices, adjacent, endpoint = best
    picked = [pairs[index] for index in indices]
    return dict(log=log, prefix=path, city=match.group(1), city_map=dict(key=city_key, **map_objects[city_key]),
                city_camera_centers_m=camera_to_city[indices, :3, 3].tolist(), adjacent_baseline_m=adjacent.tolist(),
                endpoint_baseline_m=endpoint, trajectory=pose_source, extrinsics=calibration_source,
                frames=[image for image, _ in picked], lidar_frames=[sweep for _, sweep in picked],
                rgb_sources=[rgb[image] for image, _ in picked], lidar_sources=[lidar[sweep] for _, sweep in picked])


def inspect_exposure(log_ids):
    # Scan historical registrations and text reports for AV2 log use; ignore
    # the current study's intake, which necessarily names fresh publisher IDs.
    pattern = "argoverse|av2[ /_-]+sensor|" + "|".join(log_ids)
    command = ["rg", "-i", "-l", "-e", pattern, "-g", "*.json", "-g", "*.jsonl", "-g", "*.md", "-g", "*.txt",
               "-g", "*.csv", "-g", "!**/tco_six120_v1*/**", "-g", "!**/tco_six120_v1*.json", "-g", "!*six120*",
               "manifests", "results", "reports", "docs", "E:/ResearchData/TCO/research_results"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=75)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr)
    hits, exposed = [], set()
    for file in result.stdout.splitlines():
        path = (ROOT / file).resolve()
        content = path.read_text(encoding="utf-8", errors="replace").lower()
        seen = sorted(log for log in log_ids if log in content)
        hits.append(dict(file=path.as_posix(), sha256=sha(path), matched_validation_log_ids=seen))
        exposed.update(seen)
    return dict(excluded_log_ids=sorted(exposed), text_matches=hits)


def gap(a, b):
    if a["city"] != b["city"]:
        return float("inf")
    xa, xb = np.asarray(a["city_camera_centers_m"]), np.asarray(b["city_camera_centers_m"])
    return float(np.linalg.norm(xa[:, None, :2] - xb[None, :, :2], axis=2).min())


def select(candidates):
    cities = sorted({row["city"] for row in candidates})
    picked = []
    while len(picked) < 20:
        for city in cities:
            previous = [value for value in picked if value["city"] == city]
            viable = [(min((gap(row, item) for item in previous), default=float("inf")), row["log"], row)
                      for row in candidates if row["city"] == city]
            viable = [item for item in viable if item[0] >= SITE_SEPARATION_M]
            if viable:
                distance, _, row = min(viable, key=lambda item: (-item[0], item[1]))
                picked.append(dict(row, prior_site_distance_m=float(distance) if np.isfinite(distance) else None))
                if len(picked) == 20:
                    return picked
        if not any(all(gap(row, p) >= SITE_SEPARATION_M for p in picked) for row in candidates):
            break
    raise ValueError(f"Found only {len(picked)} distinct geo-separated Argoverse sites")


def survey(workers):
    if INVENTORY.is_file():
        return read(INVENTORY)
    _, paths = s3_list(BASE, "/")
    paths = sorted(path for path in paths if re.fullmatch(r"[0-9a-f-]{36}", PurePosixPath(path).name))
    exposure = inspect_exposure([PurePosixPath(path).name for path in paths])
    write_json(EXPOSURE, exposure)
    accepted = [path for path in paths if PurePosixPath(path).name not in exposure["excluded_log_ids"]]
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(scout, accepted):
            rows.append(row)
            if len(rows) % 20 == 0:
                print("AV2 metadata surveyed", len(rows), "of", len(accepted), flush=True)
    report = dict(dataset=DATASET, publisher_listing=BASE, listed_logs=len(paths), eligible_logs=sum("city" in row for row in rows),
                  candidates=rows, exposure_sha256=sha(EXPOSURE))
    write_json(INVENTORY, report)
    return report


def measure_reference(points, lidar_to_local, local_to_image, intrinsics):
    world = points @ lidar_to_local[:3, :3].T + lidar_to_local[:3, 3]
    camera = world @ local_to_image[:3, :3].T + local_to_image[:3, 3]
    valid = np.isfinite(camera).all(axis=1) & (camera[:, 2] >= .5) & (camera[:, 2] <= 80)
    world, camera = world[valid], camera[valid]
    pixels = camera @ intrinsics.T
    uv = pixels[:, :2] / pixels[:, 2:]
    rounded = np.rint(uv).astype(np.int64)
    inside = ((rounded >= 0) & (rounded < (WIDTH, HEIGHT))).all(axis=1)
    rounded, camera, world, uv = rounded[inside], camera[inside], world[inside], uv[inside]
    pixel = rounded[:, 1] * WIDTH + rounded[:, 0]
    order = np.lexsort((np.arange(len(pixel)), camera[:, 2], pixel))
    ids = pixel[order]
    nearest = order[np.r_[True, ids[1:] != ids[:-1]]] if len(ids) else order
    x, y = rounded[nearest].T
    surface = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    support = np.zeros((HEIGHT, WIDTH), dtype=bool)
    depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    surface[y, x], depth[y, x], support[y, x] = world[nearest], camera[nearest, 2], True
    error = float(np.abs(uv[nearest] - rounded[nearest]).max()) if len(nearest) else None
    return surface, support, depth, error


def packets(row):
    log = row["log"]
    slug = f"av2__{log.replace('-', '_')}"
    pose_path, _ = acquire(row["trajectory"]["key"])
    extr_path, _ = acquire(row["extrinsics"]["key"])
    intr_path, intr_source = acquire(row["prefix"] + "calibration/intrinsics.feather")
    ego_poses = feather(pose_path)
    extr, intr = feather(extr_path), feather(intr_path)
    ei, ii = extr["sensor_name"].index(CAMERA), intr["sensor_name"].index(CAMERA)
    ego_cam = transform({name: values[ei] for name, values in extr.items()})
    width, height = int(intr["width_px"][ii]), int(intr["height_px"][ii])
    if (width, height) != (2048, 1550):
        raise ValueError(f"Unexpected landscape camera calibration: {log}")
    k = np.array([[intr["fx_px"][ii], 0, intr["cx_px"][ii]], [0, intr["fy_px"][ii], intr["cy_px"][ii]], [0, 0, 1]])
    sx, sy = WIDTH / width, HEIGHT / height
    k = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ k
    cameras = interpolate(ego_poses, row["frames"]) @ ego_cam
    sweeps = interpolate(ego_poses, row["lidar_frames"])
    city_origin = cameras[0, :3, 3].copy()
    if not np.allclose(cameras[:, :3, 3], row["city_camera_centers_m"], atol=1e-8, rtol=0):
        raise ValueError(f"Pose center differs from site-selection evidence: {log}")
    cameras[:, :3, 3] -= city_origin
    sweeps[:, :3, 3] -= city_origin
    world_to_camera = np.linalg.inv(cameras)
    images, surfaces, masks, depths, provenance, pixel_errors = [], [], [], [], [], []
    for image_meta, lidar_meta, lidar_pose, model_pose in zip(row["rgb_sources"], row["lidar_sources"], sweeps, world_to_camera):
        rgb, rgb_source = acquire(image_meta["key"], {key: image_meta[key] for key in ("size", "etag")})
        lidar, lidar_source = acquire(lidar_meta["key"], {key: lidar_meta[key] for key in ("size", "etag")})
        with Image.open(rgb) as frame:
            if frame.size != (width, height):
                raise ValueError(f"RGB geometry differs from published intrinsics: {rgb}")
            resized = np.asarray(frame.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))
        images.append(resized.transpose(2, 0, 1).astype(np.float32) / 255.0)
        measured = feather(lidar)
        points = np.column_stack([measured[name] for name in ("x", "y", "z")])
        surface, mask, depth, error = measure_reference(points, lidar_pose, model_pose, k)
        if int(mask.sum()) < SUPPORT_MINIMUM or error > .50001:
            raise ValueError(f"Insufficient or invalid measured support for {lidar}")
        surfaces.append(surface)
        masks.append(mask)
        depths.append(depth)
        provenance.append(dict(rgb=rgb_source, lidar=lidar_source))
        pixel_errors.append(error)
    model = dict(images=np.stack(images), extrs=world_to_camera[:, :3].astype(np.float32),
                 intrs=np.tile(k, (5, 1, 1)).astype(np.float32))
    reference = dict(pointclouds=np.stack(surfaces), valid_mask=np.stack(masks), depth=np.stack(depths))
    model_hash = save_npz(PACKETS / "model" / (slug + ".npz"), model)
    reference_hash = save_npz(PACKETS / "reference" / (slug + ".npz"), reference)
    print("AV2 packet", log, [int(mask.sum()) for mask in masks], flush=True)
    return dict(row, slug=slug, dataset=DATASET, room=f'Argoverse 2 {row["city"]}/{log}', site_group=f'{row["city"]}/{log}',
                raster=[HEIGHT, WIDTH], source_rgb_camera=CAMERA, reference_intrinsics_source=intr_source,
                local_world_origin_city_m=city_origin.tolist(), source_data=provenance, phase="data_intake",
                lidar_rgb_timestamp_gap_ms=[abs(a-b) / 1e6 for a, b in zip(row["frames"], row["lidar_frames"])],
                valid_pixels=[int(mask.sum()) for mask in masks], max_projection_rounding_px=max(pixel_errors),
                rgb_sha256=[pair["rgb"]["sha256"] for pair in provenance], input_file_sha256=model_hash,
                reference_file_sha256=reference_hash,
                input_sha256=array_signature(dict(rgb=model["images"], poses=model["extrs"], intrinsics=model["intrs"])),
                reference_sha256=array_signature(dict(surface=reference["pointclouds"], mask=reference["valid_mask"])))


def prepare(workers):
    inventory = survey(workers)
    selected = select([row for row in inventory["candidates"] if "city" in row])
    pairs = [gap(a, b) for a, b in combinations(selected, 2) if a["city"] == b["city"]]
    write_json(SELECTION, dict(windows=selected, inventory_sha256=sha(INVENTORY), minimum_same_city_separation_m=min(pairs),
                               site_separation_floor_m=SITE_SEPARATION_M, camera=CAMERA, depth_support_min=SUPPORT_MINIMUM,
                               window_rule="Nearest distinct LiDAR pair within 25 ms for each view. Five views with the same "
                               "sweep-index stride (1 to 5), adjacent baseline 0.65 to 3 m, endpoint 4 to 10 m, "
                               "adjacent optical-axis change at most 10 degrees and camera span at most 2.5 s. Minimize "
                               "absolute distance to a 6 m baseline with ties nearest log center, earliest start and "
                               "shortest stride. Cycle through cities alphabetically and maximize minimum within-city "
                               "horizontal inter-window camera distances, with ties by log identifier. One window per log."))
    with ThreadPoolExecutor(max_workers=min(workers, 6)) as pool:
        windows = list(pool.map(packets, selected))
    selectors = {path.resolve().as_posix(): sha(path) for path in (Path(__file__), INVENTORY, EXPOSURE, SELECTION)}
    write_json(RELEASE, dict(dataset=DATASET, packets=PACKETS.as_posix(), windows=windows,
                            selectors=selectors, publisher_guide=GUIDE, publisher_download=DOWNLOAD,
                            minimum_same_city_separation_m=min(pairs), cloud_compute_usd=0,
                            gt_protocol="AV2 Sensor official validation split. Sparse measured LiDAR in the publisher's "
                            "ego frame at sweep timestamp, mapped via interpolated city poses into undistorted front-left "
                            "RGB within 25 ms. For each 518×392 RGB lattice pixel, retain the nearest valid sample in "
                            "0.5–80 m camera axial range. No depth completion. Reference world coordinates use city axes "
                            "and the first camera center as origin. Dynamic objects remain within the sensor timing limit."))
    print(RELEASE, sha(RELEASE), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("survey", "prepare"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    dependencies()
    if args.action == "survey":
        survey(args.workers)
    else:
        prepare(args.workers)


if __name__ == "__main__":
    main()
