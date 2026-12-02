"""Prepare geographically separated five-view KITTI raw RGB and LiDAR reference packets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import time
from urllib.parse import quote
import xml.etree.ElementTree as ET
import zipfile
import zlib

import numpy as np
from PIL import Image

from prepare_tco_final_ln_data import (
    apply_pose, array_signature, save_npz, sha_file, write_json,
)


S3 = "s3.eu-central-1.amazonaws.com"
BUCKET = "/avg-kitti"
SOURCE = f"https://{S3}{BUCKET}"
DATES = ("2011_09_26", "2011_09_28", "2011_09_29", "2011_09_30", "2011_10_03")
ROOT = Path(__file__).resolve().parents[1]
DATA = Path("E:/ResearchData/TCO")
EARTH_RADIUS = 6378137.0
SEPARATION_M = 250.0
WIDTH = 518
ANCHORS = (0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875)
MEMBER = re.compile(r"(image_02|oxts|velodyne_points)/data/(\d{10})\.(png|txt|bin)$")


def digest(data):
    return hashlib.sha256(data).hexdigest()


class S3Reader:
    def __init__(self):
        self.conn = None

    def get(self, path, headers=None):
        for attempt in range(3):
            if self.conn is None:
                self.conn = http.client.HTTPSConnection(S3, timeout=30)
            try:
                self.conn.request("GET", BUCKET + path, headers=headers or {})
                response = self.conn.getresponse()
                if headers and "Range" in headers and response.status != 206:
                    status, actual_headers = response.status, response.headers
                    self.close()
                    if status < 500:
                        return status, actual_headers, b""
                    time.sleep(attempt + 1)
                    continue
                if response.status < 500:
                    return response.status, response.headers, response.read()
            except (OSError, http.client.HTTPException):
                if attempt == 2:
                    raise
            self.close()
            time.sleep(attempt + 1)
        raise OSError(f"S3 request failed: {path}")

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None


class RemoteZip(io.RawIOBase):
    """Seekable, version-pinned HTTP ranges for the ZIP directory and selected members."""

    def __init__(self, client, path):
        self.client, self.path, self.position = client, path, 0
        status, headers, self.tail = client.get(path, {"Range": "bytes=-65557"})
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("Content-Range", ""))
        if status != 206 or not match or not headers.get("ETag"):
            raise ValueError(f"Expected a versioned S3 ZIP object: {path}")
        self.tail_start, end, self.size = map(int, match.groups())
        self.etag = headers["ETag"]
        if end + 1 != self.size or len(self.tail) != self.size - self.tail_start:
            raise ValueError(f"Truncated ZIP tail: {path}")

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise OSError("Negative ZIP offset")
        return self.position

    def span(self, start, stop):
        if start >= self.tail_start:
            return self.tail[start - self.tail_start:stop - self.tail_start]
        status, headers, data = self.client.get(self.path, {
            "Range": f"bytes={start}-{stop-1}", "If-Match": self.etag,
        })
        if (status != 206 or len(data) != stop - start
                or headers.get("ETag") != self.etag
                or headers.get("Content-Range") != f"bytes {start}-{stop-1}/{self.size}"):
            raise ValueError(f"ZIP range mismatch for {self.path} at {start}:{stop}")
        return data

    def read(self, count=-1):
        start = self.position
        stop = self.size if count < 0 else min(start + count, self.size)
        if stop <= start:
            return b""
        self.position = stop
        return self.span(start, stop)

    def member(self, info, block, start):
        offset = info.header_offset - start
        header = block[offset:offset+30]
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            raise ValueError(f"ZIP local header mismatch: {info.filename}")
        skip = int.from_bytes(header[26:28], "little") + int.from_bytes(header[28:30], "little")
        offset += 30 + skip
        compressed = block[offset:offset+info.compress_size]
        if len(compressed) != info.compress_size:
            compressed = self.span(start + offset, start + offset + info.compress_size)
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(compressed, -zlib.MAX_WBITS)
        elif info.compress_type == zipfile.ZIP_STORED:
            data = compressed
        else:
            raise ValueError(f"Unsupported compression: {info.compress_type}")
        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
            raise ValueError(f"ZIP CRC or length mismatch: {info.filename}")
        return data

    def members(self, infos):
        """Group nearby members into bounded reads, retaining each member's ZIP CRC check."""
        groups = []
        for info in sorted(infos, key=lambda entry: entry.header_offset):
            end = min(self.size, info.header_offset + 30 + 512 + info.compress_size)
            if groups and info.header_offset <= groups[-1][1] + 4096 and end - groups[-1][0] <= 8 * 1024**2:
                start, stop, entries = groups[-1]
                entries.append(info)
                groups[-1] = start, max(stop, end), entries
            else:
                groups.append((info.header_offset, end, [info]))
        for start, stop, entries in groups:
            block = self.span(start, stop)
            for info in entries:
                yield info.filename, self.member(info, block, start)


def discover(read):
    paths = {}
    for date in DATES:
        query = f"?list-type=2&prefix=raw_data/{date}&max-keys=1000"
        page = query
        while page:
            status, _, data = read.get(page)
            if status != 200:
                raise OSError(f"Could not list official drive ZIPs for {date}")
            root = ET.fromstring(data)
            for item in root.findall("{*}Contents"):
                key = item.findtext("{*}Key")
                if key.endswith("_sync.zip") and int(item.findtext("{*}Size")) >= 64 * 1024**2:
                    paths[Path(key).stem.removesuffix("_sync")] = "/" + key
            token = root.findtext("{*}NextContinuationToken")
            page = query + "&continuation-token=" + quote(token, safe="") if token else None
    return paths


def sensor_index(archive):
    entries = {}
    for info in archive.infolist():
        match = MEMBER.search(info.filename)
        if match:
            entries.setdefault(match[1], {})[int(match[2])] = info
    if set(entries) != {"image_02", "oxts", "velodyne_points"}:
        raise ValueError("Archive is missing a synchronized sensor stream")
    return entries


def oxts(raw):
    values = np.fromstring(raw.decode("ascii"), sep=" ")
    if values.shape != (30,) or not np.isfinite(values).all():
        raise ValueError("Malformed OXTS record")
    return values


def horizontal_sites(records):
    lat, lon = np.radians(records[:, :2]).T
    # Common small-area, locally metric coordinates centered on Karlsruhe.
    return EARTH_RADIUS * np.column_stack((lon * math.cos(math.radians(49.0)), lat))


def candidate_windows(drive, path, listing_cache):
    cache = listing_cache / (drive + ".json")
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    client = S3Reader()
    rows = []
    try:
        raw = RemoteZip(client, path)
        with zipfile.ZipFile(raw) as archive:
            index = sensor_index(archive)
            common = sorted(set.intersection(*(set(sensor) for sensor in index.values())))
            starts = list(dict.fromkeys(common[round(span * (len(common)-5))] for span in ANCHORS)) if len(common) >= 5 else []
            possible = [list(range(start, start+5)) for start in starts]
            possible = [frames for frames in possible if set(frames) <= set(common)]
            wanted = set().union(*possible)
            names = {index["oxts"][frame].filename: frame for frame in wanted}
            data = {names[name]: oxts(value) for name, value in raw.members(index["oxts"][f] for f in wanted)}
            for frames in possible:
                records = np.stack([data[frame] for frame in frames])
                if not np.all((records[:, 25] == 4) & (records[:, 26] >= 5) & (records[:, 23] <= 5.0)):
                    continue
                xy = horizontal_sites(records)
                end_to_end = float(np.linalg.norm(xy[-1] - xy[0]))
                if 0.9 <= end_to_end <= 22.0 and np.max(np.abs(np.diff(np.unwrap(records[:, 5])))) <= 0.2:
                    rows.append(dict(drive=drive, path=path, etag=raw.etag, archive_bytes=raw.size,
                                     frames=frames, gps=records[:, :3].tolist(), xy=xy.tolist(),
                                     end_to_end_m=end_to_end, max_position_accuracy_m=float(np.max(records[:, 23]))))
    finally:
        client.close()
    write_json(cache, rows)
    return rows


def homogeneous(R, t):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, t
    return out


def parse_calib(raw):
    values = {}
    for line in raw.decode("ascii").splitlines():
        name, _, value = line.partition(":")
        if name.startswith(("R", "T", "P_rect_02", "S_rect_02")):
            values[name] = np.fromstring(value, sep=" ")
    return values


def calibration(client, date, source_cache):
    path = source_cache / (date + "_calib.zip")
    if not path.is_file():
        status, _, raw = client.get(f"/raw_data/{date}_calib.zip")
        if status != 200:
            raise OSError(f"Calibration ZIP unavailable for {date}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    with zipfile.ZipFile(path) as archive:
        cam = parse_calib(archive.read(date + "/calib_cam_to_cam.txt"))
        vel = parse_calib(archive.read(date + "/calib_velo_to_cam.txt"))
        imu = parse_calib(archive.read(date + "/calib_imu_to_velo.txt"))
    rect = homogeneous(cam["R_rect_00"].reshape(3, 3), np.zeros(3))
    projection = cam["P_rect_02"].reshape(3, 4)
    native = projection[:, :3]
    to_cam2 = homogeneous(np.eye(3), np.linalg.solve(native, projection[:, 3]))
    camera_from_velodyne = to_cam2 @ rect @ homogeneous(vel["R"].reshape(3, 3), vel["T"])
    camera_from_imu = camera_from_velodyne @ homogeneous(imu["R"].reshape(3, 3), imu["T"])
    return dict(native=native, size=tuple(cam["S_rect_02"].astype(int)), from_velo=camera_from_velodyne,
                from_imu=camera_from_imu, sha=sha_file(path), path=path)


def pose_world_from_imu(record, origin):
    lat, lon, alt, roll, pitch, yaw = record[:6]
    scale = math.cos(math.radians(origin[0]))
    lat, lon, o_lat, o_lon = np.radians([lat, lon, origin[0], origin[1]])
    trans = np.array([scale*EARTH_RADIUS*(lon-o_lon),
                      scale*EARTH_RADIUS*(np.arcsinh(np.tan(lat))-np.arcsinh(np.tan(o_lat))),
                      alt-origin[2]])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1., 0., 0.], [0., cr, -sr], [0., sr, cr]])
    Ry = np.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]])
    Rz = np.array([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]])
    return homogeneous(Rz @ Ry @ Rx, trans)


def resize_intrinsic(source_size, intrinsic):
    width, height = source_size
    size = (WIDTH, round(height * WIDTH / width / 14) * 14)
    sx, sy = np.array(size) / source_size
    resize = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
    return size, resize @ intrinsic


def lidar_reference(raw, calib, K, size, c2w):
    scan = np.frombuffer(raw, dtype="<f4").reshape(-1, 4)
    xyz = scan[np.isfinite(scan).all(axis=1), :3].astype(np.float64)
    camera = apply_pose(xyz, calib["from_velo"])
    camera = camera[(camera[:, 2] >= 0.5) & (camera[:, 2] <= 100.0)]
    uvz = camera @ K.T
    uvs = uvz[:, :2] / uvz[:, 2:]
    pixels = np.rint(uvs).astype(int)
    inside = ((pixels >= 0) & (pixels < size)).all(axis=1)
    pixels, camera = pixels[inside], camera[inside]
    idx = pixels[:, 1] * size[0] + pixels[:, 0]
    order = np.lexsort((np.arange(len(idx)), camera[:, 2], idx))
    winner = order[np.r_[True, np.diff(idx[order]) != 0]]
    if len(winner) < 1000:
        raise ValueError("Insufficient observed LiDAR pixels")
    cols, rows = pixels[winner].T
    selected = camera[winner]
    world = np.zeros((*size[::-1], 3), dtype=np.float32)
    depth = np.zeros(size[::-1], dtype=np.float32)
    world[rows, cols] = apply_pose(selected, c2w)
    depth[rows, cols] = selected[:, 2]
    roundtrip = apply_pose(world[rows, cols].astype(np.float64), np.linalg.inv(c2w))
    projected = roundtrip @ K.T
    error = float(np.max(np.abs(projected[:, :2]/projected[:, 2:] - pixels[winner])))
    if error > 0.501 or np.max(np.abs(roundtrip[:, 2] - depth[rows, cols])) > 0.0001:
        raise ValueError("LiDAR-to-RGB reprojected coordinate or camera axis mismatch")
    return world, depth, dict(valid_pixels=len(winner), valid_fraction=float((depth>0).mean()),
                              fp32_max_pixel_roundtrip=error,
                              max_depth_m=float(depth.max()), min_depth_m=float(depth[depth>0].min()))


def distance_between_windows(a, b):
    return float(np.linalg.norm(np.asarray(a["xy"])[:, None] - np.asarray(b["xy"])[None, :], axis=2).min())


def select_site(candidates, chosen):
    used = {r["drive"] for r in chosen}
    if not chosen:
        return candidates[0]
    best, separation = None, 0.0
    for candidate in candidates:
        if candidate["drive"] in used:
            continue
        nearest = min(distance_between_windows(candidate, prior) for prior in chosen)
        if nearest >= SEPARATION_M and nearest > separation:
            best, separation = candidate, nearest
    return best


def select_all(candidates, count):
    selected = []
    while len(selected) < count:
        candidate = select_site(candidates, selected)
        if candidate is None:
            raise ValueError(f"Only {len(selected)} independently separated KITTI locations")
        selected.append(candidate)
    return selected


def check_timestamps(data, index, frames):
    times = {sensor: [] for sensor in index}
    for sensor, stream in index.items():
        # Datetime64 preserves the nanoseconds in the publisher timestamp lists.
        timestamps = data[stream].decode("ascii").strip().splitlines()
        values = np.array([timestamps[frame].strip() for frame in frames], dtype="datetime64[ns]")
        if np.isnat(values).any() or (np.diff(values).astype("timedelta64[ms]").astype(int) < 80).any():
            raise ValueError(f"Malformed or nonconsecutive timestamps: {sensor}")
        times[sensor] = values
    camera = times["image_02"].astype("int64")
    delta_ms = {sensor: (values.astype("int64") - camera) / 1e6 for sensor, values in times.items()}
    if any(np.max(np.abs(values)) > 65.0 for values in delta_ms.values()):
        raise ValueError(f"Unexpected nominal camera/scan/OXTS synchronization: {delta_ms}")
    return {sensor: values.tolist() for sensor, values in delta_ms.items()}


def save_source(cache, filename, data):
    member = PurePosixPath(filename)
    if member.is_absolute() or ".." in member.parts or "\\" in filename or ":" in filename:
        raise ValueError(f"Unsafe KITTI ZIP member name: {filename}")
    path = cache / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Cached KITTI bytes differ: {path}")
    else:
        temp = path.with_suffix(path.suffix + ".partial")
        temp.write_bytes(data)
        temp.replace(path)


def stage_window(row, calib, packet_root, source_cache):
    drive, frames = row["drive"], row["frames"]
    client = S3Reader()
    try:
        raw = RemoteZip(client, row["path"])
        if raw.etag != row["etag"] or raw.size != row["archive_bytes"]:
            raise ValueError(f"Source drive archive changed: {drive}")
        with zipfile.ZipFile(raw) as archive:
            index = sensor_index(archive)
            timestamps = {sensor: stream[frames[0]].filename.split("/data/")[0] + "/timestamps.txt"
                          for sensor, stream in index.items()}
            infos = [index[s][f] for s in index for f in frames] + [archive.getinfo(p) for p in timestamps.values()]
            local = {info.filename: source_cache / info.filename for info in infos}
            missing = [info for info in infos if not local[info.filename].is_file()]
            for name, value in raw.members(missing):
                save_source(source_cache, name, value)
            data = {name: path.read_bytes() for name, path in local.items()}
            for info in infos:
                if zlib.crc32(data[info.filename]) != info.CRC or len(data[info.filename]) != info.file_size:
                    raise ValueError(f"Cached member ZIP CRC mismatch: {info.filename}")
    finally:
        client.close()
    timestamp_offsets = check_timestamps(data, timestamps, frames)
    records = np.stack([oxts(data[index["oxts"][f].filename]) for f in frames])
    if not np.array_equal(records[:, :3], row["gps"]):
        raise ValueError("Acquired OXTS positions disagree with selected GPS metadata")
    size, K = resize_intrinsic(calib["size"], calib["native"])
    output = dict(images=[], extrs=[], intrs=[], pointclouds=[], valid_mask=[], depth=[])
    origin = records[0, :3]
    first_world_from_camera = pose_world_from_imu(records[0], origin) @ np.linalg.inv(calib["from_imu"])
    case_from_world = np.linalg.inv(first_world_from_camera)
    frame_ids, rgb_hashes, checks = [], {}, []
    for frame, record in zip(frames, records):
        rgb_name = index["image_02"][frame].filename
        with Image.open(io.BytesIO(data[rgb_name])) as image:
            if image.size != calib["size"] or image.mode != "RGB":
                raise ValueError(f"Camera raster differs from released calibration: {rgb_name}")
            rgb = np.asarray(image.resize(size, Image.Resampling.LANCZOS)).transpose(2, 0, 1)
        c2w = case_from_world @ pose_world_from_imu(record, origin) @ np.linalg.inv(calib["from_imu"])
        world, depth, check = lidar_reference(data[index["velodyne_points"][frame].filename], calib, K, size, c2w)
        output["images"].append(rgb.astype(np.float32) / np.float32(255))
        output["extrs"].append(np.linalg.inv(c2w)[:3].astype(np.float32))
        output["intrs"].append(K.astype(np.float32))
        output["pointclouds"].append(world)
        output["valid_mask"].append(depth > 0)
        output["depth"].append(depth)
        frame_ids.append(rgb_name)
        rgb_hashes[rgb_name] = digest(data[rgb_name])
        checks.append(dict(frame=rgb_name, **check))
    model = {key: np.stack(output[key]) for key in ("images", "extrs", "intrs")}
    reference = {key: np.stack(output[key]) for key in ("pointclouds", "valid_mask", "depth")}
    if any(not np.isfinite(value).all() for value in (*model.values(), *reference.values())):
        raise ValueError(f"Nonfinite packet: {drive}")
    slug = "kitti__" + drive
    return dict(dataset="kitti", slug=slug, room=drive, site_group="kitti_raw_" + drive, frames=frame_ids,
                raster=list(size[::-1]), rgb_sha256=rgb_hashes,
                input_file_sha256=save_npz(packet_root/"model"/(slug+".npz"), model),
                reference_file_sha256=save_npz(packet_root/"reference"/(slug+".npz"), reference),
                input_sha256=array_signature(dict(rgb=model["images"], poses=model["extrs"], intrinsics=model["intrs"])),
                reference_sha256=array_signature(dict(surface=reference["pointclouds"], mask=reference["valid_mask"])),
                source_member_sha256={name: digest(contents) for name, contents in sorted(data.items())},
                model_rgb_sha256=[digest(np.ascontiguousarray(rgb).tobytes()) for rgb in model["images"]],
                source_url=SOURCE+row["path"], source_archive_etag=row["etag"], source_archive_bytes=row["archive_bytes"],
                calibration_url=SOURCE+f"/raw_data/{drive[:10]}_calib.zip", calibration_sha256=calib["sha"],
                nominal_timestamp_offset_from_rgb_ms=timestamp_offsets, reference_pixel_checks=checks,
                gps_positions_latitude_longitude_altitude=row["gps"],
                source_frames=frames, end_to_end_m=row["end_to_end_m"], horizontal_gps_accuracy_m=row["max_position_accuracy_m"])


def exposure_audit(output, roots):
    root = Path(__file__).resolve().parents[1]
    target = r"2011_(09_(26|28|29|30)|10_03)_drive_[0-9]{4}|\bKITTI\b"
    suffixes = ("json", "jsonl", "csv", "tsv", "md", "txt", "yaml", "yml")
    types = [item for ext in suffixes for item in ("--glob", "*." + ext)]
    # The source inventory and this study's releases are not past exposure records.
    exclusion = ["--glob", "!**/tco_six120*", "--glob", "!**/tco_six120*/**"]
    command = ["rg", "--files-with-matches", "--ignore-case", *types, *exclusion, target, *map(str, roots)]
    proc = subprocess.run(command, cwd=root, encoding="utf-8", errors="replace", capture_output=True)
    if proc.returncode not in (0, 1):
        raise RuntimeError(proc.stderr)
    matches = {str(Path(p).resolve()): sha_file(Path(p)) for p in sorted(proc.stdout.splitlines())}
    write_json(output, dict(search_roots=list(map(str, roots)), pattern=target,
                            files_with_project_mentions=matches,
                            policy="Fresh means absent from earlier project input, evaluation, or development evidence. Public data may occur in a backbone's undisclosed pretraining. No previous KITTI scene records were found."))
    if matches:
        raise ValueError(f"Review the KITTI exposure evidence at {output}")


def main(args):
    packet_root = args.data / "preparation/tco_six120_v1/kitti"
    sources = args.data / "data/kitti_raw"
    destination = args.output
    audit = destination / "kitti_exposure.json"
    exposure_audit(audit, [ROOT/p for p in ("configs", "docs", "manifests", "results")] + [args.data/"research_results"])
    client = S3Reader()
    try:
        paths = discover(client)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {drive: pool.submit(candidate_windows, drive, path, sources/"six120_gps")
                    for drive, path in paths.items()}
            candidates = []
            for drive, job in jobs.items():
                records = job.result()
                candidates.extend(records)
                if args.verbose:
                    print(drive, len(records), flush=True)
        selected = select_all(candidates, args.count)
        calibrations = {date: calibration(client, date, sources) for date in sorted({r["drive"][:10] for r in selected})}
    finally:
        client.close()
    def separation(row):
        others = [other for other in selected if row is not other]
        return min(distance_between_windows(row, other) for other in others) if others else None
    selector = destination / "kitti_selection.json"
    write_json(selector, dict(minimum_pairwise_frame_center_separation_m=SEPARATION_M,
                              candidates=len(candidates), drives_scanned=len(paths),
                              windows=[dict(row, nearest_other_window_m=separation(row)) for row in selected]))
    print(f"Selected {len(selected)} separate road locations from {len(candidates)} candidates", flush=True)
    windows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(stage_window, row, calibrations[row["drive"][:10]], packet_root, sources/"members")
                for row in selected]
        for row, job in zip(selected, jobs):
            window = job.result()
            window["nearest_other_window_m"] = separation(row)
            windows.append(window)
            print(f"Staged {window['slug']} at {window['raster']} on {len(windows)}/{len(selected)} sites", flush=True)
    if len({h for window in windows for h in window["rgb_sha256"].values()}) != 5 * len(windows):
        raise ValueError("Selected raw RGB content overlaps")
    write_json(destination / "kitti.json", dict(
        dataset="kitti", packets=str(packet_root.resolve()), windows=windows,
        selectors={str(p.resolve()): sha_file(p) for p in (Path(__file__), audit, selector)},
        gt_protocol=("KITTI raw synchronized rectified left color (image_02) plus measured Velodyne HDL-64E. "
                     "Released calibrated transforms project direct scan returns to the patch-aligned RGB lattice. "
                     "Pixels retain the nearest camera-axis metric depth and measured 3D hit, limited to 0.5–100 m; rays lacking returns are unscored. "
                     "Released OXTS GPS/IMU and calibrated lever arm give W2C, re-expressed relative to the first RGB camera. "
                     "Sparse coverage, rolling scan timing, viewpoint occlusion, dynamic motion and pose uncertainty affect comparisons. "
                     "The sparse reference directly supports valid-pixel depth metrics. Dense normal or visible surface completeness claims require separate validation. "
                     "Sites are distinct local road segments, one window per drive and ≥250 m between all inter-window GPS sample pairs."),
        source_documentation=["https://www.cvlibs.net/datasets/kitti/raw_data.php", "https://registry.opendata.aws/kitti/"],
        cloud_compute_usd=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT/"results/tco_six120_v1")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verbose", action="store_true")
    main(parser.parse_args())
