"""Audit, lock and stage isolated five-view ARKitScenes/Faro packets."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

import prepare_tco_precision_fresh_sites as earlier
import prepare_tco_final_ln_arkit as arkit
from prepare_tco_final_ln_data import apply_pose, array_signature, save_npz, verify_fixture_and_packet
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_hypersim_range import RangeFile


STUDY = "tco_precision_independent_scans_v1"
REGISTRATION = ROOT / "manifests" / (STUDY + ".json")
PLAN = ROOT / "docs/TCO_PRECISION_INDEPENDENT_SCANS.md"
LOCK = ROOT / "manifests" / (STUDY + "_sites.json")
PUB = ROOT / "results" / STUDY
AUDIT = PUB / "source_exposure.json"
PACKETS = PUB / "fresh_packets.json"
PREP = earlier.PREP.parent / STUDY
SPLIT = "Validation"
ASSETS = ("lowres_wide", "lowres_wide_intrinsics", "highres_depth", "wide_intrinsics")
TRAJECTORY = "lowres_wide.traj"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_url(video, filename):
    if type(video) is not int or video <= 0:
        raise ValueError("Invalid ARKitScenes video")
    return f"{arkit.PUBLISHER}/{SPLIT}/{video}/{filename}"


def publisher_response(request, consume):
    for retry in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                return consume(response)
        except (URLError, TimeoutError) as exc:
            if retry == 2 or (isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504)):
                raise
            time.sleep(1 + retry)


class RawArchive(RangeFile):
    def __init__(self, video, asset):
        io.RawIOBase.__init__(self)
        if asset not in ASSETS:
            raise ValueError("Unregistered publisher archive")
        self.url = source_url(video, asset + ".zip")
        request = Request(self.url, method="HEAD", headers={"Accept-Encoding": "identity"})
        self.length, self.etag = publisher_response(
            request, lambda response: (int(response.headers["Content-Length"]), response.headers["ETag"]))
        if self.length <= 0 or not self.etag:
            raise ValueError("Unidentified publisher archive")
        self.pos = self.received = self.requests = 0


@contextmanager
def archive(video, asset, expected=None):
    with RawArchive(video, asset) as stream:
        source = dict(url=stream.url, bytes=stream.length, etag=stream.etag)
        if expected is not None and source != expected:
            raise ValueError("Publisher archive identity changed")
        with zipfile.ZipFile(stream) as data:
            yield data, source


def get_trajectory(video):
    url = source_url(video, TRAJECTORY)
    cap = 8 * 1024 ** 2
    request = Request(url, headers={"Accept-Encoding": "identity"})
    data, etag = publisher_response(request, lambda response: (response.read(cap + 1), response.headers["ETag"]))
    source = dict(url=url, bytes=len(data), etag=etag)
    if not data or len(data) > cap or not source["etag"]:
        raise ValueError("Invalid publisher trajectory response")
    return data, source


def calibration(data, size):
    values = np.fromstring(data.decode("ascii"), sep=" ")
    if (values.shape != (6,) or not np.isfinite(values).all() or tuple(values[:2]) != size
            or min(values[2:4]) <= 0):
        raise ValueError("Unsupported publisher calibration")
    _, _, fx, fy, cx, cy = values
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def brackets(times, t, max_gap):
    i = bisect_left(times, t)
    if i < len(times) and times[i] == t:
        return t, t
    if 0 < i < len(times) and times[i] - times[i - 1] <= max_gap:
        return times[i - 1], times[i]
    return None


def camera(poses, t, bracket):
    lo, hi = bracket
    if lo == hi:
        return np.linalg.inv(poses[lo])
    a = (t - lo) / (hi - lo)
    c2w = np.linalg.inv(np.stack([poses[lo], poses[hi]]))
    result = np.eye(4)
    result[:3, :3] = Slerp([0., 1.], Rotation.from_matrix(c2w[:, :3, :3]))([a]).as_matrix()[0]
    result[:3, 3] = (1 - a) * c2w[0, :3, 3] + a * c2w[1, :3, 3]
    return result


def member_listing(video, asset):
    suffix = "pincam" if asset.endswith("_intrinsics") else "png"
    with archive(video, asset) as (data, source):
        return arkit.frame_members(data, video, suffix), source


def lock_window(pair, group):
    video, visit = pair
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = {asset: pool.submit(member_listing, video, asset) for asset in ASSETS}
        trajectory = pool.submit(get_trajectory, video)
        listings = {asset: future.result() for asset, future in pending.items()}
        raw_trajectory, trajectory_source = trajectory.result()
    poses, _ = arkit.parse_trajectory(raw_trajectory.decode("ascii"))
    pose_times = sorted(poses)
    sources = {asset: listing[1] for asset, listing in listings.items()}
    members = {asset: listing[0] for asset, listing in listings.items()}
    dense = sorted(members["lowres_wide"].keys() & members["lowres_wide_intrinsics"].keys())
    pose_bounds = {t: b for t in dense if (b := brackets(pose_times, t, 150)) is not None}
    dense = list(pose_bounds)
    sparse = sorted(pose_bounds.keys() & members["highres_depth"].keys() & members["wide_intrinsics"].keys())
    centers = {t: camera(poses, t, pose_bounds[t])[:3, 3] for t in sparse}
    for distance2, stride, start, end, frames in earlier.central_windows(sparse, False):
        start_dense = bisect_left(dense, frames[0])
        end_dense = bisect_right(dense, frames[-1])
        gaps = np.diff(dense[start_dense:end_dense])
        baseline = float(np.linalg.norm(centers[frames[0]] - centers[frames[-1]]))
        if gaps.max() <= 350 and .05 <= baseline <= .75:
            break
    else:
        raise ValueError("No five-view window from the registered time/pose rules")
    selected = {asset: [lookup[t] for t in frames] for asset, lookup in members.items()}
    hashes = {}
    # Reference data is deliberately represented by ZIP member names alone at this stage.
    for asset in ("lowres_wide", "lowres_wide_intrinsics", "wide_intrinsics"):
        with archive(video, asset, sources[asset]) as (data, _):
            payloads = [data.read(name) for name in selected[asset]]
        if asset.endswith("_intrinsics"):
            size = (1920, 1440) if asset == "wide_intrinsics" else (256, 192)
            for payload in payloads:
                calibration(payload, size)
        hashes[asset] = [digest(payload) for payload in payloads]
    return dict(visit=visit, video=video, site_group=group, split=SPLIT, frames=frames, stride=stride,
                start_index=start, end_index=end, central_distance_twice=distance2, baseline_m=baseline,
                elapsed_ms=frames[-1] - frames[0], frame_gaps_ms=np.diff(frames).tolist(),
                dense_max_gap_ms=int(gaps.max()), pose_brackets_ms=[list(pose_bounds[t]) for t in frames],
                pose_interpolation_weights=[(t - lo) / (hi - lo) if lo != hi else 0.
                                            for t, (lo, hi) in zip(frames, (pose_bounds[t] for t in frames))],
                archive_sources=sources, members=selected, trajectory_source=trajectory_source,
                trajectory_sha256=digest(raw_trajectory), rgb_sha256=hashes["lowres_wide"],
                calibration_sha256=hashes["lowres_wide_intrinsics"],
                wide_calibration_sha256=hashes["wide_intrinsics"], eligible_frames=len(sparse),
                dense_pose_supported_frames=len(dense))


def inventory(reg):
    prior = earlier.prior
    splits, assets, scans, missing, metadata = prior.discover()
    policy = read(prior.HYPER_POLICY)
    with patch.multiple(earlier, STUDY=STUDY, ANCHOR=reg["baseline_commit"], PLAN=PLAN):
        groups, audit, hashes = earlier.collect_exposure(policy, splits, assets, scans)
    old_audit = read(earlier.AUDIT)
    old_lock = read(earlier.LOCK)
    old_rows = old_lock["arkitscenes"]["windows"]
    excluded_visits = set(audit["prior_visits"]) | set(old_audit["prior_visits"]) | {r["visit"] for r in old_rows}
    excluded_groups = {groups.get(visit, visit) for visit in excluded_visits}
    hashes.update(h for row in old_rows for h in row["rgb_sha256"])
    audit.update(prior_visits=sorted(excluded_visits), denied_arkit_groups=sorted(excluded_groups),
                 historical_sha256_count=len(hashes), prior_precision_exposure_sha256=sha(earlier.AUDIT),
                 prior_precision_sites_sha256=sha(earlier.LOCK), publisher_metadata=metadata)
    split = prior.split_index(splits)
    mapped = {prior.number(row["visit_id"]) for row in scans}
    candidates = defaultdict(set)
    for row in assets:
        video, visit = prior.number(row["video_id"]), prior.number(row["visit_id"])
        if (video is not None and visit is not None and split.get(video) == (visit, SPLIT)
                and row["fold"] == SPLIT and video not in missing and visit in mapped
                and row["is_in_upsampling"] == "True" and row["has_laser_scanner_point_clouds"] == "True"):
            candidates[groups.get(visit, visit)].add((video, visit))
    linkage = defaultdict(lambda: {"visits": set(), "laser_scan_ids": set()})
    for row in scans:
        visit = prior.number(row["visit_id"])
        scan_id = prior.number(row["laser_scanner_point_clouds_id"])
        if visit is not None and scan_id is not None:
            linked = linkage[groups.get(visit, visit)]
            linked["visits"].add(visit)
            linked["laser_scan_ids"].add(scan_id)
    return audit, hashes, {g: sorted(pairs) for g, pairs in candidates.items()}, linkage


def lock(reg):
    if LOCK.exists():
        raise ValueError("Source lock already exists")
    audit, hashes, candidates, linkage = inventory(reg)
    seal(AUDIT, audit)
    denied = set(audit["denied_arkit_groups"])
    print(f"Exposure audit sealed. {len(candidates.keys() - denied)} potential groups.", flush=True)
    with patch.multiple(earlier, STUDY=STUDY, COUNT=reg["sites_per_domain"],
                        NOT_AVAILABLE=earlier.NOT_AVAILABLE | {"Unsupported publisher calibration"}):
        domain = earlier.lock_domain("arkitscenes", candidates, denied, hashes, lock_window)
    for row in domain["windows"]:
        row["physical_group_linkage"] = {key: sorted(values)
                                         for key, values in linkage[row["site_group"]].items()}
    if {row["site_group"] for row in domain["windows"]} & denied:
        raise ValueError("Selected site group intersects audited prior exposure")
    domain.update(split=SPLIT, revision=arkit.REVISION, metadata=audit["publisher_metadata"],
                  reference_source=reg["reference_source"])
    if len(domain["windows"]) != reg["sites_per_domain"]:
        seal(PUB / "insufficient_source_inventory.json", dict(arkitscenes=domain, exposure_sha256=sha(AUDIT)))
        raise ValueError("Verified source pool did not contain 12 fresh groups")
    seal(LOCK, dict(study=STUDY, plan_sha256=sha(PLAN), registration_sha256=sha(REGISTRATION),
                    exposure_sha256=sha(AUDIT), scores_opened=False, reference_payloads_opened=False,
                    arkitscenes=domain))


def private_source(row, slug, prep):
    trajectory, source = get_trajectory(row["video"])
    if source != row["trajectory_source"] or digest(trajectory) != row["trajectory_sha256"]:
        raise ValueError("Publisher trajectory changed after lock")
    folder = prep / "native" / slug
    folder.mkdir(parents=True, exist_ok=True)
    (folder / TRAJECTORY).write_bytes(trajectory)
    hashes, payloads = {}, {}
    for asset in ASSETS:
        names = row["members"][asset]
        with archive(row["video"], asset, row["archive_sources"][asset]) as (data, _):
            payloads[asset] = [data.read(name) for name in names]
        hashes[asset] = {name: digest(raw) for name, raw in zip(names, payloads[asset])}
        expected = {"lowres_wide": "rgb_sha256", "lowres_wide_intrinsics": "calibration_sha256",
                    "wide_intrinsics": "wide_calibration_sha256"}.get(asset)
        if expected and list(hashes[asset].values()) != row[expected]:
            raise ValueError("Publisher RGB or calibration changed after lock")
        if asset != "lowres_wide":
            (folder / asset).mkdir(exist_ok=True)
            for name, raw in zip(names, payloads[asset]):
                (folder / asset / Path(name).name).write_bytes(raw)
    return payloads, hashes, trajectory


def native_reference(depth, high_k, model_k, c2w, raster):
    width, height = raster
    y, x = np.indices((height, width))
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    rays = (pixels @ np.linalg.inv(model_k).T) @ high_k.T
    native_xy = np.floor(rays[..., :2] + .5).astype(np.int64)
    u, v = np.moveaxis(native_xy, -1, 0)
    inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    observed = np.zeros_like(x)
    observed[inside] = depth[v[inside], u[inside]]
    valid = inside & (observed >= 200) & (observed <= 10000)
    uv1 = np.column_stack((u[valid], v[valid], np.ones(np.count_nonzero(valid))))
    xyz_camera = (uv1 @ np.linalg.inv(high_k).T) * (observed[valid, None] / 1000)
    xyz = np.zeros((height, width, 3), dtype=np.float32)
    xyz[valid] = apply_pose(xyz_camera, c2w).astype(np.float32)
    check = None
    if valid.any():
        back = apply_pose(xyz[valid].astype(np.float64), np.linalg.inv(c2w)) @ high_k.T
        check = float(np.max(np.abs(back[:, :2] / back[:, 2:] - uv1[:, :2])))
        if check > .005:
            raise ValueError("Faro surface inverse reprojection failed")
    return xyz, valid, check


def build_packet(row, reg, prep, lock_hash):
    room = f"arkit/{row['visit']}/{row['video']}"
    slug = room.replace("/", "__")
    payloads, source_hashes, trajectory = private_source(row, slug, prep)
    poses, _ = arkit.parse_trajectory(trajectory.decode("ascii"))
    height, width = reg["raster_hw"]
    raster = width, height
    rgb_size = 256, 192
    depth_size = 1920, 1440
    scale_x, scale_y = np.divide(raster, rgb_size)
    resize = np.array([[scale_x, 0, (scale_x - 1) / 2], [0, scale_y, (scale_y - 1) / 2], [0, 0, 1]])
    inputs, views, intrinsics, surfaces, masks, checks = [], [], [], [], [], []
    for i, t in enumerate(row["frames"]):
        bracket = row["pose_brackets_ms"][i]
        model_k = resize @ calibration(payloads["lowres_wide_intrinsics"][i], rgb_size)
        high_k = calibration(payloads["wide_intrinsics"][i], depth_size)
        with Image.open(io.BytesIO(payloads["lowres_wide"][i])) as image:
            if image.size != rgb_size or image.mode != "RGB":
                raise ValueError("Unsupported native model image")
            inputs.append(np.asarray(image.resize(raster, Image.Resampling.BICUBIC), dtype=np.float32).transpose(2, 0, 1) / 255)
        with Image.open(io.BytesIO(payloads["highres_depth"][i])) as image:
            if image.size != depth_size or image.mode not in ("I;16", "I", "I;16B", "I;16L"):
                raise ValueError("Unsupported native Faro depth image")
            depth = np.asarray(image)
        if depth.min() < 0 or depth.max() > 65535:
            raise ValueError("Invalid native Faro depth encoding")
        # Use the exact rounded intrinsics and poses consumed by the model and CPU scorer.
        w2c = (poses[t] if bracket[0] == bracket[1] else np.linalg.inv(camera(poses, t, bracket))).astype(np.float32)
        effective_c2w = np.linalg.inv(w2c.astype(np.float64))
        model_k = model_k.astype(np.float32)
        surface, valid, check = native_reference(depth, high_k, model_k.astype(np.float64), effective_c2w, raster)
        surfaces.append(surface)
        masks.append(valid)
        views.append(w2c[:3])
        intrinsics.append(model_k)
        checks.append(dict(frame=t, valid_pixels=int(valid.sum()), support_fraction=float(valid.mean()),
                           native_inverse_projection_max_px=check))
    model = dict(images=np.stack(inputs), extrs=np.stack(views), intrs=np.stack(intrinsics))
    reference = dict(pointclouds=np.stack(surfaces), valid_mask=np.stack(masks))
    model_file, ref_file = f"model/{slug}.npz", f"reference/{slug}.npz"
    record = dict(scene=room, room=room, slug=slug, dataset="arkitscenes", split=SPLIT,
                  reference_source=reg["reference_source"], raster=[height, width],
                  input_sha256=array_signature(dict(rgb=model["images"], poses=model["extrs"], intrinsics=model["intrs"])),
                  reference_sha256=array_signature(dict(mask=reference["valid_mask"], surface=reference["pointclouds"])),
                  input_file_sha256=save_npz(prep / model_file, model),
                  reference_file_sha256=save_npz(prep / ref_file, reference),
                  reference_pixels_per_frame=[c["valid_pixels"] for c in checks])
    fields = ("frames", "site_group", "visit", "video", "site_rank", "site_rank_sha256")
    record.update({field: row[field] for field in fields})
    verify_fixture_and_packet(prep, dict(record, raster=list(raster), model_file=model_file,
                                         reference_file=ref_file, model_npz_sha256=record["input_file_sha256"],
                                         reference_npz_sha256=record["reference_file_sha256"],
                                         reference_pixel_checks=checks))
    return dict(room=record, source_members_sha256=source_hashes, trajectory_sha256=row["trajectory_sha256"],
                reference_pixel_checks=checks, source_lock_sha256=lock_hash)


def private_files(row, receipt):
    room = receipt["room"]
    slug = f"arkit__{row['visit']}__{row['video']}"
    if room["slug"] != slug or receipt["trajectory_sha256"] != row["trajectory_sha256"]:
        raise ValueError("Packet receipt does not identify the locked source")
    native = Path("native") / slug
    expected = {Path("model") / (slug + ".npz"): room["input_file_sha256"],
                Path("reference") / (slug + ".npz"): room["reference_file_sha256"],
                native / TRAJECTORY: row["trajectory_sha256"]}
    for asset in ASSETS:
        if asset != "lowres_wide":
            for name in row["members"][asset]:
                expected[native / asset / Path(name).name] = receipt["source_members_sha256"][asset][name]
    return expected


def missing_private_files(prep, expected):
    missing = []
    for relative, checksum in expected.items():
        path = prep / relative
        if not path.exists():
            missing.append(relative)
        elif not path.is_file() or sha(path) != checksum:
            raise ValueError(f"Existing private file differs from its receipt: {relative}")
    return missing


def staged_room(row, reg, prep, lock_hash):
    receipt_path = PUB / "packet_receipts" / f"arkitscenes_{row['visit']}.json"
    sealed = read(receipt_path) if receipt_path.is_file() else None
    if sealed is not None:
        if sealed["source_lock_sha256"] != lock_hash:
            raise ValueError("Existing packet receipt predates the current lock")
        if not missing_private_files(prep, private_files(row, sealed)):
            return sealed["room"]

    prep.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="faro-rebuild-", dir=prep) as directory:
        stage = Path(directory)
        rebuilt = build_packet(row, reg, stage, lock_hash)
        if sealed is not None and rebuilt != sealed:
            raise ValueError("Rebuilt packet differs from its sealed public receipt")
        expected = private_files(row, rebuilt)
        if missing_private_files(stage, expected):
            raise ValueError("Rebuild omitted a required private file")
        for relative in missing_private_files(prep, expected):
            path = prep / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(stage / relative, path)
            except FileExistsError:
                if not path.is_file() or sha(path) != expected[relative]:
                    raise ValueError(f"Concurrent private file differs from its receipt: {relative}")

    if sealed is None:
        seal(receipt_path, rebuilt)
    room = rebuilt["room"]
    print("Verified", room["room"], room["reference_pixels_per_frame"], flush=True)
    return room


def prepare(reg, prep):
    earlier.prior.require_pushed(LOCK)
    locked = read(LOCK)
    lock_hash = sha(LOCK)
    if (locked["plan_sha256"] != sha(PLAN) or locked["registration_sha256"] != sha(REGISTRATION)
            or locked["exposure_sha256"] != sha(AUDIT)):
        raise ValueError("Source lock dependencies changed")
    windows = locked["arkitscenes"]["windows"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rooms = list(pool.map(lambda row: staged_room(row, reg, prep, lock_hash), windows))
    if len(rooms) != reg["sites_per_domain"] or len({r["input_sha256"] for r in rooms}) != len(rooms):
        raise ValueError("Incomplete or duplicate references in prepared roster")
    seal(PACKETS, dict(study=STUDY, rooms=rooms, plan_sha256=sha(PLAN), source_lock_sha256=lock_hash,
                       site_lock_sha256=lock_hash, scores_opened=False, rental_compute_usd=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lock", "prepare"))
    parser.add_argument("--prep", type=Path, default=PREP, help="private packet and native source destination")
    args = parser.parse_args()
    for gate in (PLAN, REGISTRATION):
        earlier.prior.require_pushed(gate)
    reg = read(REGISTRATION)
    if reg["source_revision"] != arkit.REVISION:
        raise ValueError("Source revision does not match the registration")
    if args.phase == "lock":
        lock(reg)
    else:
        prepare(reg, args.prep)


if __name__ == "__main__":
    main()
