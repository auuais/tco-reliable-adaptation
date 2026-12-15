"""Audit project exposure, lock central five-view windows, and build isolated packets."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import re
import subprocess
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np
from PIL import Image

import prepare_tco_cross_view_depth_sites as prior
from prepare_tco_frontier_fresh import ARCHIVES
from prepare_tco_final_ln_data import verify_fixture_and_packet


STUDY = "tco_precision_fresh_sites_v1"
ANCHOR = "3355b54"
ROOT = prior.ROOT
PLAN = ROOT / "docs/TCO_PRECISION_FRESH_SITES.md"
LOCK = ROOT / "manifests" / (STUDY + "_sites.json")
PUB = ROOT / "results" / STUDY
AUDIT = PUB / "source_exposure.json"
PACKETS = PUB / "fresh_packets.json"
PREP = prior.PREP.parent / STUDY
MEMBERS = PREP / "hypersim_publisher/members"
READ = prior.read
SHA = prior.sha
SEAL = prior.seal
MOBILE = prior.mobile
AR_SPLIT = "Validation"
HS_SPLIT = "val"
COUNT = 6
STRIDES = (1, 2, 4, 8)
HS_SOURCE = "publisher_rendered_metric_ray_distance"
AR_SOURCE = "publisher_device_lidar_axial_depth"
NOT_AVAILABLE = {"No five-view window from the registered time/pose rules", "Missing registered public asset"}


def rank_key(dataset, group):
    return hashlib.sha256(f"{STUDY}|{dataset}|{group}".encode("utf8")).hexdigest()


def ordered_groups(dataset, groups):
    return sorted(groups, key=lambda group: (rank_key(dataset, group), group))


def collect_exposure(policy, splits, assets, laser):
    groups = prior.site_groups(assets, laser)
    with patch.multiple(prior, STUDY=STUDY, ANCHOR=ANCHOR, PLAN=PLAN):
        audit, hashes = prior.exposure(policy, splits, assets, groups)
    excluded_scenes = set(audit["prior_hypersim_scenes"])
    excluded_visits = set(audit["prior_visits"])
    previous_lock = READ(prior.LOCK)
    previous_audit_path = prior.PUB / "source_exposure.json"
    previous_audit = READ(previous_audit_path)
    excluded_scenes.update(previous_audit["prior_hypersim_scenes"])
    excluded_visits.update(previous_audit["prior_visits"])
    for row in previous_lock["hypersim"]["windows"]:
        excluded_scenes.add(row["scene"])
        hashes.update(row["rgb_sha256"])
    for row in previous_lock["arkitscenes"]["windows"]:
        excluded_visits.add(row["visit"])
        hashes.update(row["rgb_sha256"])

    videos = {prior.number(row["video_id"]): prior.number(row["visit_id"]) for row in assets}
    raw_root = MOBILE.arkit.DATA_ROOT
    raw_visits = {}
    for fold in ("Training", "Validation"):
        for folder in sorted((raw_root / fold).iterdir()):
            video = prior.number(folder.name)
            if folder.is_dir() and videos.get(video) is not None:
                raw_visits[f"{fold}/{video}"] = videos[video]
    excluded_visits.update(raw_visits.values())

    extra = {}
    catalogues = {key.replace("/", "__"): value for key, value in policy["metadata"].items()}
    catalogues["fresh_hypersim_exposure.json"] = prior.CATALOGUE_RECEIPT
    # Results and run roots above cover derived records. Search other project directories and
    # the immutable tracked ancestry as well, including files deleted after scientific use.
    scopes = {"output": ROOT / "output", "scripts": ROOT / "scripts", "data": ROOT / "data",
              "configs": ROOT / "configs", "research_notes": ROOT.parent / "audit_scripts",
              "parent_output": ROOT.parent / "output"}
    for sibling in ("tco-review-prior-substitution", "tco-visual-support-v8"):
        for name in ("docs", "manifests", "reports", "results", "runs", "scripts", "configs"):
            scopes[f"sibling/{sibling}/{name}"] = ROOT.parent / sibling / name
    pattern = re.compile(prior.SCENE + "|" + prior.ARKIT_ID.removeprefix("(?i)"), re.I)
    known_visits = set(videos.values()) - {None}

    def note(key, content):
        scenes, visits = set(), set()
        for hit in pattern.finditer(content):
            if not any(hit.groups()):
                scenes.add(hit[0].lower())
                continue
            for value in map(int, filter(None, hit.groups())):
                if value in known_visits:
                    visits.add(value)
                if videos.get(value) is not None:
                    visits.add(videos[value])
        if scenes or visits:
            excluded_scenes.update(scenes)
            excluded_visits.update(visits)
            extra[key] = dict(scenes=sorted(scenes), visits=sorted(visits))

    with patch.object(prior, "STUDY", STUDY):
        for scope, base in scopes.items():
            if not base.is_dir():
                continue
            for path in sorted(prior.search(base)):
                note(scope + "/" + path.relative_to(base).as_posix(), path.relative_to(base).as_posix())
            matched = prior.search(base, prior.SCENE + "|" + prior.ARKIT_PROBE)
            scripts = set(base.glob("*.py")) if scope in {"scripts", "research_notes"} else set()
            for path in sorted(matched | scripts):
                if path.name.startswith("test_") or path.resolve() == Path(__file__).resolve():
                    continue
                relative = path.relative_to(base).as_posix()
                if path.name in catalogues and SHA(path) == catalogues[path.name]:
                    audit["verified_catalogues"][scope + "/" + relative] = catalogues[path.name]
                    continue
                content = relative + "\n" + path.read_text(encoding="utf-8-sig", errors="replace")
                note(scope + "/" + relative, content)
                if scope != "scripts":
                    hashes.update(re.findall(prior.HEX, content))

    removed = subprocess.check_output(
        ["git", "log", ANCHOR, "--format=", "--name-only", "--diff-filter=D", "--",
         "docs", "manifests", "results", "reports", "runs", "output"], cwd=ROOT, text=True,
    )
    for path in sorted(set(removed.splitlines()) - {""}):
        note("history/deleted/" + path, path)
    audit.update(previous_depth_audit_sha256=SHA(previous_audit_path), previous_depth_lock_sha256=SHA(prior.LOCK),
                 additional_sources=extra, local_arkitscenes_raw_visits=raw_visits,
                 prior_hypersim_scenes=sorted(excluded_scenes), prior_visits=sorted(excluded_visits),
                 denied_hypersim_groups=sorted({prior.scene_group(s) for s in excluded_scenes}),
                 denied_arkit_groups=sorted({groups.get(v, v) for v in excluded_visits}),
                 historical_sha256_count=len(hashes))
    return groups, audit, hashes


def inventory():
    policy = READ(prior.HYPER_POLICY)
    catalogue = prior.metadata(policy, prior.HYPER_CACHE)
    splits, assets, laser, missing, arkit_hashes = prior.discover()
    groups, audit, hashes = collect_exposure(policy, splits, assets, laser)
    cameras, partitions, available, urls = catalogue
    synthetic = defaultdict(list)
    for scene in sorted(available):
        group = prior.scene_group(scene)
        if partitions[scene] == HS_SPLIT and scene in urls and scene in cameras:
            synthetic[group].append(scene)
    by_video = prior.split_index(splits)
    physical = {prior.number(row["video_id"]): prior.number(row["visit_id"]) for row in assets}
    real = defaultdict(list)
    for visit, videos in prior.ranked_visits(splits):
        group = groups.get(visit, visit)
        real[group].extend((video, visit) for video in videos if video not in missing
                           and physical.get(video) == visit and by_video[video] == (visit, AR_SPLIT))
    real = {group: sorted(pairs) for group, pairs in real.items() if pairs}
    return policy, catalogue, arkit_hashes, audit, hashes, synthetic, real


def central_windows(items, exact_frame_stride):
    """Yield windows in midpoint distance, stride and start-index order."""
    rank = {frame: ix for ix, frame in enumerate(items)}
    possible = []
    for start, first in enumerate(items):
        for stride in STRIDES:
            if exact_frame_stride:
                frames = [first + i * stride for i in range(5)]
                if not all(frame in rank for frame in frames):
                    continue
                end = rank[frames[-1]]
            else:
                end = start + 4 * stride
                if end >= len(items):
                    continue
                frames = items[start:end + 1:stride]
            possible.append((abs(start + end - (len(items) - 1)), stride, start, end, frames))
    return sorted(possible)


def synthetic_window(scene, group, catalogue):
    cams, _, available, urls = catalogue
    cam = prior.camera_from_metadata(cams[scene])
    with prior.SceneArchive(urls[scene], MEMBERS) as archive:
        for track, frame_ids in sorted(available[scene].items()):
            candidates = {i: prior.member_names(scene, track, i, False) for i in frame_ids}
            eligible = [i for i, members in candidates.items() if set(members.values()) <= archive.names]
            if len(eligible) < 5:
                continue
            try:
                poses, hashes, unit = prior.camera_track(archive, scene, track)
            except KeyError:
                continue
            if not np.isclose(float(cams[scene]["settings_units_info_meters_scale"]), unit, rtol=1e-5, atol=1e-10):
                raise ValueError("Publisher units disagree")
            times = sorted(set(eligible) & set(poses))
            centres = {t: -poses[t][:, :3].T @ poses[t][:, 3] for t in times}
            for distance2, stride, start, end, frames in central_windows(times, True):
                chosen = np.stack([centres[t] for t in frames])
                baseline = float(np.linalg.norm(chosen[-1] - chosen[0]))
                if not .05 <= baseline <= .75 or np.any(np.linalg.norm(np.diff(chosen, axis=0), axis=1) <= 1e-6):
                    continue
                rgb = [archive.member(candidates[i]["rgb"])[1] for i in frames]
                return dict(scene=scene, group=group, trajectory=track, frames=frames, eligible_frames=len(times),
                            start_index=start, end_index=end, central_distance_twice=distance2, stride=stride,
                            endpoint_baseline_m=baseline, asset_to_m=unit, poses={str(i): poses[i].tolist() for i in frames},
                            members={str(i): candidates[i] for i in frames}, camera_track_sha256=hashes,
                            rgb_sha256=rgb, etag=archive.remote.etag, archive_length=archive.remote.length,
                            source=urls[scene], camera_projective_max_px=cam["projection_check_max_px"])
    raise ValueError("No five-view window from the registered time/pose rules")


def arkit_window(pair, group):
    video, visit = pair
    path = MOBILE.trajectory(video)
    poses, _ = MOBILE.arkit.parse_trajectory(path.read_text())
    members, sources = {}, {}
    for asset in ARCHIVES:
        with MOBILE.archive(video, asset) as (archive, descriptor):
            suffix = "pincam" if "intrinsics" in asset else "png"
            members[asset] = MOBILE.arkit.frame_members(archive, video, suffix)
            sources[asset] = descriptor
    rgb, cal, depth = [members[asset] for asset in ARCHIVES]
    valid = MOBILE.arkit.associations(rgb, depth, cal, poses)
    times = sorted(valid)
    centres = {t: np.linalg.inv(poses[p])[:3, 3] for t, (_, p) in valid.items()}
    for distance2, stride, start, end, frames in central_windows(times, False):
        if max(np.diff(times[start:end + 1])) > 350 or len({valid[t][1] for t in frames}) != 5:
            continue
        baseline = float(np.linalg.norm(centres[frames[-1]] - centres[frames[0]]))
        if .05 <= baseline <= .75:
            break
    else:
        raise ValueError("No five-view window from the registered time/pose rules")
    selected = {ARCHIVES[0]: [rgb[t] for t in frames], ARCHIVES[1]: [cal[valid[t][0]] for t in frames],
                ARCHIVES[2]: [depth[t] for t in frames]}
    rgb_hashes, sizes = [], []
    with MOBILE.archive(video, ARCHIVES[0], sources[ARCHIVES[0]]) as (images, _):
        for name in selected[ARCHIVES[0]]:
            data = images.read(name)
            rgb_hashes.append(hashlib.sha256(data).hexdigest())
            with Image.open(io.BytesIO(data)) as image:
                sizes.append(image.size)
                if image.mode != "RGB":
                    raise ValueError("Unsupported RGB orientation or image grid")
    calibration_sha256 = []
    with MOBILE.archive(video, ARCHIVES[1], sources[ARCHIVES[1]]) as (calibration, _):
        for native, name in zip(sizes, selected[ARCHIVES[1]]):
            data = calibration.read(name)
            calibration_sha256.append(hashlib.sha256(data).hexdigest())
            values = np.fromstring(data.decode(), sep=" ")
            if (values.shape != (6,) or not np.isfinite(values).all() or tuple(values[:2]) != native
                    or min(values[2:4]) <= 0 or native[0] * 3 != native[1] * 4):
                raise ValueError("Unsupported RGB orientation or image grid")
    return dict(visit=visit, video=video, site_group=group, split=AR_SPLIT, frames=frames, stride=stride,
                start_index=start, end_index=end, central_distance_twice=distance2, baseline_m=baseline,
                rgb_sha256=rgb_hashes, calibration_sha256=calibration_sha256, trajectory_sha256=SHA(path),
                archive_sources=sources, members=selected,
                raw_input_frames=len(rgb), exact_rgb_depth_pairs=len(rgb.keys() & depth.keys()),
                pose_and_intrinsics_matched_frames=len(valid))


def lock_domain(dataset, inventory, denied, hashes, select):
    chosen, excluded = [], []
    ordered = ordered_groups(dataset, inventory)
    for rank, group in enumerate(ordered, start=1):
        if group in denied:
            excluded.append(dict(group=group, publisher_rank=rank, reason="Previously exposed site group"))
            continue
        for candidate in inventory[group]:
            try:
                row = select(candidate, group)
            except HTTPError as exc:
                if exc.code not in (404, 410):
                    raise
                excluded.append(dict(group=group, candidate=candidate, publisher_rank=rank, reason=f"HTTP {exc.code}"))
                continue
            except ValueError as exc:
                if str(exc) not in NOT_AVAILABLE | {"Unsupported RGB orientation or image grid"}:
                    raise
                excluded.append(dict(group=group, candidate=candidate, publisher_rank=rank, reason=str(exc)))
                continue
            rgb = set(row["rgb_sha256"])
            if len(rgb) != 5 or rgb & hashes:
                excluded.append(dict(group=group, candidate=candidate, publisher_rank=rank, reason="Repeated RGB member"))
                continue
            hashes.update(rgb)
            row.update(site_rank=len(chosen) + 1, publisher_rank=rank, site_rank_sha256=rank_key(dataset, group))
            chosen.append(row)
            print("Locked", dataset, candidate, row["frames"], flush=True)
            break
        if len(chosen) == COUNT:
            break
    return dict(windows=chosen, exclusions=excluded, publisher_groups=len(inventory), ordered_publisher_groups=ordered)


def lock():
    prior.require_pushed(PLAN)
    if LOCK.exists():
        raise ValueError("The source roster is already locked")
    policy, catalogue, arkit_hashes, audit, hashes, synthetic, real = inventory()
    SEAL(AUDIT, audit)
    with patch.object(MOBILE, "SOURCE", PREP / "arkit_publisher"), ThreadPoolExecutor(max_workers=2) as pool:
        hs = pool.submit(lock_domain, "hypersim", synthetic, set(audit["denied_hypersim_groups"]), set(hashes),
                         lambda scene, group: synthetic_window(scene, group, catalogue))
        ar = pool.submit(lock_domain, "arkitscenes", real, set(audit["denied_arkit_groups"]), set(hashes), arkit_window)
        hs, ar = hs.result(), ar.result()
    windows = hs["windows"] + ar["windows"]
    if len(windows) != 2 * COUNT:
        SEAL(PUB / "insufficient_source_inventory.json", dict(hypersim=hs, arkitscenes=ar))
        raise ValueError("Fewer than six eligible groups in one or both domains")
    if len({h for row in windows for h in row["rgb_sha256"]}) != len(windows) * 5:
        raise ValueError("Duplicate RGB member across domains")
    SEAL(LOCK, dict(study=STUDY, plan_sha256=SHA(PLAN), exposure_sha256=SHA(AUDIT), scores_opened=False,
                    reference_payloads_opened=False,
                    hypersim=dict(**hs, split=HS_SPLIT, revision=policy["revision"], metadata=policy["metadata"],
                                  reference_source=HS_SOURCE),
                    arkitscenes=dict(**ar, split=AR_SPLIT, revision=MOBILE.arkit.REVISION, metadata=arkit_hashes,
                                     reference_source=AR_SOURCE)))


def synthetic_packet(row, cameras):
    with patch.multiple(prior, PREP=PREP, HYPER_MEMBERS=MEMBERS):
        record, sources = prior.synthetic_packet(row, cameras)
    record.update(split=HS_SPLIT, reference_source=HS_SOURCE)
    return record, sources


def arkit_packet(row):
    with patch.object(MOBILE, "SOURCE", PREP / "arkit_publisher"):
        subset = MOBILE.selected_archives(row)
    arkit = MOBILE.arkit

    def membership(split, visit, video):
        if (split, visit, video) != (AR_SPLIT, row["visit"], row["video"]):
            raise ValueError("Packet is outside the locked source roster")

    def window_from_lock(valid, poses):
        if sorted(valid) != row["frames"] or not all(valid[t][1] in poses for t in valid):
            raise ValueError("Locked timestamps did not survive selective acquisition")
        return row["frames"], row["stride"], row["baseline_m"]

    def optional_overlap(surfaces, masks, poses, intrinsics):
        if any(not mask.any() for mask in masks):
            return None
        return prior.overlap_diagnostic(original_overlap)(surfaces, masks, poses, intrinsics)

    original_overlap = arkit.adjacency
    with patch.multiple(arkit, fetch_membership=membership, acquire=lambda *a: subset, select_window=window_from_lock,
                        adjacency=optional_overlap):
        raw = arkit.build(arkit.DATA_ROOT, AR_SPLIT, row["visit"], row["video"], PREP, allow_sparse_reference=True)
    if MOBILE.frame_hashes(raw) != set(row["rgb_sha256"]):
        raise ValueError("Decoded RGB differs from locked members")
    if [raw["source_sha256"][name] for name in row["members"][ARCHIVES[1]]] != row["calibration_sha256"]:
        raise ValueError("Camera calibration differs from locked members")
    verify_fixture_and_packet(PREP, raw)
    record = prior.compact(raw, row["site_group"])
    record.update(reference_source=AR_SOURCE)
    return record, dict(members=raw["source_sha256"], archive_files=raw["archive_files"],
                        reference_pixels_per_frame=[frame["valid_pixels"] for frame in raw["reference_pixel_checks"]])


def prepare():
    prior.require_pushed(PLAN)
    prior.require_pushed(LOCK)
    locked = READ(LOCK)
    lock_hash = SHA(LOCK)
    if locked["plan_sha256"] != SHA(PLAN) or locked["exposure_sha256"] != SHA(AUDIT):
        raise ValueError("Changed selection plan or exposure audit")
    cameras = prior.metadata(READ(prior.HYPER_POLICY), prior.HYPER_CACHE)[0]

    def prepare_domain(dataset, build):
        output = []
        for row in locked[dataset]["windows"]:
            source_id = row.get("scene", row.get("visit"))
            path = PUB / "packet_receipts" / f"{dataset}_{source_id}.json"
            if path.is_file():
                receipt = READ(path)
                if receipt["source_lock_sha256"] != lock_hash:
                    raise ValueError("Existing receipt bound to a different source lock")
                record = receipt["room"]
            else:
                record, sources = build(row)
                record.update(site_rank=row["site_rank"], site_rank_sha256=row["site_rank_sha256"],
                              reference_pixels_per_frame=sources["reference_pixels_per_frame"])
                SEAL(path, dict(room=record, source_members_sha256=sources, source_lock_sha256=lock_hash))
            for folder, field in (("model", "input_file_sha256"), ("reference", "reference_file_sha256")):
                if SHA(PREP / folder / (record["slug"] + ".npz")) != record[field]:
                    raise ValueError("Packet changed after preparation")
            output.append(record)
            print("Verified", record["room"], flush=True)
        return output

    # The synthetic adapter uses the imported preparation module's verified packet writer.
    with ThreadPoolExecutor(max_workers=2) as pool:
        hs = pool.submit(prepare_domain, "hypersim", lambda row: synthetic_packet(row, cameras))
        ar = pool.submit(prepare_domain, "arkitscenes", arkit_packet)
        rooms = hs.result() + ar.result()
    if len(rooms) != 2 * COUNT or any(row["raster"] != [392, 518] for row in rooms):
        raise ValueError("Incomplete registry or incorrect model raster")
    if any(len({row[key] for row in rooms}) != len(rooms) for key in ("site_group", "input_sha256")):
        raise ValueError("Repeated site or model packet")
    SEAL(PACKETS, dict(study=STUDY, rooms=rooms, source_lock_sha256=lock_hash, site_lock_sha256=lock_hash,
                       scores_opened=False, rental_compute_usd=0))


def audit_only():
    _, _, _, audit, _, synthetic, real = inventory()
    print("Historical Hypersim groups:", audit["denied_hypersim_groups"], flush=True)
    print("Historical ARKitScenes groups:", len(audit["denied_arkit_groups"]), flush=True)
    print("Additional scientific/source records:", len(audit["additional_sources"]), flush=True)
    print("Publisher Hypersim validation families available after exposure audit:",
          len(set(synthetic) - set(audit["denied_hypersim_groups"])), flush=True)
    print("Publisher ARKitScenes validation site groups available after exposure audit:",
          len(set(real) - set(audit["denied_arkit_groups"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "lock", "prepare"))
    {"audit": audit_only, "lock": lock, "prepare": prepare}[parser.parse_args().action]()
