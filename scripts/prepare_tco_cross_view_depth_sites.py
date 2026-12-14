"""Register and prepare source-disjoint five-view packets for the depth policy study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import re
import subprocess
from urllib.error import HTTPError
from unittest.mock import patch

import numpy as np
from PIL import Image

import prepare_tco_frontier_fresh as mobile
from lock_tco_final_ln_replication import discover, number, ranked_visits, site_groups
from lock_tco_two_track_arkit import compact, overlap_diagnostic, split_index
from prepare_tco_final_ln_data import ARCHIVE, EXPOSURE_SUFFIXES, array_signature, verify_fixture_and_packet
from prepare_tco_frontier_hypersim import check_packet, scene_group
from prepare_tco_hypersim_replication import camera_track, hdf, member_names, metadata, packet, window
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_hypersim_geometry import camera_from_metadata, convert_frame
from tco_hypersim_range import SceneArchive


STUDY = "tco_cross_view_depth_policy_v1"
PLAN = ROOT / "docs/TCO_CROSS_VIEW_DEPTH_POLICY.md"
LOCK = ROOT / "manifests" / (STUDY + "_sites.json")
PUB = ROOT / "results" / STUDY
PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
HYPER_POLICY = ROOT / "manifests/tco_frontier_v1_fresh_hypersim.json"
HYPER_CACHE = PREP.parent / "tco_frontier_v1/hypersim_publisher/metadata"
HYPER_MEMBERS = PREP / "hypersim_publisher/members"
SCENE = r"ai_[0-9]{3}_[0-9]{3}"
HEX = r"\b[a-f0-9]{64}\b"
ANCHOR = "257b20b0445c8d3391f9d21bed8004647329c199"
CATALOGUE_RECEIPT = "e10dc9b124823af16e8cdcaedca32ce44c352c922b72b21252dc1f747073ff3a"
ARKIT_PROBE = r"(?i:arkit|(?:video|visit)[_ -]?id)"
ARKIT_ID = r"(?i)(?:arkit(?:scenes)?[/_: .-]+(?:visits?[/_: .-]+)?|visit(?:[_ -]?id)?[\s\"'=:\[\]]+|video(?:[_ -]?id)?[\s\"'=:\[\]]+)(\d{5,9})(?:[/_: .-]+(\d{8}))?"


def require_pushed(path):
    relative = path.relative_to(ROOT).as_posix()
    reference = subprocess.check_output(["git", "show", "origin/main:" + relative], cwd=ROOT)
    if reference.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("Push the current registered file before proceeding: " + relative)


def search(base, pattern=None):
    excludes = ["-g", "!**/" + STUDY + "/**", "-g", "!" + STUDY + "*"]
    common = ["--no-ignore", "-0", *excludes]
    if pattern is None:
        cmd = ["rg", "--files", *common, str(base)]
    else:
        extensions = [value for suffix in EXPOSURE_SUFFIXES for value in ("-g", "*." + suffix)]
        cmd = ["rg", "-il", *common, *extensions, "--", pattern, str(base)]
    found = subprocess.run(cmd, capture_output=True)
    if found.returncode not in (0, 1):
        raise RuntimeError("Incomplete exposure audit: " + found.stderr.decode(errors="replace"))
    return {Path(item.decode("utf-8")) for item in found.stdout.split(b"\0") if item}


def exposure(hyper_policy, splits, assets, groups):
    publisher_files = {key.replace("/", "__"): value for key, value in hyper_policy["metadata"].items()}
    publisher_files["fresh_hypersim_exposure.json"] = CATALOGUE_RECEIPT
    video_to_visit = {
        number(row["video_id"]): number(row["visit_id"]) for row in [*splits, *assets]
    }
    known_visits = set(video_to_visit.values()) - {None}
    prior_scenes, prior_visits, prior_hashes = set(), set(), set()
    records, catalogues, historical_receipts = {}, {}, {}
    scopes = {tag: ROOT / tag for tag in ("docs", "manifests", "results", "reports", "runs")}
    scopes["archive"] = ARCHIVE
    scopes["local_preparation"] = PREP.parent
    scopes["local_runs"] = PREP.parent.parent / "runs"
    for tag, base in scopes.items():
        all_names = search(base)
        paths = {path for path in all_names if re.search(SCENE + "|" + ARKIT_ID.removeprefix("(?i)"), path.relative_to(base).as_posix(), re.I)}
        content = search(base, SCENE + "|" + ARKIT_PROBE)
        paths.update(path for path in all_names if "exposure" in path.stem and path.suffix == ".json")
        for path in sorted(paths | content):
            relative = path.relative_to(base).as_posix()
            key = tag + "/" + relative
            if path == PLAN:
                continue
            if path.name in publisher_files and sha(path) == publisher_files[path.name]:
                catalogues[key] = publisher_files[path.name]
                continue
            data = relative
            if path in content:
                data += "\n" + path.read_text(encoding="utf-8-sig", errors="replace")
            # Raw asset caches carry ARKit video directories with no visit prefix.
            match = re.search(r"(?i)(?:arkit[^/]*/|Validation/)(\d{8})(?:/|$)", relative)
            found_visits = {video_to_visit.get(int(match[1]))} if match else set()
            for hit in re.finditer(ARKIT_ID, data):
                for value in (hit[1], hit[2]):
                    if value:
                        n = int(value)
                        if n in known_visits:
                            found_visits.add(n)
                        if n in video_to_visit:
                            found_visits.add(video_to_visit[n])
            found_visits.discard(None)
            found_scenes = set(re.findall(SCENE, data))
            if "exposure" in path.stem and path.suffix == ".json":
                historical = read(path)
                scene_ids = set()
                visit_ids = set()
                for field in ("hypersim_scenes", "prior_scene_ids", "excluded_hypersim_scenes"):
                    scene_ids.update(item for item in historical.get(field, []) if isinstance(item, str) and re.fullmatch(SCENE, item))
                for field in ("arkit_visits", "prior_visits", "excluded_visits", "prior_arkit_visits", "prior_arkit_visit_ids"):
                    visit_ids.update(int(item) for item in historical.get(field, []) if str(item).isdigit() and int(item) in known_visits)
                if scene_ids or visit_ids:
                    historical_receipts[key] = dict(sha256=sha(path), scenes=sorted(scene_ids), visits=sorted(visit_ids))
                    found_scenes.update(scene_ids)
                    found_visits.update(visit_ids)
            if found_scenes or found_visits:
                records[key] = dict(scenes=sorted(found_scenes), visits=sorted(found_visits))
                prior_scenes.update(found_scenes)
                prior_visits.update(found_visits)
                prior_hashes.update(re.findall(HEX, data))
    must_exclude_scenes = {"ai_021_001", "ai_022_001", "ai_023_005"}
    must_exclude_visits = {426147, 426152, 426161}
    if not (must_exclude_scenes <= prior_scenes and must_exclude_visits <= prior_visits):
        raise ValueError("Audit did not recover all six previously evaluated camera sites")
    audit = dict(anchor=ANCHOR, study=STUDY, scientific_sources=records, verified_catalogues=catalogues, historical_exposure_receipts=historical_receipts,
                 prior_hypersim_scenes=sorted(prior_scenes), prior_visits=sorted(prior_visits),
                 denied_hypersim_groups=sorted({scene_group(scene) for scene in prior_scenes}),
                 denied_arkit_groups=sorted({groups.get(visit, visit) for visit in prior_visits}),
                 historical_sha256_count=len(prior_hashes))
    return audit, prior_hashes


def hypersim_candidate(scene, cams, available, urls):
    camera = camera_from_metadata(cams[scene])
    with SceneArchive(urls[scene], HYPER_MEMBERS) as archive:
        for track, frame_ids in sorted(available[scene].items()):
            candidates = {i: member_names(scene, track, i, False) for i in frame_ids}
            eligible = [i for i, members in candidates.items() if set(members.values()) <= archive.names]
            if len(eligible) < 5:
                continue
            try:
                poses, hashes, unit = camera_track(archive, scene, track)
            except KeyError:
                continue
            if not np.isclose(float(cams[scene]["settings_units_info_meters_scale"]), unit, rtol=1e-5, atol=1e-10):
                raise ValueError("Publisher units disagree")
            frames, baseline = window(eligible, poses)
            if frames is None:
                continue
            rgb = [archive.member(candidates[i]["rgb"])[1] for i in frames]
            return dict(scene=scene, group=scene_group(scene), trajectory=track, frames=frames,
                        endpoint_baseline_m=baseline, asset_to_m=unit, poses={str(i): poses[i].tolist() for i in frames},
                        members={str(i): candidates[i] for i in frames}, camera_track_sha256=hashes,
                        rgb_sha256=rgb, etag=archive.remote.etag, archive_length=archive.remote.length,
                        source=urls[scene], camera_projective_max_px=camera["projection_check_max_px"])
    raise ValueError("No eligible pose and member window")


def lock_hypersim(catalogue, denied, hashes):
    cams, splits, available, urls = catalogue
    priorities = sorted(scene for scene in available if splits[scene] == "test")
    chosen, excluded = [], []
    for scene in priorities:
        group = scene_group(scene)
        if group in denied or scene not in cams or scene not in urls:
            excluded.append(dict(scene=scene, reason="historical or selected prefix, missing public calibration or archive"))
            continue
        try:
            row = hypersim_candidate(scene, cams, available, urls)
        except HTTPError as exc:
            if exc.code not in (404, 410):
                raise
            excluded.append(dict(scene=scene, reason=f"publisher HTTP {exc.code}"))
            continue
        except ValueError as exc:
            excluded.append(dict(scene=scene, reason=str(exc)))
            continue
        rgb = set(row["rgb_sha256"])
        if len(rgb) != 5 or rgb & hashes:
            excluded.append(dict(scene=scene, reason="repeated historical or selected RGB member"))
            continue
        chosen.append(row)
        denied.add(group)
        hashes.update(rgb)
        print("Locked Hypersim", scene, row["frames"], flush=True)
        if len(chosen) == 12:
            break
    return dict(windows=chosen, exclusions=excluded, total_publisher_test_scenes=len(priorities))


def lock_arkit(splits, assets, missing, groups, denied, hashes):
    by_video = split_index(splits)
    physical = {number(row["video_id"]): number(row["visit_id"]) for row in assets}
    chosen, excluded = [], []
    for visit, videos in ranked_visits(splits):
        group = groups.get(visit, visit)
        if group in denied:
            excluded.append(dict(visit=visit, group=group, reason="historical or selected physical site group"))
            continue
        for video in videos:
            if video in missing or physical.get(video) != visit or by_video[video] != (visit, mobile.SPLIT):
                excluded.append(dict(visit=visit, video=video, reason="publisher availability or membership"))
                continue
            try:
                row = mobile.discover_window(visit, video, group)
            except HTTPError as exc:
                if exc.code not in (404, 410):
                    raise
                excluded.append(dict(visit=visit, video=video, reason=f"publisher HTTP {exc.code}"))
                continue
            except ValueError as exc:
                if str(exc) not in {"No five-view window from the registered time/pose rules", "Missing registered public asset"}:
                    raise
                excluded.append(dict(visit=visit, video=video, reason=str(exc)))
                continue
            rgb = set(row["rgb_sha256"])
            if len(rgb) != 5 or rgb & hashes:
                excluded.append(dict(visit=visit, video=video, reason="repeated historical or selected RGB member"))
                continue
            chosen.append(row)
            denied.add(group)
            hashes.update(rgb)
            print("Locked ARKitScenes", visit, video, row["frames"], flush=True)
            break
        if len(chosen) == 4:
            break
    return dict(windows=chosen, exclusions=excluded)


def inventory():
    hyper_policy = read(HYPER_POLICY)
    catalogue = metadata(hyper_policy, HYPER_CACHE)
    splits, assets, laser, missing, arkit_hashes = discover()
    groups = site_groups(assets, laser)
    audit, historical_hashes = exposure(hyper_policy, splits, assets, groups)
    return hyper_policy, catalogue, splits, assets, missing, arkit_hashes, groups, audit, historical_hashes


def lock():
    require_pushed(PLAN)
    if LOCK.exists():
        raise ValueError("Exact source roster already sealed")
    policy, catalogue, splits, assets, missing, arkit_hashes, groups, audit, hashes = inventory()
    audit_path = PUB / "source_exposure.json"
    seal(audit_path, audit)
    with (patch.object(mobile, "SOURCE", PREP / "arkit_publisher"), ThreadPoolExecutor(max_workers=2) as pool):
        synthetic = pool.submit(lock_hypersim, catalogue, set(audit["denied_hypersim_groups"]), set(hashes))
        real = pool.submit(lock_arkit, splits, assets, missing, groups, set(audit["denied_arkit_groups"]), set(hashes))
        synthetic, real = synthetic.result(), real.result()
    if len(synthetic["windows"]) != 12 or len(real["windows"]) != 4:
        seal(PUB / "insufficient_source_inventory.json", dict(hypersim=synthetic, arkitscenes=real))
        raise ValueError("Publisher roster exhausted before 12 synthetic and four real sites")
    chosen_hashes = [digest for row in synthetic["windows"] + real["windows"] for digest in row["rgb_sha256"]]
    if len(set(chosen_hashes)) != 80:
        raise ValueError("Locked cohorts contain a duplicate RGB asset")
    seal(LOCK, dict(study=STUDY, plan_sha256=sha(PLAN), exposure_sha256=sha(audit_path),
                    ordering="Hypersim ascending publisher scene ID, ARKitScenes ascending physical visit ID",
                    hypersim=dict(**synthetic, revision=policy["revision"], metadata=policy["metadata"]),
                    arkitscenes=dict(**real, revision=mobile.arkit.REVISION, metadata=arkit_hashes)))


def synthetic_packet(row, cameras):
    scene, track = row["scene"], row["trajectory"]
    camera = camera_from_metadata(cameras[scene])
    images, points, masks, poses, sources = [], [], [], [], []
    with SceneArchive(row["source"], HYPER_MEMBERS) as archive:
        if (archive.remote.etag, archive.remote.length) != (row["etag"], row["archive_length"]):
            raise ValueError("Publisher archive changed after lock")
        for uid, rgb_hash in zip(row["frames"], row["rgb_sha256"], strict=True):
            members = {role: archive.member(path) for role, path in row["members"][str(uid)].items()}
            if members["rgb"][1] != rgb_hash:
                raise ValueError("RGB changed after source lock")
            with Image.open(io.BytesIO(members["rgb"][0])) as picture:
                if picture.mode != "RGB" or picture.size != camera["size"]:
                    raise ValueError("Unexpected publisher RGB raster")
                rgb = np.array(picture)
            pose = np.array(row["poses"][str(uid)])
            image, pc, mask, _ = convert_frame(
                rgb, hdf(members["range"][0]), camera, pose, None, row["asset_to_m"], allow_empty=True)
            images.append(image)
            points.append(pc)
            masks.append(mask)
            poses.append(pose)
            sources.append({role: member[1] for role, member in members.items()})
    room = f"hypersim/{scene}/{track}"
    slug = room.replace("/", "__")
    model = dict(images=np.stack(images), extrs=np.stack(poses).astype(np.float32),
                 intrs=np.repeat(camera["K"][None], 5, axis=0).astype(np.float32))
    truth = dict(pointclouds=np.stack(points), valid_mask=np.stack(masks))
    record = dict(scene=room, room=room, slug=slug, dataset="hypersim", split="test", site_group=row["group"],
                  publisher_scene=scene, frames=row["frames"], raster=list(model["images"].shape[-2:]),
                  input_sha256=array_signature(dict(rgb=model["images"], poses=model["extrs"], intrinsics=model["intrs"])),
                  reference_sha256=array_signature(dict(surface=truth["pointclouds"], mask=truth["valid_mask"])),
                  input_file_sha256=packet(PREP / "model" / (slug + ".npz"), model),
                  reference_file_sha256=packet(PREP / "reference" / (slug + ".npz"), truth))
    with patch("prepare_tco_frontier_hypersim.PREP", PREP):
        check_packet(record)
    return record, dict(members=sources, reference_pixels_per_frame=[int(mask.sum()) for mask in masks])


def real_packet(row):
    visit, video = row["visit"], row["video"]
    with patch.object(mobile, "SOURCE", PREP / "arkit_publisher"):
        subset = mobile.selected_archives(row)

    def membership(split, candidate_visit, candidate_video):
        if (split, candidate_visit, candidate_video) != (mobile.SPLIT, visit, video):
            raise ValueError("Attempted to decode outside the source lock")

    def window_from_lock(times, poses):
        if sorted(times) != row["frames"] or not all(times[t][1] in poses for t in times):
            raise ValueError("Selected timestamps did not survive selective acquisition")
        return row["frames"], row["stride"], row["baseline_m"]

    arkit = mobile.arkit
    with (patch.object(arkit, "fetch_membership", membership), patch.object(arkit, "acquire", return_value=subset),
          patch.object(arkit, "select_window", window_from_lock), patch.object(arkit, "adjacency", overlap_diagnostic(arkit.adjacency))):
        raw = arkit.build(arkit.DATA_ROOT, mobile.SPLIT, visit, video, PREP)
    if mobile.frame_hashes(raw) != set(row["rgb_sha256"]):
        raise ValueError("Decoded RGB differs from locked members")
    verify_fixture_and_packet(PREP, raw)
    return compact(raw, row["site_group"]), raw["source_sha256"]


def prepare():
    require_pushed(PLAN)
    require_pushed(LOCK)
    locked = read(LOCK)
    if locked["plan_sha256"] != sha(PLAN) or locked["exposure_sha256"] != sha(PUB / "source_exposure.json"):
        raise ValueError("Plan or exposure record changed after lock")
    cameras = metadata(read(HYPER_POLICY), HYPER_CACHE)[0]

    def prepare_domain(dataset, build):
        output = []
        for row in locked[dataset]["windows"]:
            source_id = row["scene"] if dataset == "hypersim" else str(row["visit"])
            path = PUB / "packet_receipts" / f"{dataset}_{source_id}.json"
            if path.is_file():
                receipt = read(path)
                if receipt["source_lock_sha256"] != sha(LOCK):
                    raise ValueError("Packet receipt bound to a different source lock")
                record = receipt["room"]
                for folder, field in (("model", "input_file_sha256"), ("reference", "reference_file_sha256")):
                    if sha(PREP / folder / (record["slug"] + ".npz")) != record[field]:
                        raise ValueError("Packet changed after preparation")
            else:
                record, sources = build(row)
                seal(path, dict(room=record, source_members_sha256=sources, source_lock_sha256=sha(LOCK)))
            output.append(record)
            print("Verified", record["room"], flush=True)
        return output

    with ThreadPoolExecutor(max_workers=2) as pool:
        synthetic = pool.submit(prepare_domain, "hypersim", lambda row: synthetic_packet(row, cameras))
        real = pool.submit(prepare_domain, "arkitscenes", real_packet)
        rooms = synthetic.result() + real.result()
    if len(rooms) != 16 or any(row["raster"] != [392, 518] for row in rooms):
        raise ValueError("Incomplete registry or incorrect registered raster")
    if any(len({r[key] for r in rooms}) != len(rooms) for key in ("site_group", "input_sha256", "reference_sha256")):
        raise ValueError("Duplicate site, model packet or reference packet")
    reference_counts = {}
    for row in rooms:
        with np.load(PREP / "reference" / (row["slug"] + ".npz"), allow_pickle=False) as reference:
            mask = reference["valid_mask"]
            if mask.shape != (5, 392, 518) or mask.dtype != np.bool_:
                raise ValueError("Invalid binary reference mask for " + row["room"])
            reference_counts[row["slug"]] = mask.sum(axis=(1, 2)).tolist()
    seal(PUB / "fixed_reference_support.json",
         dict(source_lock_sha256=sha(LOCK), valid_pixels_per_frame=reference_counts,
              geometry_interval_m=[0.2, 10.0], empty_frames_retained=True))
    seal(PUB / "fresh_packets.json", dict(study=STUDY, rooms=rooms, source_lock_sha256=sha(LOCK),
                                          scores_opened=False, rental_compute_usd=0))


def audit_only():
    *_, audit, _hashes = inventory()
    print("Denied Hypersim prefixes:", ", ".join(audit["denied_hypersim_groups"]), flush=True)
    print("Denied ARKitScenes groups:", audit["denied_arkit_groups"], flush=True)
    print("Historical record counts:", len(audit["scientific_sources"]), audit["historical_sha256_count"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "lock", "prepare"))
    action = parser.parse_args().action
    {"audit": audit_only, "lock": lock, "prepare": prepare}[action]()
