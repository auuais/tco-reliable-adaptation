"""Select previously unused publisher sites and stage isolated five-view packets."""
import argparse
import io
import re
import subprocess
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np
from PIL import Image

import prepare_tco_frontier_fresh as ar
import prepare_tco_frontier_hypersim as hs
from lock_tco_final_ln_replication import discover, number, ranked_visits, site_groups
from lock_tco_fixed_camera_fresh import delivered, frame_hashes
from lock_tco_two_track_arkit import compact, overlap_diagnostic, split_index
from prepare_tco_final_ln_data import ARCHIVE, EXPOSURE_SUFFIXES, verify_fixture_and_packet
from tco_final_ln_protocol import ROOT, read, seal, sha

STUDY = "tco_five_view_avg_lora_v1"
PUB = ROOT / "results" / STUDY
PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
ROSTER = PUB / "fresh_packets.json"
HYPER_POLICY = ROOT / "manifests/tco_frontier_v1_fresh_hypersim.json"


def exposure(splits, metadata_hashes):
    receipt = PUB / "fresh_exposure.json"
    if receipt.exists():
        return read(receipt)
    ids = {number(r["visit_id"]): number(r["visit_id"]) for r in splits}
    ids.update({number(r["video_id"]): number(r["visit_id"]) for r in splits})
    ids.pop(None, None)
    patterns = PREP / "publisher_numeric_ids.txt"
    patterns.parent.mkdir(parents=True, exist_ok=True)
    patterns.write_text("\n".join(map(str, sorted(ids))) + "\n", encoding="ascii")
    ar_ids, hs_ids, records, catalogues = set(), set(), {}, {}
    roots = {n: ROOT / n for n in ("manifests", "results", "reports", "docs", "runs")}
    roots["archive"] = ARCHIVE
    roots["project_notes"] = ROOT.parent
    for scope, base in roots.items():
        files = ["-g", f"!**/{STUDY}/**", "-g", "!**/.git/**"]
        if scope == "project_notes":
            names = [p for p in base.iterdir() if p.is_file() and p.suffix == ".md"]
            docs = names
        else:
            args = ["rg", "--no-ignore", "--null", *files]
            docs_args = [*args, "-l"]
            for suffix in EXPOSURE_SUFFIXES:
                docs_args.extend(["-g", "*." + suffix])
            docs = list_rg([*docs_args, r"ai_\d{3}_\d{3}", str(base)])
            docs.update(list_rg([*docs_args, "-F", "-f", str(patterns), str(base)]))
            names = list_rg([*args, "--files", str(base)])
        for p in sorted(set(docs) | {p for p in names if re.search(r"ai_\d{3}_\d{3}|(?i:arkit)", p.name)}):
            key = scope + "/" + p.relative_to(base).as_posix()
            # Exclude complete publisher catalogues only when their bytes match the pinned origin.
            if p in docs and p.name in metadata_hashes and sha(p) == metadata_hashes[p.name]:
                catalogues[key] = metadata_hashes[p.name]
                continue
            if p.name == "fresh_hypersim_exposure.json":
                prior = read(p)
                sources = prior.get("prior_raw_records", {})
                if sources and all((ROOT / name).is_file() and sha(ROOT / name) == metadata_hashes.get(Path(name).name)
                                   for name in sources) and set(prior["prior_scene_ids"]) == set().union(*map(set,sources.values())):
                    catalogues[key] = sha(p)
                    continue
            contents = key + ("\n" + p.read_text(encoding="utf-8-sig", errors="replace") if p in docs else "")
            ar_found = {ids[int(n)] for n in re.findall(r"(?<!\d)\d{5,9}(?!\d)", contents) if int(n) in ids}
            hs_found = set(re.findall(r"ai_\d{3}_\d{3}", contents))
            if ar_found or hs_found:
                ar_ids.update(ar_found)
                hs_ids.update(hs_found)
                records[key] = dict(arkit=sorted(ar_found), hypersim=sorted(hs_found))
    value = dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                 roots={k:str(v) for k,v in roots.items()}, searched_suffixes=EXPOSURE_SUFFIXES,
                 arkit_visits=sorted(ar_ids), hypersim_scenes=sorted(hs_ids),
                 publisher_catalogues=catalogues, prior_records=records)
    seal(receipt, value)
    return value


def list_rg(args):
    result = subprocess.run(args, capture_output=True)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return {Path(name.decode("utf-8")) for name in result.stdout.split(b"\0") if name}


def selection(dataset):
    splits, assets, laser, missing, metadata_hashes = discover()
    hp = read(HYPER_POLICY)
    name_hashes = {key.replace("/", "__"): value for key, value in hp["metadata"].items()}
    name_hashes.update(dict(zip(("raw_train_val_splits.csv", "metadata.csv", "laser_scanner_point_clouds_mapping.csv",
                                "download_data.py"), (metadata_hashes[key] for key in ("splits", "assets", "laser", "publisher_downloader")))))
    old = exposure(splits, name_hashes)
    if dataset == "arkit":
        groups = site_groups(assets, laser)
        denied = {groups.get(v, v) for v in old["arkit_visits"]}
        physical = {number(r["video_id"]): number(r["visit_id"]) for r in assets}
        memberships = split_index(splits)
        candidates = ((visit, video, groups.get(visit, visit)) for visit,videos in ranked_visits(splits)
                      for video in videos if video not in missing and physical.get(video) == visit
                      and memberships[video] == (visit, ar.SPLIT) and groups.get(visit, visit) not in denied)
        return candidates, metadata_hashes, ar.arkit.REVISION
    cameras, partitions, available, urls = hs.metadata(hp, hs.CACHE / "metadata")
    denied = {hs.scene_group(s) for s in old["hypersim_scenes"]}
    candidates = ((s, hs.scene_group(s), cameras[s], available[s], urls[s]) for s in sorted(available)
                  if partitions[s] == "test" and hs.scene_group(s) not in denied and s in cameras and s in urls)
    return candidates, hp["metadata"], hp["revision"]


def lock_arkit(candidates, excluded):
    groups = set()
    prior = delivered()
    images = set().union(*(frame_hashes(row) for row in prior))
    for visit, video, group in candidates:
        if group in groups:
            continue
        print("Checking ARKit", visit, video, flush=True)
        try:
            row = ar.discover_window(visit, video, group)
        except HTTPError as exc:
            if exc.code not in (404, 410):
                raise
            excluded.append(dict(visit=visit, video=video, reason=f"HTTP {exc.code}"))
            continue
        except ValueError as exc:
            if str(exc) != "No five-view window from the registered time/pose rules":
                raise
            excluded.append(dict(visit=visit, video=video, reason=str(exc)))
            continue
        hashes = set(row["rgb_sha256"])
        if len(hashes) != 5 or hashes & images:
            excluded.append(dict(visit=visit, video=video, reason="Repeated RGB contents"))
            continue
        groups.add(group)
        images.update(hashes)
        yield row


def lock_hypersim(candidates, excluded):
    groups, images = set(), set()
    for scene, group, camera, tracks, url in candidates:
        if group in groups:
            continue
        print("Checking Hypersim", scene, flush=True)
        try:
            cm = hs.camera_from_metadata(camera)
        except ValueError as exc:
            excluded.append(dict(scene=scene, reason=str(exc)))
            continue
        with hs.SceneArchive(url, hs.CACHE / "members") as archive:
            for track, ids in sorted(tracks.items()):
                members = {i:hs.member_names(scene, track, i, False) for i in ids}
                complete = [i for i in ids if set(members[i].values()) <= archive.names]
                if len(complete) < 5:
                    continue
                try:
                    poses, track_hashes, unit = hs.camera_track(archive, scene, track)
                except (KeyError, ValueError) as exc:
                    if isinstance(exc, ValueError) and str(exc) not in (
                        "Nonrigid or unscaled source camera", "Publisher pose arrays disagree",
                    ):
                        raise
                    excluded.append(dict(scene=scene, trajectory=track, reason=str(exc)))
                    continue
                if not np.isclose(float(camera["settings_units_info_meters_scale"]), unit, rtol=1e-5, atol=1e-10):
                    raise ValueError("Publisher units disagree")
                frames, baseline = hs.window(complete, poses)
                if frames is None:
                    continue
                hashes = [archive.member(members[i]["rgb"])[1] for i in frames]
                if len(set(hashes)) != 5 or set(hashes) & images:
                    continue
                row = dict(scene=scene, group=group, trajectory=track, frames=frames, endpoint_baseline_m=baseline,
                           asset_to_m=unit, poses={str(i):poses[i].tolist() for i in frames},
                           members={str(i):members[i] for i in frames}, camera_track_sha256=track_hashes, rgb_sha256=hashes,
                           etag=archive.remote.etag, archive_length=archive.remote.length, source=url)
                break
            else:
                excluded.append(dict(scene=scene, reason="No complete pose-eligible window with distinct RGB"))
                continue
        groups.add(group)
        images.update(hashes)
        yield row


def prepare_arkit(row):
    visit, video = row["visit"], row["video"]
    subset = ar.selected_archives(row)

    def membership(split, v, vid):
        if (split, v, vid) != (ar.SPLIT, visit, video):
            raise ValueError("Attempt to decode outside locked source")

    def chosen(times, poses):
        if sorted(times) != row["frames"] or not all(times[t][1] in poses for t in times):
            raise ValueError("Locked ARKit timestamps missing")
        return row["frames"], row["stride"], row["baseline_m"]

    with (patch.object(ar.arkit, "fetch_membership", membership),
          patch.object(ar.arkit, "acquire", return_value=subset),
          patch.object(ar.arkit, "select_window", chosen),
          patch.object(ar.arkit, "adjacency", overlap_diagnostic(ar.arkit.adjacency))):
        raw = ar.arkit.build(ar.arkit.DATA_ROOT, ar.SPLIT, visit, video, PREP)
    if frame_hashes(raw) != set(row["rgb_sha256"]):
        raise ValueError("Decoded RGB differs from the window lock")
    verify_fixture_and_packet(PREP, raw)
    return compact(raw, row["site_group"]), raw


def prepare_hypersim(row):
    scene, track = row["scene"], row["trajectory"]
    camera = hs.metadata(read(HYPER_POLICY), hs.CACHE / "metadata")[0][scene]
    cm = hs.camera_from_metadata(camera)
    images, points, masks, extrs, geometry, source = [], [], [], [], [], []
    with hs.SceneArchive(row["source"], hs.CACHE / "members") as archive:
        if (archive.remote.etag, archive.remote.length) != (row["etag"], row["archive_length"]):
            raise ValueError("Publisher ZIP changed")
        for index, expected in zip(row["frames"], row["rgb_sha256"]):
            members = {k:archive.member(name) for k,name in row["members"][str(index)].items()}
            if members["rgb"][1] != expected:
                raise ValueError("RGB changed since roster freeze")
            with Image.open(io.BytesIO(members["rgb"][0])) as image:
                if image.mode != "RGB" or image.size != cm["size"]:
                    raise ValueError("Unexpected image grid")
                rgb = np.array(image)
            pose = np.array(row["poses"][str(index)])
            image, cloud, mask, check = hs.convert_frame(rgb, hs.hdf(members["range"][0]), cm, pose, None, row["asset_to_m"])
            images.append(image)
            points.append(cloud)
            masks.append(mask)
            extrs.append(pose.astype(np.float32))
            geometry.append(check)
            source.append({k:member[1] for k,member in members.items()})
    room = f"hypersim/{scene}/{track}"
    slug = room.replace("/", "__")
    inputs = dict(images=np.stack(images), extrs=np.stack(extrs),
                  intrs=np.repeat(cm["K"][None], 5, axis=0).astype(np.float32))
    truth = dict(pointclouds=np.stack(points), valid_mask=np.stack(masks))
    result = dict(scene=room, room=room, slug=slug, dataset="hypersim", split="test", publisher_scene=scene,
                  site_group=row["group"], frames=row["frames"], raster=list(inputs["images"].shape[-2:]),
                  input_sha256=hs.array_signature(dict(rgb=inputs["images"], poses=inputs["extrs"], intrinsics=inputs["intrs"])),
                  reference_sha256=hs.array_signature(dict(surface=truth["pointclouds"], mask=truth["valid_mask"])),
                  input_file_sha256=hs.packet(PREP/"model"/(slug+".npz"), inputs),
                  reference_file_sha256=hs.packet(PREP/"reference"/(slug+".npz"), truth))
    with patch.object(hs, "PREP", PREP):
        hs.check_packet(result)
    return result, dict(geometry_checks=geometry, source_sha256=source)


def main(dataset):
    PUB.mkdir(parents=True, exist_ok=True)
    lock = PUB / f"fresh_{dataset}_windows.json"
    if not lock.exists():
        candidates, metadata_hashes, revision = selection(dataset)
        excluded, windows = [], []
        choose = lock_arkit if dataset == "arkit" else lock_hypersim
        for window in choose(candidates, excluded):
            windows.append(window)
            print("Selected", window.get("visit", window.get("scene")), window["frames"], flush=True)
            if len(windows) == 2:
                break
        if len(windows) != 2:
            raise ValueError(f"Insufficient fresh {dataset} sites")
        seal(lock, dict(study=STUDY, dataset=dataset, windows=windows, exclusions=excluded,
                        rule="Ascending publisher site and video/trajectory identifiers, omit any prior site or scene group, "
                             "first existing pose-eligible window with distinct RGB, freeze before decoding reference",
                        exposure_sha256=sha(PUB/"fresh_exposure.json"),
                        publisher_metadata_sha256=metadata_hashes, publisher_revision=revision))
    prepare = prepare_arkit if dataset == "arkit" else prepare_hypersim
    rooms = []
    for window in read(lock)["windows"]:
        ident = window["visit"] if dataset == "arkit" else window["scene"]
        receipt = PUB / f"fresh_{dataset}_{ident}.json"
        if receipt.exists():
            saved = read(receipt)
            if saved["window_lock_sha256"] != sha(lock):
                raise ValueError("Packet receipt lock differs")
            row = saved["room"]
            with patch.object(hs, "PREP", PREP):
                hs.check_packet(row)
        else:
            row, detail = prepare(window)
            seal(receipt, dict(room=row, detail=detail, window_lock_sha256=sha(lock)))
        rooms.append(row)
        print("Verified", row["room"], flush=True)
    seal(PUB / f"fresh_{dataset}_packets.json", dict(study=STUDY, rooms=rooms, window_lock_sha256=sha(lock)))
    packets = [PUB / f"fresh_{d}_packets.json" for d in ("arkit", "hypersim")]
    if all(p.exists() for p in packets):
        all_rooms = [room for p in packets for room in read(p)["rooms"]]
        if any(len({r[k] for r in all_rooms}) != 4 for k in ("room", "site_group", "input_sha256", "reference_sha256")):
            raise ValueError("Repeated room, site or packet")
        seal(ROSTER, dict(study=STUDY, rooms=all_rooms, receipts={p.name:sha(p) for p in packets}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("arkit", "hypersim"))
    args = parser.parse_args()
    ar.SOURCE = PREP / "arkit_publisher"
    hs.CACHE = PREP / "hypersim_publisher"
    main(args.dataset)
