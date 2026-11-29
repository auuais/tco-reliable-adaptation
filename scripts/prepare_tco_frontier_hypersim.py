"""Stage a source-disjoint synthetic confirmation alongside the real-room cohort."""
import argparse
import io
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image

from prepare_tco_frontier_fresh import PREP, PUB, STUDY, require_committed
from prepare_tco_hypersim_replication import camera_track, hdf, member_names, metadata, packet, window
from prepare_tco_final_ln_data import ARCHIVE, EXPOSURE_SUFFIXES, array_signature
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_hypersim_geometry import BridgeSupportError, camera_from_metadata, convert_frame
from tco_hypersim_range import SceneArchive


POLICY = ROOT / "manifests" / (STUDY + "_fresh_hypersim.json")
BRIDGE = PUB / "fresh_hypersim_bridge.json"
EXPOSURE = PUB / "fresh_hypersim_scientific_exposure.json"
CACHE = PREP / "hypersim_publisher"
PATTERN = "ai_[0-9]{3}_[0-9]{3}"


def roster(split):
    return POLICY.with_name(STUDY + "_fresh_hypersim_" + split + "_windows.json")


def prior(policy):
    if EXPOSURE.exists():
        log = read(EXPOSURE)
        if log["policy_sha256"] != sha(POLICY):
            raise ValueError("Exposure audit belongs to another policy")
        return set(log["prior_scene_ids"])
    files = ["manifests", "results", "docs"]
    tracked = subprocess.run(["git","grep","-I","-h","-o","-E",PATTERN,policy["exposure_anchor"],"--",*files],
                             cwd=ROOT, capture_output=True, text=True)
    if tracked.returncode not in (0,1):
        raise ValueError("Unable to audit committed scientific exposure")
    ids = set(tracked.stdout.split())
    historic_files = {}
    verified_catalogues = {}
    publisher_files = {name.replace("/","__"): digest for name,digest in policy["metadata"].items()}
    for label, base in (("reports",ROOT/"reports"),("runs",ROOT/"runs"),("archive",ARCHIVE)):
        filters = ["-g","!**/"+STUDY+"/**"]
        for suffix in EXPOSURE_SUFFIXES:
            filters.extend(["-g","*."+suffix])
        result = subprocess.run(["rg","-l","--no-ignore","-0",*filters,PATTERN,str(base)],capture_output=True)
        names = subprocess.run(["rg","--files","--no-ignore","-0","-g","!**/"+STUDY+"/**",str(base)],capture_output=True)
        if result.returncode not in (0,1) or names.returncode not in (0,1):
            raise ValueError("Unable to audit local scientific exposure")
        ids.update(re.findall(PATTERN, names.stdout.decode("utf-8")))
        for value in filter(None,result.stdout.split(b"\0")):
            p = Path(value.decode("utf-8"))
            if STUDY in p.parts:
                continue
            path_key = label+"/"+p.relative_to(base).as_posix()
            # The prior private backup includes the publisher's complete camera
            # and split tables. Every candidate appears there by construction.
            expected = publisher_files.get(p.name)
            if expected and sha(p) == expected:
                verified_catalogues[path_key] = expected
                continue
            found = sorted(set(re.findall(PATTERN,p.read_text(encoding="utf-8-sig",errors="replace"))))
            historic_files[path_key] = found
            ids.update(found)
    seal(EXPOSURE, dict(anchor=policy["exposure_anchor"],policy_sha256=sha(POLICY),
                        prior_scene_ids=sorted(ids), prior_raw_records=historic_files,
                        identical_publisher_catalogues=verified_catalogues))
    return ids


def scene_group(name):
    if not re.fullmatch(PATTERN, name):
        raise ValueError("Unrecognized publisher scene identifier")
    return name.rsplit("_",1)[0]


def lock(split):
    require_committed(POLICY)
    target = roster(split)
    if target.exists():
        if read(target)["policy_sha256"] != sha(POLICY):
            raise ValueError("Existing window registration disagrees")
        return
    policy = read(POLICY)
    cameras, partitions, available, urls = metadata(policy, CACHE/"metadata")
    denied = prior(policy)
    taken = set()
    if split == "test":
        require_committed(BRIDGE)
        bridge = read(BRIDGE)
        if not bridge["passed"] or bridge["window_lock_sha256"] != sha(roster("train")):
            raise ValueError("Independent training geometry bridge has not passed")
        taken.add(scene_group(bridge["scene"]))
    skipped, chosen = [], []
    seen_rgb = set()
    for scene in sorted(s for s in available if partitions[s] == split):
        group = scene_group(scene)
        if scene in denied or group in taken or scene not in cameras or scene not in urls:
            skipped.append(dict(scene=scene, reason="prior scene, shared prefix or missing calibration/URL"))
            continue
        try:
            camera = camera_from_metadata(cameras[scene])
        except ValueError as exc:
            skipped.append(dict(scene=scene,reason=str(exc)))
            continue
        with SceneArchive(urls[scene],CACHE/"members") as archive:
            for track, frame_ids in sorted(available[scene].items()):
                files = {i:member_names(scene,track,i,split=="train") for i in frame_ids}
                eligible = [i for i, named in files.items() if set(named.values()) <= archive.names]
                if len(eligible)<5:
                    skipped.append(dict(scene=scene,track=track,reason="fewer than five complete member sets"))
                    continue
                try:
                    poses, hashes, unit = camera_track(archive,scene,track)
                except KeyError:
                    skipped.append(dict(scene=scene,track=track,reason="missing camera trajectory"))
                    continue
                if not np.isclose(float(cameras[scene]["settings_units_info_meters_scale"]),unit,rtol=1e-5,atol=1e-10):
                    raise ValueError("Publisher units disagree")
                frames, baseline = window(eligible,poses)
                if frames is None:
                    skipped.append(dict(scene=scene,track=track,reason="no pose-eligible window"))
                    continue
                rgb = [archive.member(files[i]["rgb"])[1] for i in frames]
                if len(set(rgb)) != 5 or set(rgb) & seen_rgb:
                    skipped.append(dict(scene=scene,track=track,reason="repeated RGB inputs"))
                    continue
                chosen.append(dict(scene=scene,group=group,trajectory=track,frames=frames,endpoint_baseline_m=baseline,
                                   asset_to_m=unit,poses={str(i):poses[i].tolist() for i in frames},
                                   members={str(i):files[i] for i in frames},camera_track_sha256=hashes,rgb_sha256=rgb,
                                   etag=archive.remote.etag,archive_length=archive.remote.length,source=urls[scene],
                                   camera_projective_max_px=camera["projection_check_max_px"],zoom=camera["zoom"]))
                seen_rgb.update(rgb)
                taken.add(group)
                print("Locked",split,scene,track,frames,flush=True)
                break
        if len(chosen) == (1 if split=="train" else 6):
            break
    if len(chosen) != (1 if split=="train" else 6):
        raise ValueError("Insufficient disjoint eligible scenes on the fixed split")
    seal(target,dict(study=STUDY,split=split,scenes=chosen,eligibility_exclusions=skipped,
                     policy_sha256=sha(POLICY),exposure_sha256=sha(EXPOSURE),
                     bridge_sha256=sha(BRIDGE) if split=="test" else None,publisher_revision=policy["revision"]))


def check_packet(row):
    arrangements = (("model","input_file_sha256","input_sha256",{"images":"rgb","extrs":"poses","intrs":"intrinsics"}),
                    ("reference","reference_file_sha256","reference_sha256",{"pointclouds":"surface","valid_mask":"mask"}))
    for role, fkey, nkey, names in arrangements:
        path = PREP / role / (row["slug"]+".npz")
        if sha(path) != row[fkey]:
            raise ValueError("Sealed packet file changed")
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != set(names) or array_signature({b:f[a] for a,b in names.items()}) != row[nkey]:
                raise ValueError("Named-array verification failed")


def prepare(split):
    selected = roster(split)
    require_committed(selected)
    locked = read(selected)
    policy = read(POLICY)
    if locked["policy_sha256"] != sha(POLICY) or locked["exposure_sha256"] != sha(EXPOSURE):
        raise ValueError("Stale source lock")
    if split == "test" and (not read(BRIDGE)["passed"] or locked["bridge_sha256"] != sha(BRIDGE)):
        raise ValueError("Test roster is detached from the training bridge")
    cameras = metadata(policy,CACHE/"metadata")[0]
    output_rooms, receipts = [], {}
    for reg in locked["scenes"]:
        scene, track = reg["scene"], reg["trajectory"]
        detail = PUB/("fresh_hypersim_"+scene+".json")
        if split == "test" and detail.is_file():
            saved = read(detail)
            if saved["window_lock_sha256"] != sha(selected):
                raise ValueError("Packet receipt has a different selection")
            check_packet(saved["room"])
            output_rooms.append(saved["room"])
            receipts[scene] = sha(detail)
            continue
        cm = camera_from_metadata(cameras[scene])
        geometry, digests, images, points, masks, extrs = [], [], [], [], [], []
        with SceneArchive(reg["source"],CACHE/"members") as archive:
            if (reg["etag"],reg["archive_length"]) != (archive.remote.etag,archive.remote.length):
                raise ValueError("Publisher ZIP changed")
            for uid, rgb_hash in zip(reg["frames"],reg["rgb_sha256"]):
                members = {k:archive.member(name) for k,name in reg["members"][str(uid)].items()}
                if members["rgb"][1] != rgb_hash:
                    raise ValueError("Image changed after roster lock")
                with Image.open(io.BytesIO(members["rgb"][0])) as im:
                    if im.mode!="RGB" or im.size != cm["size"]:
                        raise ValueError("Unexpected RGB orientation/grid")
                    rgb = np.array(im)
                pose = np.array(reg["poses"][str(uid)])
                digests.append({k:v[1] for k,v in members.items()})
                pos = hdf(members["position"][0]) if split=="train" else None
                try:
                    image,pc,mask,check = convert_frame(rgb,hdf(members["range"][0]),cm,pose,pos,reg["asset_to_m"])
                except BridgeSupportError as exc:
                    seal(BRIDGE,dict(study=STUDY,passed=False,scene=scene,frames=reg["frames"],failed_frame=uid,
                                     reason=str(exc),checks=geometry,source_sha256=digests,window_lock_sha256=sha(selected)))
                    raise
                images.append(image)
                points.append(pc)
                masks.append(mask)
                extrs.append(pose.astype(np.float32))
                geometry.append(check)
        if split=="train":
            passed = all(c["bridge_passed"] for c in geometry)
            seal(BRIDGE,dict(study=STUDY,scene=scene,frames=reg["frames"],passed=passed,checks=geometry,
                             source_sha256=digests,window_lock_sha256=sha(selected),rental_compute_usd=0))
            if not passed:
                raise ValueError("Independent training geometry bridge failed")
            print("Training geometry and camera bridge passed",scene,flush=True)
            return
        room = "hypersim/"+scene+"/"+track
        slug = room.replace("/","__")
        model = dict(images=np.stack(images),extrs=np.stack(extrs),intrs=np.repeat(cm["K"][None],5,axis=0).astype(np.float32))
        truth = dict(pointclouds=np.stack(points),valid_mask=np.stack(masks))
        row = dict(scene=room,room=room,slug=slug,dataset="hypersim",split=split,publisher_scene=scene,
                   site_group=reg["group"],frames=reg["frames"],raster=list(model["images"].shape[-2:]),
                   input_sha256=array_signature(dict(rgb=model["images"],poses=model["extrs"],intrinsics=model["intrs"])),
                   reference_sha256=array_signature(dict(surface=truth["pointclouds"],mask=truth["valid_mask"])),
                   input_file_sha256=packet(PREP/"model"/(slug+".npz"),model),
                   reference_file_sha256=packet(PREP/"reference"/(slug+".npz"),truth))
        check_packet(row)
        seal(detail,dict(room=row,geometry_checks=geometry,source_sha256=digests,window_lock_sha256=sha(selected)))
        receipts[scene] = sha(detail)
        output_rooms.append(row)
        print("Verified separate inputs and reference",room,flush=True)
    if any(len({r[k] for r in output_rooms})!=6 for k in ("site_group","publisher_scene","input_sha256","reference_sha256")):
        raise ValueError("Incomplete or duplicated confirmation cohort")
    seal(PUB/"fresh_hypersim_packets.json",dict(study=STUDY,rooms=output_rooms,split=split,
         bridge_sha256=sha(BRIDGE),window_lock_sha256=sha(selected),record_sha256=receipts,scores_opened=False,
         publisher_revision=policy["revision"],input_keys=["images","extrs","intrs"],reference_keys=["pointclouds","valid_mask"],
         rental_compute_usd=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("lock","prepare"))
    p.add_argument("split",choices=("train","test"))
    args = p.parse_args()
    (lock if args.action=="lock" else prepare)(args.split)
