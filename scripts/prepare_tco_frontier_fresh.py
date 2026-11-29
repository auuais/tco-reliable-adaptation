"""Lock six unexposed ARKitScenes sites from poses and filenames, then prepare isolated packets."""
import argparse
from contextlib import contextmanager
import hashlib
import io
from pathlib import Path
import subprocess
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import prepare_tco_final_ln_arkit as arkit
from lock_tco_final_ln_replication import discover, number, previous_exposure, ranked_visits, site_groups
from lock_tco_fixed_camera_fresh import delivered, frame_hashes
from lock_tco_two_track_arkit import compact, overlap_diagnostic, split_index
from prepare_tco_final_ln_data import fixture, verify_fixture_and_packet
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_hypersim_range import RangeFile


STUDY = "tco_frontier_v1"
POLICY = ROOT / "manifests" / (STUDY + "_fresh_intake.json")
WINDOWS = ROOT / "manifests" / (STUDY + "_fresh_arkit_windows.json")
PUB = ROOT / "results" / STUDY
PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
SOURCE = PREP / "arkit_publisher"
EXPOSURE = PUB / "fresh_arkit_exposure.json"
READY = PUB / "fresh_arkit_packets.json"
ARCHIVES = ("lowres_wide.zip", "lowres_wide_intrinsics.zip", "lowres_depth.zip")
SPLIT = "Validation"


def require_committed(path):
    current = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD:" + path.relative_to(ROOT).as_posix()],
                             capture_output=True, text=True, check=True).stdout.strip()
    if current != subprocess.check_output(["git", "hash-object", str(path)], text=True).strip():
        raise ValueError("Commit before proceeding: " + str(path))


class PublisherZip(RangeFile):
    """Use the shared verified-range reader with the registered ARKitScenes origin."""
    def __init__(self, video, asset):
        io.RawIOBase.__init__(self)
        if asset not in ARCHIVES or type(video) is not int or video <= 0:
            raise ValueError("Unregistered publisher archive")
        self.url = f"{arkit.PUBLISHER}/{SPLIT}/{video}/{asset}"
        with urlopen(Request(self.url, method="HEAD", headers={"Accept-Encoding": "identity"}), timeout=30) as r:
            self.length = int(r.headers["Content-Length"])
            self.etag = r.headers["ETag"]
        if not self.etag or self.length <= 0:
            raise ValueError("Unidentified publisher source")
        self.pos = self.received = self.requests = 0


@contextmanager
def archive(video, asset, expected=None):
    with PublisherZip(video, asset) as stream:
        descriptor = dict(url=stream.url, bytes=stream.length, etag=stream.etag)
        if expected is not None and expected != descriptor:
            raise ValueError("Publisher source changed after locking")
        with zipfile.ZipFile(stream) as data:
            yield data, descriptor


def trajectory(video):
    path = SOURCE / str(video) / "lowres_wide.traj"
    if not path.is_file():
        url = f"{arkit.PUBLISHER}/{SPLIT}/{video}/lowres_wide.traj"
        with urlopen(url, timeout=30) as stream:
            payload = stream.read(8 * 1024**2 + 1)
        if not payload or len(payload) > 8 * 1024**2:
            raise ValueError("Unexpected trajectory payload")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        partial.write_bytes(payload)
        partial.replace(path)
    return path


def discover_window(visit, video, group):
    path = trajectory(video)
    poses, _ = arkit.parse_trajectory(path.read_text())
    members, sources = {}, {}
    for asset in ARCHIVES:
        with archive(video, asset) as (data, desc):
            suffix = "pincam" if "intrinsics" in asset else "png"
            members[asset] = arkit.frame_members(data, video, suffix)
            sources[asset] = desc
    rgb, cal, depth = [members[name] for name in ARCHIVES]
    valid = arkit.associations(rgb, depth, cal, poses)
    frames, stride, distance = arkit.select_window(valid, poses)
    selected = {ARCHIVES[0]: [rgb[t] for t in frames],
                ARCHIVES[1]: [cal[valid[t][0]] for t in frames], ARCHIVES[2]: [depth[t] for t in frames]}
    # Hash the five RGB members before accepting a window. Reference ZIP data
    # has so far only been inspected for existing filenames and timestamps.
    with archive(video, ARCHIVES[0], sources[ARCHIVES[0]]) as (images, _):
        rgb_hashes = [hashlib.sha256(images.read(name)).hexdigest() for name in selected[ARCHIVES[0]]]
    return dict(visit=visit, video=video, site_group=group, split=SPLIT, frames=frames, stride=stride,
                baseline_m=distance, rgb_sha256=rgb_hashes, trajectory_sha256=sha(path), archive_sources=sources,
                members=selected, raw_input_frames=len(rgb), exact_rgb_depth_pairs=len(rgb.keys() & depth.keys()),
                pose_and_intrinsics_matched_frames=len(valid))


def lock():
    require_committed(POLICY)
    policy = read(POLICY)
    if WINDOWS.exists():
        if read(WINDOWS)["policy_sha256"] != sha(POLICY):
            raise ValueError("Existing window lock has a different policy")
        return
    splits, assets, laser, missing, hashes = discover()
    published = read(ROOT / "results/tco_two_track_v1/arkit_teacher_intake.json")
    if (hashes != published["public_metadata_sha256"] or policy["publisher_split_sha256"] != hashes["splits"]
            or policy["publisher_revision"] != arkit.REVISION):
        raise ValueError("Publisher revision or metadata changed")
    public_members = split_index(splits)
    sites = site_groups(assets, laser)
    physical = {number(r["video_id"]): number(r["visit_id"]) for r in assets}
    prior = delivered()
    if not EXPOSURE.exists():
        _, receipts = previous_exposure(splits)
        retained = [r for r in receipts if STUDY not in r["path"]]
        exposed = {v for r in retained for v in r["visits"]} | {r["visit"] for r in prior}
        seal(EXPOSURE, dict(study=STUDY, anchor=policy["exposure_anchor"], policy_sha256=sha(POLICY),
                            excluded_visits=sorted(exposed), registered_source_receipts=retained))
    audit = read(EXPOSURE)
    if audit["policy_sha256"] != sha(POLICY):
        raise ValueError("Exposure audit changed")
    denied = {sites.get(v, v) for v in audit["excluded_visits"]}
    seen_rgb = set().union(*(frame_hashes(row) for row in prior))
    chosen, exclusions = [], []
    ranked = ranked_visits(splits)
    for visit, videos in ranked:
        group = sites.get(visit, visit)
        if group in denied:
            exclusions.append(dict(visit=visit, site_group=group, reason="prior exposure or shared site/scan"))
            continue
        for video in videos:
            if video in missing or physical.get(video) != visit or public_members[video] != (visit, SPLIT):
                exclusions.append(dict(visit=visit, video=video, reason="publisher availability/membership"))
                continue
            try:
                row = discover_window(visit, video, group)
            except HTTPError as exc:
                if exc.code not in (404, 410):
                    raise
                exclusions.append(dict(visit=visit, video=video, reason=f"publisher HTTP {exc.code}"))
                continue
            except ValueError as exc:
                if str(exc) not in {"No five-view window from the registered time/pose rules", "Missing registered public asset"}:
                    raise
                exclusions.append(dict(visit=visit, video=video, reason=str(exc)))
                continue
            rgb = set(row["rgb_sha256"])
            if len(rgb) != 5 or rgb & seen_rgb:
                exclusions.append(dict(visit=visit, video=video, reason="repeated RGB contents"))
                continue
            seen_rgb.update(rgb)
            chosen.append(row)
            denied.add(group)
            print("Locked input", visit, video, row["frames"], flush=True)
            break
        if len(chosen) == policy["distinct_sites"]:
            break
    if len(chosen) != policy["distinct_sites"]:
        raise ValueError("Insufficient independent visits on publisher list")
    seal(WINDOWS, dict(study=STUDY, split=SPLIT, policy_sha256=sha(POLICY), exposure_sha256=sha(EXPOSURE),
                       metadata_sha256=hashes, publisher_revision=arkit.REVISION, registered_visits=len(ranked),
                       windows=chosen, exclusions=exclusions, preparation_only=True, rental_compute_usd=0))


def selected_archives(row):
    """Materialize just the fifteen locked members, retaining their original byte content."""
    directory = trajectory(row["video"]).parent
    if sha(directory / "lowres_wide.traj") != row["trajectory_sha256"]:
        raise ValueError("Source trajectory changed")
    records = {}
    for asset, names in row["members"].items():
        provenance = row["archive_sources"][asset]
        dest = directory / asset
        if not dest.exists():
            partial = dest.with_suffix(".partial")
            with archive(row["video"], asset, provenance) as (remote, _), zipfile.ZipFile(partial, "w") as out:
                for name in names:
                    info = zipfile.ZipInfo(name)
                    out.writestr(info, remote.read(name))
            partial.replace(dest)
        with zipfile.ZipFile(dest) as data:
            if data.namelist() != names:
                raise ValueError("Unexpected members in selective archive")
            member_hashes = [hashlib.sha256(data.read(n)).hexdigest() for n in names]
        if asset == ARCHIVES[0] and member_hashes != row["rgb_sha256"]:
            raise ValueError("RGB changed after roster seal")
        records[asset] = dict(publisher=provenance, selected_archive_sha256=sha(dest),
                              selected_member_sha256=dict(zip(names, member_hashes)))
    records["lowres_wide.traj"] = dict(sha256=row["trajectory_sha256"])
    return directory, records


def prepare():
    require_committed(WINDOWS)
    locked = read(WINDOWS)
    if locked["policy_sha256"] != sha(POLICY) or locked["exposure_sha256"] != sha(EXPOSURE):
        raise ValueError("Window registration changed")
    rooms, details = [], {}
    for row in locked["windows"]:
        visit, video = row["visit"], row["video"]
        detail = PUB / f"fresh_arkit_{visit}.json"
        if detail.is_file():
            record = read(detail)
            if record["roster_sha256"] != sha(WINDOWS):
                raise ValueError("Previous packet targets another roster")
            raw = record["scene"]
            verify_fixture_and_packet(PREP, raw)
        else:
            subset = selected_archives(row)

            def membership(split, v, vid):
                if (split, v, vid) != (SPLIT, visit, video):
                    raise ValueError("Attempt to decode outside the frozen roster")

            def chosen(times, poses):
                if sorted(times) != row["frames"] or not all(times[t][1] in poses for t in times):
                    raise ValueError("Locked timestamps did not survive selective acquisition")
                return list(row["frames"]), row["stride"], row["baseline_m"]

            with (patch.object(arkit, "fetch_membership", membership), patch.object(arkit, "acquire", return_value=subset),
                  patch.object(arkit, "select_window", chosen), patch.object(arkit, "adjacency", overlap_diagnostic(arkit.adjacency))):
                raw = arkit.build(arkit.DATA_ROOT, SPLIT, visit, video, PREP)
            for key in ("raw_input_frames", "exact_rgb_depth_pairs", "pose_and_intrinsics_matched_frames"):
                raw[key] = row[key]
            if set(row["rgb_sha256"]) != frame_hashes(raw):
                raise ValueError("Decoded RGB disagrees with signed model inputs")
            if raw["input_sha256"] in {r["input_sha256"] for r in delivered()}:
                raise ValueError("Novelty audit found a repeated model packet")
            seal(detail, dict(study=STUDY, scene=raw, roster_sha256=sha(WINDOWS)))
        rooms.append(compact(raw, row["site_group"]))
        details[str(visit)] = sha(detail)
        print("Verified separate inputs and reference", raw["scene"], flush=True)
    if any(len({r[key] for r in rooms}) != 6 for key in ("visit","site_group","input_sha256","reference_sha256")):
        raise ValueError("Duplicate visit, site or packet in frozen cohort")
    seal(READY, dict(study=STUDY, publisher_revision=arkit.REVISION, split=SPLIT, rooms=rooms,
                     roster_sha256=sha(WINDOWS), record_sha256=details, independent_geometry_fixture=fixture(),
                     input_keys=["images","extrs","intrs"], reference_keys=["pointclouds","valid_mask"],
                     scores_opened=False, rental_compute_usd=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("lock", "prepare"))
    args = p.parse_args()
    (lock if args.action == "lock" else prepare)()
