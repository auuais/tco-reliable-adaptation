"""Freeze four additional real ARKitScenes sites and stage the historical Office packet."""
from datetime import datetime, timezone
from pathlib import Path
import re
from shutil import copyfile
import subprocess
from unittest.mock import patch

import numpy as np

import prepare_tco_five_view_avg_lora as intake
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_step8_holdout_v1"
PUB = ROOT / "results" / STUDY
PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
OFFICE_SOURCE = ROOT / "results/tco_two_track_v1/stress_inputs.json"


def office_packet():
    row = next(row for row in read(OFFICE_SOURCE)["rooms"] if row["slug"] == "office__seq-02")
    source = PREP.parent / "tco_two_track_v1"
    row = dict(row, scene="7scenes/office/seq-02", cohort="office_stress")
    for role in ("model", "reference"):
        name = row["slug"] + ".npz"
        dest = PREP / role / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            partial = dest.with_suffix(".partial")
            copyfile(source / role / name, partial)
            partial.replace(dest)
    intake.hs.check_packet(row)
    seal(PUB / "office_packet.json", dict(room=row, source=str(OFFICE_SOURCE),
                                          source_sha256=sha(OFFICE_SOURCE), packet_root=str(PREP)))
    return row


def history_matches(ids):
    expression = r"(^|[^[:digit:]])(" + "|".join(map(str, sorted(ids))) + r")([^[:digit:]]|$)"
    return subprocess.check_output(["git", "log", "--all", "--root", "--format=%H", "-G", expression,
                                    "--", "manifests", "results", "reports", "docs", "runs", "scripts"],
                                   cwd=ROOT, text=True).splitlines()


def freeze_windows():
    target = PUB / "fresh_arkit_windows.json"
    if target.is_file():
        return target
    candidates, metadata, revision = intake.selection("arkit")
    splits, assets, laser, _, _ = intake.discover()
    groups = intake.site_groups(assets, laser)
    exclusion_log, windows = [], []
    for window in intake.lock_arkit(candidates, exclusion_log):
        group = window["site_group"]
        visits = {v for v in groups if groups[v] == group} | {window["visit"]}
        videos = {intake.number(r["video_id"]) for r in (*splits, *assets) if intake.number(r["visit_id"]) in visits}
        ids = visits | (videos - {None})
        matches = history_matches(ids)
        if matches:
            exclusion_log.append(dict(visit=window["visit"], video=window["video"],
                                      reason="Independent Git identifier history match", commits=matches))
            continue
        windows.append(dict(window, associated_visits=sorted(visits), associated_videos=sorted(videos - {None}),
                            all_ref_git_matches=matches))
        print("Selected", window["visit"], window["frames"], flush=True)
        if len(windows) == 4:
            break
    if len(windows) != 4:
        raise ValueError("Could not identify four unexposed ARKitScenes sites")
    seal(target, dict(study=STUDY, windows=windows, exclusions=exclusion_log,
                      frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                      selection="Ascending publisher visit and video IDs, distinct physical site components, "
                                "first registered pose-eligible five-view window with distinct RGB",
                      publisher_metadata_sha256=metadata, publisher_revision=revision,
                      exposure_sha256=sha(PUB / "fresh_exposure.json")))
    return target


def verify_roster(roster, lock):
    windows = read(lock)["windows"]
    exposure = read(PUB / "fresh_exposure.json")
    if read(lock)["exposure_sha256"] != sha(PUB / "fresh_exposure.json"):
        raise ValueError("Freshness audit changed since window selection")
    visits = {visit for w in windows for visit in w["associated_visits"]}
    ids = visits | {video for w in windows for video in w["associated_videos"]}
    if visits & set(exposure["arkit_visits"]):
        raise ValueError("A frozen site overlaps prior ARKit exposure")
    rgb = [item for w in windows for item in w["rgb_sha256"]]
    if len(rgb) != 20 or len(set(rgb)) != 20:
        raise ValueError("Repeated source image in the holdout panel")
    storage = [PREP.parent, PREP.parent.parent / "data/arkitscenes", PREP.parent.parent / "archives"]
    paths = intake.list_rg(["rg", "--files", "--no-ignore", "--null", "-g", f"!**/{STUDY}/**", *map(str, storage)])
    hits = [p for p in paths if ids & {int(s) for s in re.findall(r"(?<!\d)\d{5,9}(?!\d)", str(p))}]
    if hits:
        raise ValueError(f"Holdout source IDs appear in prior data/cache paths: {hits}")

    rooms = []
    for row in [*roster["fresh"], roster["office"]]:
        h, w = row["raster"]
        filename = row["slug"] + ".npz"
        arkit = row["dataset"] == "arkitscenes"
        geometry_dtype = np.float32 if arkit else np.float64
        with np.load(PREP / "model" / filename) as inputs:
            shapes = {"images": (5, 3, h, w), "extrs": (5, 3, 4), "intrs": (5, 3, 3)}
            for name, shape in shapes.items():
                arr = inputs[name]
                dtype = geometry_dtype if name == "extrs" else np.float32
                if arr.shape != shape or arr.dtype != dtype or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid model input {name} for {row['room']}")
            if inputs["images"].min() < 0 or inputs["images"].max() > 1:
                raise ValueError(f"Invalid RGB range for {row['room']}")
        with np.load(PREP / "reference" / filename) as reference:
            points, mask = reference["pointclouds"], reference["valid_mask"]
            if (points.shape != (5, h, w, 3) or points.dtype != geometry_dtype
                    or mask.shape != (5, h, w) or mask.dtype != np.bool_ or not np.isfinite(points[mask]).all()):
                raise ValueError(f"Invalid reference geometry for {row['room']}")
            if arkit and np.any(points[~mask] != 0):
                raise ValueError(f"Invalid point values outside the mask for {row['room']}")
            counts = mask.sum(axis=(1, 2)).tolist()
            if min(counts) == 0:
                raise ValueError(f"No reference support in a view for {row['room']}")
        rooms.append(dict(room=row["scene"], valid_pixels=counts))
    seal(PUB / "input_verification.json", dict(study=STUDY, rooms=rooms,
                                                prior_record_count=len(exposure["prior_records"]),
                                                prior_visit_count=len(exposure["arkit_visits"]),
                                                prior_storage_roots=[str(p) for p in storage],
                                                prior_storage_path_hits=[],
                                                fresh_source_rgb_count=len(rgb),
                                                fresh_window_lock_sha256=sha(lock)))


def main():
    PUB.mkdir(parents=True, exist_ok=True)
    with (patch.object(intake, "PUB", PUB), patch.object(intake, "PREP", PREP),
          patch.object(intake, "STUDY", STUDY), patch.object(intake.ar, "SOURCE", PREP / "arkit_publisher"),
          patch.object(intake.hs, "PREP", PREP)):
        office = office_packet()
        lock = freeze_windows()
        lock_hash = sha(lock)
        fresh = []
        for window in read(lock)["windows"]:
            receipt = PUB / f"fresh_arkit_{window['visit']}.json"
            if receipt.is_file():
                record = read(receipt)
                if record["window_lock_sha256"] != lock_hash:
                    raise ValueError("Existing receipt disagrees with the window lock")
                row = record["room"]
            else:
                row, details = intake.prepare_arkit(window)
                seal(receipt, dict(room=row, details=details, window_lock_sha256=lock_hash))
            intake.hs.check_packet(row)
            fresh.append(dict(row, cohort="fresh_real"))
            print("Verified", row["room"], flush=True)
        for key in ("site_group", "input_sha256", "reference_sha256"):
            if len({r[key] for r in fresh}) != 4:
                raise ValueError(f"Fresh roster repeats {key}")
        roster = dict(study=STUDY, fresh=fresh, office=office, packet_root=str(PREP),
                      fresh_window_lock_sha256=lock_hash, office_receipt_sha256=sha(PUB / "office_packet.json"))
        verify_roster(roster, lock)
        seal(PUB / "input_roster.json", roster)


if __name__ == "__main__":
    main()
