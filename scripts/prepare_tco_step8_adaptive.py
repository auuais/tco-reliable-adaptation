"""Stage a prospective adaptive-stop holdout from publisher ARKitScenes and historical Office."""
from datetime import datetime, timezone
from pathlib import Path
import re
from unittest.mock import patch
from zipfile import ZipFile

import prepare_tco_step8_holdout as holdout
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_step8_adaptive_v1"
PUB = ROOT / "results" / STUDY
PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
INTAKE = holdout.intake


def numeric_ids(value):
    return {int(token) for token in re.findall(r"(?<!\d)\d{5,9}(?!\d)", str(value))}


def storage_index():
    base = PREP.parent.parent
    roots = [PREP.parent, base / "data/arkitscenes", base / "archives", base / "research_results"]
    files = INTAKE.list_rg(["rg", "--files", "--no-ignore", "--hidden", "--null",
                            "-g", f"!**/{STUDY}/**", *map(str, roots)])
    indexed = set().union(*(numeric_ids(path) for path in files))
    archives = []
    for path in sorted(p for p in files if p.suffix.lower() == ".zip"):
        with ZipFile(path) as archive:
            members = archive.namelist()
        ids = set().union(*(numeric_ids(member) for member in members))
        indexed.update(ids)
        archives.append(dict(path=str(path), members=len(members), numeric_id_count=len(ids)))
    return indexed, dict(roots=list(map(str, roots)), files=len(files), zip_indexes=archives)


def freeze():
    target = PUB / "fresh_arkit_windows.json"
    if target.is_file():
        return target

    candidates, metadata, revision = INTAKE.selection("arkit")
    splits, assets, laser, _, _ = INTAKE.discover()
    groups = INTAKE.site_groups(assets, laser)
    storage, inventory = storage_index()
    exposed = set(read(PUB / "fresh_exposure.json")["arkit_visits"])
    old_holdout = ROOT / "results/tco_step8_holdout_v1/fresh_arkit_windows.json"
    prior_windows = read(old_holdout)["windows"]
    prior_rgb = {hash_value for window in prior_windows for hash_value in window["rgb_sha256"]}
    exposed.update(visit for window in prior_windows for visit in window["associated_visits"])
    excluded, accepted, seen = [], [], set()

    def screen():
        for visit, video, group in candidates:
            if group in seen:
                continue
            visits = {member for member, label in groups.items() if label == group} | {visit}
            videos = {INTAKE.number(row["video_id"]) for row in (*splits, *assets)
                      if INTAKE.number(row["visit_id"]) in visits} - {None}
            ids = visits | videos
            if visits & exposed or ids & storage:
                excluded.append(dict(visit=visit, video=video, associated_visits=sorted(visits),
                                     prior_visits=sorted(visits & exposed), storage_hits=sorted(ids & storage)))
                seen.add(group)
                continue
            matches = holdout.history_matches(ids)
            if matches:
                excluded.append(dict(visit=visit, video=video, commits=matches))
                seen.add(group)
                continue
            membership[group] = (sorted(visits), sorted(videos))
            yield visit, video, group

    membership = {}
    for window in INTAKE.lock_arkit(screen(), excluded):
        if set(window["rgb_sha256"]) & prior_rgb:
            excluded.append(dict(visit=window["visit"], video=window["video"], reason="Historical holdout RGB match"))
            continue
        visits, videos = membership[window["site_group"]]
        accepted.append(dict(window, associated_visits=visits, associated_videos=videos, all_ref_git_matches=[]))
        print("Selected", window["visit"], window["frames"], flush=True)
        if len(accepted) == 4:
            break
    if len(accepted) != 4:
        raise RuntimeError("Four fresh publisher site components are required.")
    seal(target, dict(study=STUDY, windows=accepted, exclusions=excluded, storage_screen=inventory,
                      frozen_at_utc=datetime.now(timezone.utc).isoformat(), publisher_metadata_sha256=metadata,
                      publisher_revision=revision, exposure_sha256=sha(PUB / "fresh_exposure.json"),
                      previous_holdout_sha256=sha(old_holdout),
                      selection="Ascending Validation visit and video IDs, first pose-eligible five-view window per distinct site component"))
    return target


if __name__ == "__main__":
    with (patch.object(holdout, "STUDY", STUDY), patch.object(holdout, "PUB", PUB),
          patch.object(holdout, "PREP", PREP), patch.object(holdout, "freeze_windows", freeze)):
        holdout.main()
