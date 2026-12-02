"""Registration and packet checks for the local six-dataset TCO comparison."""

from collections import Counter
import hashlib
from itertools import permutations
from pathlib import Path
import random
import re

import numpy as np

from prepare_tco_final_ln_data import array_signature
from tco_final_ln_protocol import ROOT, read, sha


STUDY = "tco_six120_v1"
TUM = "tum_rgbd"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
SHARDS = REGISTER.with_suffix("")
PUBLIC = ROOT / "results" / STUDY
PRIVATE = ROOT / "reports" / STUDY
HISTORICAL = ROOT / "manifests/tco_ten_fresh_fixed_v1.json"
ADAPTIVE = ROOT / "manifests/tco_step8_adaptive_v1.json"
QUALIFICATION = ROOT / "results/tco_step8_adaptive_v1/worker_qualification.json"
WINDOWS_PER_DATASET = 20
NUMBER_OF_DATASETS = 6
SEED = 7
ORDER_SEED = 20261202
BUDGET_SECONDS = 210
CLEANUP_SECONDS = 30
WORKERS = {
    "Full10": "scripts/run_tco_fixed_camera.py",
    "PackedStorage10": "scripts/run_tco_frontier_depth_storage_model.py",
    "AdaptiveStep8": "scripts/run_tco_step8_adaptive_model.py",
}
METHODS = tuple(WORKERS)
STATUS = ("completed", "timeout", "oom", "method_error", "late", "infrastructure_error")
REQUIRED_PINS = (
    "scripts/tco_six120_protocol.py",
    "scripts/run_tco_six120.py",
    "scripts/score_tco_six120.py",
    "scripts/report_tco_six120.py",
    "scripts/score_tco_fixed_camera.py",
    "scripts/run_tco_fixed_camera_local.py",
    "scripts/run_tco_step8_adaptive.py",
    *WORKERS.values(),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    return dict(path=Path(path).resolve().as_posix(), sha256=sha(path))


def checked_file(receipt):
    path = Path(receipt["path"])
    require(sha(path) == receipt["sha256"], f"Pinned file changed: {path}")
    return path


def token(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", value) is not None


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def shard_path(dataset):
    require(token(dataset), f"Invalid dataset: {dataset}")
    return SHARDS / (dataset + ".json")


def make_schedules(dataset, windows):
    # For six permutations the first 18 windows give exactly six positions
    # of each type per arm. Two cyclic orders give at most one extra per position.
    keyed_seed = int.from_bytes(hashlib.sha256(f"{ORDER_SEED}/{dataset}".encode()).digest()[:8], "big")
    randomizer = random.Random(keyed_seed)
    windows = sorted(windows, key=lambda row: row["slug"])
    randomizer.shuffle(windows)
    extra = list(METHODS)
    randomizer.shuffle(extra)
    schedules = list(permutations(METHODS)) * 3 + [tuple(extra), tuple(extra[1:] + extra[:1])]
    randomizer.shuffle(schedules)
    return [(row, list(order)) for row, order in zip(windows, schedules, strict=True)]


def jobs_for(dataset, schedules):
    for ordinal, (window, methods) in enumerate(schedules, 1):
        for position, method in enumerate(methods, 1):
            adaptive = method == "AdaptiveStep8"
            yield dict(window, id=f'six120_{dataset}_{window["slug"]}_{method}', dataset=dataset,
                       cohort=dataset, batch="fresh", phase="resource", profile="clean",
                       arm="PackedStorage10" if adaptive else method, method="adaptive" if adaptive else method,
                       deployment=method, seed=SEED, steps=10, readout_update=None if adaptive else 10,
                       window_ordinal=ordinal, within_block_position=position)


def validate_release(release, dataset):
    windows = release["windows"]
    require(release["dataset"] == dataset and len(windows) == WINDOWS_PER_DATASET,
            f"Expected {WINDOWS_PER_DATASET} frozen windows in {dataset}")
    require(isinstance(release.get("gt_protocol"), str) and release["gt_protocol"].strip(),
            f"Missing reference support description for {dataset}")
    sites, slugs, source_hashes = set(), set(), set()
    prepared = Path(release["packets"])
    require(prepared.is_absolute(), "Use an absolute packet root")
    checked = []
    for row in windows:
        slug, site = row["slug"], row["site_group"]
        rgb = row["rgb_sha256"]
        if isinstance(rgb, dict):
            rgb = list(rgb.values())
        require(row["dataset"] == dataset and token(slug) and slug not in slugs, f"Invalid or duplicate slug {slug}")
        require(isinstance(site, (str, int)) and str(site).strip(), f"Missing physical site: {dataset}/{slug}")
        if dataset == TUM:
            require(isinstance(row.get("recording"), str) and row["recording"].strip(), f"Missing TUM recording: {slug}")
        else:
            require(str(site) not in sites, f"Physical site repeated: {dataset}/{site}")
        require(len(row["frames"]) == len(set(row["frames"])) == len(rgb) == len(set(rgb)) == 5,
                f"Window must have five different source frames: {slug}")
        require(all(map(digest, rgb)) and not source_hashes.intersection(rgb), f"Repeated or invalid source RGB: {slug}")
        require(all(digest(row[field]) for field in ("input_sha256", "reference_sha256", "input_file_sha256",
                                                    "reference_file_sha256")), f"Missing packet pins for {slug}")
        require(isinstance(row.get("room"), str) and row["room"].strip(), f"Missing window's room identity: {slug}")
        sites.add(str(site))
        slugs.add(slug)
        source_hashes.update(rgb)
        evidence = check_packets(prepared, row)
        checked.append(dict(row, rgb_sha256=rgb, **evidence))
    if dataset == TUM:
        groups = {}
        for row in checked:
            recording, site = row["recording"], str(row["site_group"])
            group, seen = groups.setdefault(recording, (site, set()))
            require(group == site and not seen.intersection(row["frames"]),
                    f"TUM recording has overlapping frames or conflicting site groups: {recording}")
            seen.update(row["frames"])
    return checked


def check_packets(prepared, row):
    model = prepared / "model" / f'{row["slug"]}.npz'
    reference = prepared / "reference" / f'{row["slug"]}.npz'
    require(sha(model) == row["input_file_sha256"] and sha(reference) == row["reference_file_sha256"],
            f"Packet files differ for {row['slug']}")
    h, w = row["raster"]
    require(type(h) is int and h > 0 and h % 14 == 0 and w == 518, f"Invalid model raster: {row['raster']}")
    with np.load(model, allow_pickle=False) as packet:
        require(set(packet.files) == {"images", "extrs", "intrs"}, f"Unexpected model fields: {model}")
        images, extrs, intrs = (packet[key] for key in ("images", "extrs", "intrs"))
    require(images.shape == (5, 3, h, w) and extrs.shape in ((5, 3, 4), (5, 4, 4)) and intrs.shape == (5, 3, 3)
            and images.dtype == np.float32 and all(v.dtype.kind == "f" and np.isfinite(v).all()
                                                    for v in (images, extrs, intrs))
            and (np.diagonal(intrs, axis1=-2, axis2=-1)[:, :2] > 0).all(), f"Invalid model arrays: {model}")
    require(array_signature(dict(rgb=images, poses=extrs, intrinsics=intrs)) == row["input_sha256"],
            f"Decoded model arrays changed: {model}")
    with np.load(reference, allow_pickle=False) as packet:
        surface, valid = packet["pointclouds"], packet["valid_mask"]
    require(valid.dtype == np.bool_ and valid.shape == (5, h, w) and surface.dtype == np.float32
            and surface.shape == (5, h, w, 3) and np.isfinite(surface[valid]).all(), f"Invalid support: {reference}")
    counts = valid.reshape(5, -1).sum(1)
    require((counts > 0).all() and array_signature(dict(surface=surface, mask=valid)) == row["reference_sha256"],
            f"Invalid view support or changed reference arrays: {reference}")
    processed = [array_signature(dict(rgb=frame)) for frame in images]
    require(len(set(processed)) == 5, f"Identical processed RGB: {model}")
    return dict(valid_reference_points_per_view=counts.tolist(), processed_rgb_sha256=processed)


def validate_shards(shards):
    for key in ("rgb_sha256", "processed_rgb_sha256"):
        counts = Counter(hash_value for record in shards for row, _ in record["schedule"] for hash_value in row[key])
        duplicate = next((value for value, count in counts.items() if count != 1), None)
        require(duplicate is None, f"Frame duplicated across registered windows: {key}/{duplicate}")
