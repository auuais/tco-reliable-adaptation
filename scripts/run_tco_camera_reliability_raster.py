"""Stage and execute the local full-raster recovery and frozen resolution sweep."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
from unittest.mock import patch

import prepare_tco_fresh_focal as fresh_inputs
import prepare_tco_matched_spacing as spacing_inputs
import run_tco_fresh_focal_3080 as fresh
import run_tco_spacing_3080 as spacing
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_six120_protocol import BUDGET_SECONDS, require


STUDY = "tco_camera_reliability_v1"
PUBLIC = ROOT / "results" / STUDY
SCRATCH = Path("E:/ResearchData/TCO/runs") / STUDY
SOURCE = Path("E:/ResearchData/TCO/data/7scenes")
REGISTER = ROOT / "manifests" / f"{STUDY}_recovery_resolution.json"
WORKER = "scripts/tco_camera_reliability_frozen_worker.py"
UPSTREAM = "third_party/TCO/base_models/vggt/vggt/utils/load_fn.py"
RASTERS = ((224, 294), (266, 350), (308, 406), (350, 462), (392, 518))
RECOVERY_SECONDS = 900
COHORT_DIRS = {"fresh": fresh.SCRATCH, "earlier": spacing.SCRATCH, "resolution": SCRATCH / "resolution"}


def raster_key(raster):
    return "x".join(map(str, raster))


def resolution_input(raster):
    return PUBLIC / "resolution" / f"inputs_{raster_key(raster)}.json"


def resolution_packets(raster):
    return COHORT_DIRS["resolution"] / "inputs" / raster_key(raster)


def stage():
    import numpy as np
    from PIL import Image

    original_frame = spacing_inputs.read_frame
    base_path = fresh.INPUT_MANIFESTS["392x518"]
    base = read(base_path)
    for height, width in RASTERS:
        require(height == round(480 * width / 640 / 14) * 14 <= width, "Unexpected crop or rounded shape")

        def bicubic_frame(source, recording, frame):
            row = original_frame(source, recording, frame)
            rgb_path = source / row["source"]["color.png"]["path"]
            with Image.open(rgb_path) as image:
                pixels = np.asarray(image.resize((width, height), Image.Resampling.BICUBIC))
            row["rgb"] = pixels.transpose(2, 0, 1).astype(np.float32) / 255
            return row

        with patch.object(spacing_inputs, "read_frame", bicubic_frame):
            manifest = fresh_inputs.prepare(SOURCE, resolution_packets((height, width)), (height, width))
        require(base["source_files"] == manifest["source_files"], "Source files differ from the fresh cohort")
        manifest["study"] = STUDY + "_resolution"
        manifest["calibration"]["rgb_resize"] = (
            f"Upstream VGGT crop-mode bicubic resize with target width {width}; rounded height {height}; "
            "no crop/pad; separate x/y half-pixel intrinsics resize"
        )
        if raster_key((height, width)) in fresh.INPUT_MANIFESTS:
            historical = read(fresh.INPUT_MANIFESTS[raster_key((height, width))])
            require([row["reference_sha256"] for row in historical["windows"]] ==
                    [row["reference_sha256"] for row in manifest["windows"]], "Endpoint score support changed")
        seal(resolution_input((height, width)), manifest)


def originals():
    """Read only the original 210-second attempt ledgers."""
    fresh_record = fresh.load_record()
    earlier_record = read(spacing.REGISTER)
    earlier_manifest, earlier_jobs = spacing.verify_record(earlier_record)
    sets = {
        "fresh": (fresh.INPUT_MANIFESTS["392x518"],
                  [job for job in fresh_record["jobs"] if job["raster"] == [392, 518]]),
        "earlier": (earlier_manifest, earlier_jobs),
    }
    records = []
    for cohort, (manifest, jobs) in sets.items():
        windows = {window["id"]: window for window in read(manifest)["windows"]}
        with patch.object(spacing, "SCRATCH", COHORT_DIRS[cohort]):
            for job in jobs:
                attempts = []
                for directory in sorted(spacing.attempt_dir(job, 1).parent.glob("attempt[0-9][0-9]")):
                    number = int(directory.name[-2:])
                    row = spacing.get_terminal(job, number)
                    if row["budget_seconds"] == BUDGET_SECONDS:
                        attempts.append(dict(row, attempt=number, terminal_sha256=sha(directory / "terminal.json")))
                require(attempts and attempts[-1]["status"] in ("timeout", "completed"),
                        f"Original 210-second terminal outcome missing: {job['id']}")
                records.append(dict(cohort=cohort, job=job, window=windows[job["slug"]],
                                    attempts=attempts, input_manifest=manifest.relative_to(ROOT).as_posix()))
    return records


def register():
    originals_roster = originals()
    recovery = []
    for entry in originals_roster:
        if entry["attempts"][-1]["status"] == "timeout":
            job = entry["job"]
            recovery.append(dict(entry, job=dict(job, id=f"camrec_{entry['cohort']}_{job['id']}"),
                                 original_id=job["id"]))
    require(Counter((entry["cohort"], entry["job"]["method"]) for entry in recovery) ==
            {("fresh", "TCO40"): 11, ("earlier", "TCO40"): 9, ("earlier", "TCO10"): 5},
            "Unexpected timeout roster")

    fresh_jobs = {entry["job"]["slug"]: entry["job"] for entry in originals_roster
                  if entry["cohort"] == "fresh" and entry["job"]["method"] == "FrozenVGGT"}
    manifests = {raster: read(resolution_input(raster)) for raster in RASTERS}
    resolution = []
    for index, (slug, prototype) in enumerate(fresh_jobs.items()):
        # Rotate raster order so that thermal/host drift is spread across rasters.
        offset = index % len(RASTERS)
        for raster in RASTERS[offset:] + RASTERS[:offset]:
            window, = (row for row in manifests[raster]["windows"] if row["id"] == slug)
            require(prototype["frames"] == window["frame_ids"], f"Frame roster changed for {slug}")
            key = raster_key(raster)
            job = dict(prototype, id=f"camres_{key}_{slug}_FrozenVGGT", phase="resolution",
                       raster=list(raster), raster_key=key, input_sha256=window["input_sha256"],
                       input_file_sha256=window["input_file_sha256"], model_worker_sha256=sha(ROOT / WORKER))
            resolution.append(dict(cohort="resolution", job=job, window=window,
                                   input_manifest=resolution_input(raster).relative_to(ROOT).as_posix()))

    runtime = fresh.load_record()
    pins = dict(runtime["pins"])
    for path in [WORKER, UPSTREAM, "docs/TCO_CAMERA_RELIABILITY.md",
                 Path(__file__).relative_to(ROOT).as_posix(),
                 fresh.REGISTER.relative_to(ROOT).as_posix(), spacing.REGISTER.relative_to(ROOT).as_posix(),
                 read(spacing.REGISTER)["input_manifest"],
                 *((resolution_input(raster).relative_to(ROOT).as_posix()) for raster in RASTERS)]:
        pins[path] = sha(ROOT / path)
    seal(REGISTER, dict(study=STUDY, recovery_seconds=RECOVERY_SECONDS, resolution_seconds=BUDGET_SECONDS,
                        rasters=RASTERS, rental_compute_usd=0, originals=originals_roster,
                        recovery=recovery, resolution=resolution, pins=pins,
                        **{key: runtime[key] for key in ("runtime", "allocated_cap_mib", "checkpoint_sha256",
                                                        "upstream_tco_commit", "normalized_text_pins")}))


def packet_root(entry):
    cohort, job = entry["cohort"], entry["job"]
    if cohort == "resolution":
        return resolution_packets(job["raster"])
    root = COHORT_DIRS[cohort] / "inputs"
    return root / "392x518" if cohort == "fresh" else root


def case_dir(entry, number=1, original=False):
    cohort = entry["cohort"]
    root = COHORT_DIRS[cohort] if original or cohort == "resolution" else SCRATCH / "recovery"
    return root / "cases" / entry["job"]["dataset"] / entry["job"]["id"] / f"attempt{number:02d}"


def observe_gpu_quiet():
    """Reject competing Docker GPU access and retain CPU co-scheduling evidence."""
    frontier = spacing.local.frontier
    live = subprocess.check_output(frontier.DOCKER + ["ps", "-q"], text=True, timeout=25).splitlines()
    states = frontier.docker_json(["inspect", *live]) if live else []
    active_cpu, paused_cpu, gpu = [], [], []
    for container in states:
        config = container["HostConfig"]
        mount_paths = [mount.get(key, "") for mount in container["Mounts"] for key in ("Source", "Destination")]
        gpu_mount = any(path.startswith(("/dev/nvidia", "/dev/dxg", "/dev/dri", "/usr/lib/wsl/lib"))
                        for path in mount_paths)
        if (config.get("DeviceRequests") or config.get("Devices") or config.get("Privileged")
                or config.get("Runtime") == "nvidia" or gpu_mount):
            gpu.append(container["Name"])
        elif container["State"].get("Paused"):
            paused_cpu.append(container["Name"])
        else:
            active_cpu.append(container["Name"])
    require(not gpu, f"Competing Docker GPU or device access: {gpu}")
    active_research = [container["Name"] for container in states if container["Name"] in active_cpu
                       and ("tco.study" in (container["Config"].get("Labels") or {})
                            or container["Name"].startswith(("/tco-", "/frontier-")))]
    return dict(running_cpu_docker=active_cpu, paused_cpu_docker=paused_cpu,
                active_cpu_research=active_research, timing_co_scheduled=bool(active_research),
                gpu_snapshot=spacing.local.gpu.device())


def run(record, queue, limit, resume_failures, method):
    try_root = SCRATCH / queue
    budget = record[queue + "_seconds"]
    with spacing.local.frontier.host_lock(), patch.object(spacing.local.gpu, "MANIFEST", REGISTER), \
            patch.object(spacing.local.frontier, "observe_quiet", observe_gpu_quiet):
        runtime = spacing.verify_runtime(record)
        started = 0
        for entry in record[queue]:
            job = entry["job"]
            if method and job["method"] != method:
                continue
            if (try_root / "PAUSE").exists() or (limit is not None and started >= limit):
                break
            workers = {"FrozenVGGT": WORKER} if queue == "resolution" else spacing.WORKERS
            with patch.multiple(spacing, STUDY=f"{STUDY}_{queue}", REGISTER=REGISTER, SCRATCH=try_root,
                                PACKETS=packet_root(entry), WORKERS=workers), \
                    patch.object(spacing.local, "BUDGET_SECONDS", budget):
                result = spacing.get_terminal(job, 1)
                number = 1
                if result and result["status"] == "infrastructure_error":
                    number = 2
                    result = spacing.get_terminal(job, number)
                if result:
                    require(resume_failures or result["status"] not in ("infrastructure_error", "method_error"),
                            f"Inspect {job['id']}: {result['status']}")
                    continue
                status = spacing.launch(job, number, ROOT / entry["input_manifest"], runtime)
                started += 1
                require(status != "method_error", f"Inspect method failure: {job['id']}")


def progress(directory):
    log = directory / "stdout.log"
    if not log.is_file():
        return {}
    matches = re.findall(r"^\s*(\d+)\s*\|", log.read_text(errors="replace"), re.MULTILINE)
    return dict(stdout_sha256=sha(log), last_logged_step=int(matches[-1]) if matches else None)


def history(entry, original=False):
    if original:
        attempts = entry["attempts"]
    else:
        attempts = []
        for number in (1, 2):
            directory = case_dir(entry, number)
            path = directory / "terminal.json"
            if not directory.exists():
                break
            if not path.is_file():
                return attempts, "active"
            row = read(path)
            require(row["id"] == entry["job"]["id"] and row["stopped"],
                    f"Unexpected terminal state: {directory}")
            attempts.append(dict(row, attempt=number, terminal_sha256=sha(path)))
    return attempts, attempts[-1]["status"] if attempts else "pending"


def status(record, queue):
    counts = Counter()
    for entry in record[queue]:
        attempts, state = history(entry)
        counts[entry["cohort"], entry["job"]["method"], state] += 1
        if state == "active":
            directory = case_dir(entry, len(attempts) + 1)
            print(entry["job"]["id"], state, progress(directory).get("last_logged_step"))
    for key, count in sorted(counts.items()):
        print(*key, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "register", "run", "status"))
    parser.add_argument("--queue", choices=("recovery", "resolution"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--method", choices=("TCO10", "TCO40"))
    parser.add_argument("--resume-failures", action="store_true")
    args = parser.parse_args()
    if args.action == "stage":
        stage()
    elif args.action == "register":
        register()
    elif args.action == "status":
        status(read(REGISTER), args.queue)
    else:
        run(read(REGISTER), args.queue, args.limit, args.resume_failures, args.method)


if __name__ == "__main__":
    main()
