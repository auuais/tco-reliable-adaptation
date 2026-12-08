"""Launch one pinned, isolated robot-latency baseline session at a time."""
import argparse
from pathlib import Path
import re
import subprocess
import time

from run_tco_courtyard_camera_local import check_device_available
from run_tco_final_ln_local import device, docker_base, mount
from run_profiled_d0_local import DOCKER, ensure_stopped
from run_profiled_d1_local import host_lock
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


STAGE = ROOT / "results/tco_robot_latency_v1/stage1"
PRIVATE = ROOT / ".build/tco_robot_latency_v1/stage1"
PREPARATION = Path("E:/ResearchData/TCO/preparation")
KITTI = ROOT / "manifests/tco_kitti_update_profile_v1.json"
ROOMS = ROOT / "manifests/tco_fixed_camera_cache10_v1.json"
METHODS = ("PackedStorage10", "TCO10")
STIMULI = ("drive0061", "office", "courtyard")


def registration():
    driving = read(KITTI)
    kitti = next(job for job in driving["jobs"] if job["room"].endswith("0061"))
    rooms = read(ROOMS)["jobs"]
    office = next(job for job in rooms if job["slug"] == "office__seq-02")
    courtyard = next(job for job in rooms if job["slug"] == "courtyard")
    paths = [Path(driving["packets"]), PREPARATION / "tco_two_track_v1", PREPARATION / "tco_two_track_v1"]
    return {identifier: dict(
        job={key: row[key] for key in ("dataset", "room", "slug", "frames", "input_sha256",
                                      "input_file_sha256")}, model=str(paths[i] / "model" / (row["slug"]+".npz")),
        reference=str(paths[i] / "reference" / (row["slug"]+".npz")))
        for i, (identifier, row) in enumerate(zip(STIMULI, (kitti, office, courtyard)))}


def launch(name, arm, mode, roster, registry, patch_embed, cold_only):
    check_device_available()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,45}", name):
        raise ValueError("Invalid session name")
    attempt = PRIVATE / name
    attempt.mkdir(parents=True, exist_ok=False)
    windows = []
    packets = {}
    for i, stimulus in enumerate(roster):
        packet = registry[stimulus]
        model = Path(packet["model"])
        if sha(model) != packet["job"]["input_file_sha256"]:
            raise RuntimeError(f"Model packet changed: {model}")
        inside = f"/packets/{stimulus}.npz"
        packets[inside] = model
        window_mode = ("fresh" if i == 0 else "resident") if mode == "fresh-then-resident" else mode
        warmup = i == 0 and not cold_only and mode != "fresh-then-resident"
        windows.append(dict(packet=inside, job=dict(packet["job"], seed=7, mode=window_mode, stimulus=stimulus,
                            role="warmup" if warmup else "timed", id=f"{i:02d}_{stimulus}")))
    plan = dict(arm=arm, resident=mode != "fresh", resident_patch_embed=patch_embed, windows=windows)
    seal(attempt / "plan.json", plan)
    name = "tco-robot-" + name
    cmd = docker_base(name, True)
    for dst, src in packets.items():
        cmd += mount(src, dst)
    cmd += mount(Path("E:/ResearchData/TCO/checkpoints/VGGT-1B"), "/data/checkpoints/VGGT-1B")
    cmd += mount(attempt, "/case", writable=True)
    cmd += [IMAGE, "python", "-u", "scripts/tco_robot_resident_worker.py", "--plan", "/case/plan.json",
            "--out", "/case/windows"]
    seal(attempt / "start.json", dict(name=name, initial_gpu=device(), parameters=plan, command=cmd,
                                     image=IMAGE, worker_sha256=sha(ROOT/"scripts/tco_robot_resident_worker.py")))
    start = time.monotonic()
    created = False
    rc = None
    active = None
    deadline_phase = None
    telemetry = []
    try:
        subprocess.run(cmd, check=True, timeout=60, capture_output=True)
        created = True
        logfile = attempt / "worker.log"
        with logfile.open("wb") as output, logfile.open("r", encoding="utf-8", errors="replace") as monitor:
            child = subprocess.Popen(DOCKER + ["start", "-a", name], stdout=output, stderr=subprocess.STDOUT)
            deadline = time.monotonic()+150
            next_sample = time.monotonic()
            while child.poll() is None:
                now = time.monotonic()
                for line in monitor.readlines():
                    if line.startswith("window_begin "):
                        active = line.split()[1]
                        deadline = now+210
                    elif line.startswith("window_end "):
                        active = None
                        deadline = now+150
                if now > deadline:
                    deadline_phase = "window" if active is not None else "initialization_or_teardown"
                    ensure_stopped(name)
                    break
                if now >= next_sample:
                    telemetry.append(dict(offset_seconds=now-start, window=active, gpu=device()))
                    next_sample = now+5
                time.sleep(.2)
            rc = child.wait(timeout=20)
    finally:
        if created:
            ensure_stopped(name)
        statuses = []
        for win in windows:
            identifier = win["job"]["id"]
            out = attempt / "windows" / identifier
            statuses.append(dict(id=identifier, role=win["job"]["role"],
                status="completed" if (out/"complete.json").exists() else "failed" if
                (out/"failed.json").exists() else "timeout" if identifier == active and
                deadline_phase == "window" else "no_receipt"))
        seal(attempt / "terminal.json", dict(exit_code=rc, occupied_seconds=time.monotonic()-start,
             final_gpu=device(), windows=statuses, deadline_phase=deadline_phase, telemetry=telemetry))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--arm", choices=METHODS, required=True)
    parser.add_argument("--mode", choices=("resident", "fresh", "fresh-then-resident"), required=True)
    parser.add_argument("--windows", choices=STIMULI, nargs="+", required=True,
                        help="The first window is excluded unless cold timing is selected")
    parser.add_argument("--stream-patch-embed", action="store_true")
    parser.add_argument("--cold-only", action="store_true", help="Time one isolated fresh process")
    args = parser.parse_args()
    if args.cold_only and (args.mode != "fresh" or len(args.windows) != 1):
        parser.error("--cold-only requires one fresh window")
    if args.mode == "fresh-then-resident" and len(args.windows) < 2:
        parser.error("fresh-then-resident requires two or more windows")
    registry = registration()
    STAGE.mkdir(parents=True, exist_ok=True)
    if not (STAGE/"inputs.json").exists():
        for packet in registry.values():
            packet["model_sha256"] = sha(Path(packet["model"]))
            packet["reference_sha256"] = sha(Path(packet["reference"]))
        seal(STAGE/"inputs.json", registry)
    else:
        registry = read(STAGE/"inputs.json")
    with host_lock():
        launch(args.name, args.arm, args.mode, args.windows, registry, not args.stream_patch_embed, args.cold_only)


if __name__ == "__main__":
    main()
