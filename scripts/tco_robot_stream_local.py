"""Launch the stream comparison in the pinned local container with model packets only."""

import argparse
import math
from pathlib import Path
import re
import subprocess
from time import monotonic, sleep

from run_profiled_d0_local import DOCKER, ensure_stopped
from run_profiled_d1_local import host_lock
from run_tco_courtyard_camera_local import check_device_available
from run_tco_final_ln_local import device, docker_base, mount
from tco_final_ln_protocol import IMAGE, ROOT, seal, sha
from tco_robot_stream import source_packets


def launch(name, arrival_interval, extra):
    check_device_available()
    attempt = ROOT / ".build/tco_robot_latency_v1/stage3" / name
    attempt.mkdir(parents=True, exist_ok=False)
    prep = Path("E:/ResearchData/TCO/preparation")
    packets = source_packets(prep / "tco_six120_v1/kitti/model", prep / "tco_two_track_v1/model")
    cmd = docker_base(name, True)
    for index, packet in enumerate(packets):
        if sha(packet.path) != packet.job["input_file_sha256"]:
            raise ValueError(f"Unexpected stream packet: {packet.path}")
        target = "kitti" if index == 0 else "rooms"
        cmd += mount(packet.path, f"/packets/{target}/{packet.path.name}")
    for filename in ("tco_six120_v1/kitti.json", "tco_frontier_depth_storage_v1.json"):
        cmd += mount(ROOT / "manifests" / filename, f"/workspace/manifests/{filename}")
    cmd += mount(Path("E:/ResearchData/TCO/checkpoints/VGGT-1B"), "/data/checkpoints/VGGT-1B")
    cmd += mount(attempt, "/case", writable=True)
    cmd += [IMAGE, "python", "-u", "scripts/tco_robot_stream_gpu.py", "--kitti-model", "/packets/kitti",
            "--two-track-model", "/packets/rooms", "--out", "/case/windows",
            "--arrival-interval", str(arrival_interval), *extra]
    seal(attempt / "start.json", dict(command=cmd, initial_gpu=device(),
         code_sha256={filename: sha(ROOT / "scripts" / filename) for filename in
                      ("tco_robot_stream.py", "tco_robot_stream_gpu.py", "tco_robot_resident_worker.py")}))
    created = False
    rc = None
    active = None
    deadline_phase = None
    start = monotonic()
    telemetry = []
    stopped = None
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
        created = True
        logfile = attempt / "worker.log"
        with logfile.open("wb") as output, logfile.open("r", encoding="utf-8", errors="replace") as monitor:
            child = subprocess.Popen(DOCKER + ["start", "-a", name], stdout=output, stderr=subprocess.STDOUT)
            deadline = monotonic() + 150
            next_sample = monotonic()
            while child.poll() is None:
                now = monotonic()
                for line in monitor.readlines():
                    if line.startswith("window_begin "):
                        active = line.split()[1]
                        deadline = now + 210
                    elif line.startswith("window_end "):
                        active = None
                        deadline = now + 150 + arrival_interval
                if now >= deadline:
                    deadline_phase = "window" if active is not None else "outside_window"
                    ensure_stopped(name)
                    break
                if now >= next_sample:
                    telemetry.append(dict(offset_seconds=now - start, window=active, gpu=device()))
                    next_sample = now + 5
                sleep(0.2)
            rc = child.wait(timeout=20)
    finally:
        if created:
            stopped, _ = ensure_stopped(name)
        seal(attempt / "terminal.json", dict(exit_code=rc, occupied_seconds=monotonic() - start, final_gpu=device(),
             timeout_window=active if deadline_phase == "window" else None, deadline_phase=deadline_phase,
             stopped_verified=stopped is not None, telemetry=telemetry))
    if rc != 0 or stopped is None or not (attempt / "windows/complete.json").is_file():
        raise RuntimeError(f"Incomplete comparison: {attempt}")
    print(attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--arrival-interval", type=float, default=0.0)
    parser.add_argument("--stream-patch-embed", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,45}", args.name):
        parser.error("Use a fresh lowercase alphanumeric or hyphenated name")
    if not math.isfinite(args.arrival_interval) or args.arrival_interval < 0:
        parser.error("The arrival interval must be finite and nonnegative")
    with host_lock():
        launch("tco-robot-stream-" + args.name, args.arrival_interval,
               ["--stream-patch-embed"] if args.stream_patch_embed else [])


if __name__ == "__main__":
    main()
