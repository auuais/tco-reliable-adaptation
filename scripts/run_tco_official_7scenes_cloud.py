"""Run the official paired panel serially on one dedicated RunPod A40."""
import argparse
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

from run_profiled_d0 import ROOT, read, sha, write_new
from tco_frozen_prefix_protocol import CHECKPOINT as CHECKPOINT_SHA, TCO as REVISION
from tco_one_percent_protocol import ALLOCATOR


REPORT = ROOT / "reports/tco_official_7scenes_a40_v1"
PACKETS = ROOT / "data/official_7scenes_v1/cloud_model_packets.json"
WORKER = ROOT / "scripts/run_tco_official_7scenes_a40_model.py"
UPSTREAM = ROOT / "third_party/TCO"
MAP = ROOT / "manifests/sevenscenes_full_kf200.json"
PILOT = ("office/seq-07", "stairs/seq-01")
DEADLINE = 210
CASE_LIMIT = 600
MATCHED_FIELDS = ("lora_initial_sha256", "lora_rng_sha256", "view_permutations", "configuration",
                  "input_file_sha256", "raster_shape", "pointcloud_shape")


def atomic_receipt(path, value):
    temp = path.with_suffix(".part")
    write_new(temp, value)
    os.replace(temp, path)


def pairs(stage):
    selections = read(MAP)
    upstream = read(UPSTREAM / "datasets/seq-id-maps/7scenes_mv-recon_seq-id-map-kf200.json")
    if list(selections.items()) != list(upstream.items()) or len(selections) != 18:
        raise ValueError("Official and local sequence manifests diverge")
    registered = []
    for steps in (10, 40):
        for index, (sequence, frames) in enumerate(upstream.items(), 1):
            arms = (f"TCO{steps}", f"PackedStorage{steps}")
            if (index + (steps == 40)) % 2 == 0:
                arms = arms[::-1]
            registered.append(tuple(dict(id=f"{sequence.replace('/', '-')}-{arm}", sequence=sequence,
                                         sequence_index=index, frames=frames, steps=steps, seed=42, arm=arm,
                                         execution_profile="common_retained_taps") for arm in arms))
    if stage == "pilot":
        return [pair for sequence in PILOT for pair in registered if pair[0]["sequence"] == sequence]
    if stage == "remaining":
        return [pair for pair in registered if pair[0]["sequence"] not in PILOT]
    if stage == "strict":
        return [(dict(job, execution_profile="strict_native", id=f"{job['id']}-strict"),)
                for sequence in PILOT for pair in registered for job in pair
                if job["sequence"] == sequence and job["arm"] == "TCO40"]
    return registered


def target_for(job, attempt):
    report = REPORT / "strict" if job["execution_profile"] == "strict_native" else REPORT
    return report / "cases" / str(job["steps"]) / job["sequence"] / job["arm"] / attempt


def receipt_status(job, attempt="attempt01"):
    terminal = target_for(job, attempt) / "terminal.json"
    return read(terminal)["status"] if terminal.exists() else None


def pin_run(checkpoint, run_id):
    packet_manifest = read(PACKETS)
    all_jobs = [job for pair in pairs("all") for job in pair]
    selection = {job["sequence"]: job["frames"] for job in all_jobs}
    packets = packet_manifest["packets"]
    if (list(packets) != list(selection) or packet_manifest["sequence_count"] != 18
            or packet_manifest["view_count"] != 86):
        raise ValueError("Packet manifest disagrees with the official recording roster")
    for sequence, frames in selection.items():
        entry = packets[sequence]
        file = ROOT / entry["path"]
        if (entry["frames"] != frames or file.stat().st_size != entry["bytes"]
                or sha(file) != entry["sha256"]):
            raise ValueError(f"Packet hash or frame selection differs for {sequence}")
    if sha(checkpoint / "model.safetensors") != CHECKPOINT_SHA:
        raise ValueError("Checkpoint differs from the official local pin")
    revision = subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("Upstream checkout differs from the official revision")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=15).splitlines()
    if len(gpu) != 1 or gpu[0].split(",", 1)[0] != "NVIDIA A40":
        raise ValueError("Expected a single NVIDIA A40")
    running = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=15).strip()
    if running:
        raise RuntimeError("Another process owns the benchmark GPU")
    registration = REPORT / "gpu_registration.json"
    pin = dict(run_id=run_id, upstream_commit=revision, checkpoint_sha256=CHECKPOINT_SHA,
               gpu_nvidia_smi=gpu[0], python=platform.python_version(), environment=platform.platform(),
               software_files={path: sha(ROOT / path) for path in (
                   "scripts/run_tco_official_7scenes_cloud.py", "scripts/run_tco_official_7scenes_a40_model.py",
                   "configs/7scenes_baseline.yaml", "third_party/TCO/utils/interfaces.py",
                   "third_party/TCO/tco_vggt_lora.py", "third_party/TCO/peft/lora.py",
                   "scripts/tco_frozen_prefix.py", "scripts/tco_frontier_depth_storage.py",
                   "scripts/tco_frontier_projection.py")},
               packet_manifest_sha256=sha(PACKETS), jobs=all_jobs,
               strict_jobs=[pair[0] for pair in pairs("strict")],
               milestone_seconds=DEADLINE, no_progress_seconds=DEADLINE,
               absolute_case_seconds=CASE_LIMIT)
    if registration.exists():
        if read(registration) != pin:
            raise ValueError("Benchmark registration drifted between cloud stages")
    else:
        atomic_receipt(registration, pin)
    return packets


def artifacts(job, target):
    complete = target / "complete.json"
    record = read(complete)
    point_hash = sha(target / "prediction.npz")
    steps = job["steps"]
    expected_paths = {"compressed": steps} if job["arm"].startswith("PackedStorage") else {}
    if (any(record[key] != val for key, val in job.items()) or record["completed_adam_updates"] != steps
            or record["optimizer_tensors"] != 384 or record["depth_storage_path_counts"] != expected_paths
            or record["direct_parameter_restore"] != bool(expected_paths)
            or record["predictions_sha256"] != point_hash
            or record["lora_rng_sha256"] != sha(target / "lora_rng.json")
            or record["gpu"] != "NVIDIA A40" or record["autocast_dtype"] != "bfloat16"
            or record["cap_bytes"] is not None or record["cap_fraction"] != 1.0):
        raise ValueError("Point export or execution receipt fails qualification")
    return sha(complete), point_hash


def stop_process(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)


def monitor(process, log, started, deadline_epoch):
    last_progress = started
    marker = None
    with log.open("rb") as progress:
        while process.poll() is None:
            for line in progress.readlines():
                if line.startswith(b"TCO_PROGRESS "):
                    last_progress = time.monotonic()
                    marker = line.decode("ascii").strip().removeprefix("TCO_PROGRESS ")
            if time.time() >= deadline_epoch or (REPORT / "PAUSE").exists():
                return "budget_or_pause", marker
            now = time.monotonic()
            if now - started >= CASE_LIMIT:
                return "absolute_case_ceiling", marker
            if now - last_progress >= DEADLINE:
                return "no_progress", marker
            time.sleep(0.2)
    return None, marker


def launch(job, entry, attempt, args):
    target = target_for(job, attempt)
    terminal = target / "terminal.json"
    if terminal.exists():
        return
    target.mkdir(parents=True, exist_ok=False)
    job = dict(job, device_profile="a40", run_id=args.run_id, attempt=attempt,
               input_file_sha256=entry["sha256"])
    spec = target / "job.json"
    write_new(spec, job)
    command = [sys.executable, "-Bu", str(WORKER), str(spec), str(ROOT / entry["path"]),
               "--checkpoint", str(args.checkpoint)]
    write_new(target / "launch.json", dict(command=command, run_id=args.run_id,
                                          deadline_epoch=args.deadline_epoch))
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               HF_HUB_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF=ALLOCATOR)
    log = target / "stdout.log"
    started = time.monotonic()
    print(f"Starting {job['id']} {attempt}", flush=True)
    complete_hash = point_hash = process = reason = marker = None
    status = "error"
    try:
        with log.open("xb", buffering=0) as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            reason, marker = monitor(process, log, started, args.deadline_epoch)
        if reason is not None:
            status = "interrupted" if reason == "budget_or_pause" else "timeout"
        elif process.returncode == 0:
            complete_hash, point_hash = artifacts(job, target)
            status = "completed"
        elif (target / "failed.json").is_file():
            failure = read(target / "failed.json")
            reason = failure["message"]
            if failure["type"] == "OutOfMemoryError":
                status = "oom"
        else:
            reason = "Model process exited without a worker failure receipt"
    except (OSError, subprocess.SubprocessError, KeyError, ValueError) as error:
        reason = str(error)
    finally:
        if process is not None:
            stop_process(process)
        occupied = time.monotonic() - started
        atomic_receipt(terminal, dict(id=job["id"], run_id=args.run_id, status=status, reason=reason,
                                     stopped=True, returncode=process.returncode if process else None,
                                     last_progress=marker, occupied_seconds=occupied,
                                     occupied_deadline_seconds=DEADLINE,
                                     crossed_local_milestone=occupied > DEADLINE,
                                     complete_sha256=complete_hash, predictions_sha256=point_hash))
        print(f"{job['id']} {status} {occupied:.2f}s", flush=True)
    if status == "error":
        raise RuntimeError(f"Inspect and diagnose the initial failure at {target}")


def verify_pair(pair, attempt):
    if not all(receipt_status(job, attempt) == "completed" for job in pair):
        return
    records = [read(target_for(job, attempt) / "complete.json") for job in pair]
    for key in MATCHED_FIELDS:
        if records[0][key] != records[1][key]:
            raise ValueError(f"Paired {key} differs for {records[0]['sequence']} {records[0]['steps']}")


def verify_strict(job):
    common = dict(job, execution_profile="common_retained_taps")
    if not all(receipt_status(candidate) == "completed" for candidate in (common, job)):
        return
    common_record, strict_record = [read(target_for(candidate, "attempt01") / "complete.json")
                                    for candidate in (common, job)]
    for key in MATCHED_FIELDS:
        if common_record[key] != strict_record[key]:
            raise ValueError(f"Strict control {key} differs for {job['sequence']}")


def queue(args):
    import fcntl

    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / ".gpu-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        packets = pin_run(args.checkpoint, args.run_id)
        attempt = "attempt02" if args.stage == "retry" else "attempt01"
        for pair in pairs(args.stage):
            if args.stage == "retry":
                statuses = [receipt_status(job) for job in pair]
                if None in statuses or all(status == "completed" for status in statuses):
                    continue
                pair = pair[::-1]
            for job in pair:
                if time.time() + CASE_LIMIT >= args.deadline_epoch or (REPORT / "PAUSE").exists():
                    return
                launch(job, packets[job["sequence"]], attempt, args)
            if len(pair) == 2:
                verify_pair(pair, attempt)
            else:
                verify_strict(pair[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-id", default=os.environ.get("RUNPOD_POD_ID"))
    parser.add_argument("--deadline-epoch", type=float, required=True)
    parser.add_argument("--stage", choices=("pilot", "remaining", "strict", "retry"), required=True)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    if not args.run_id:
        parser.error("Provide --run-id when RUNPOD_POD_ID is unavailable")
    queue(args)


if __name__ == "__main__":
    main()
