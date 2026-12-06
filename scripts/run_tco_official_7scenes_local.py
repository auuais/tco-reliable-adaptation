"""Schedule the two official panels on the local RTX 3080, one case at a time."""
import argparse
from itertools import batched
from pathlib import Path
import subprocess
import time
import uuid

from run_profiled_d0 import read, sha, write_new
from run_profiled_d0_local import DOCKER, docker_json
from run_profiled_d1_local import host_lock
from tco_one_percent_protocol import ALLOCATOR, ROOT


STUDY = "tco_official_7scenes_v1"
REPORT = ROOT / "reports" / STUDY
PACKETS = ROOT / "data/official_7scenes_v1/model"
MAP = ROOT / "manifests/sevenscenes_full_kf200.json"
UPSTREAM = ROOT / "third_party/TCO"
CHECKPOINTS = Path("E:/ResearchData/TCO/checkpoints")
IMAGE = "sha256:541dd1e09a32b8da7851929e73810882415aa30967b0ae2acd5473c9cf5ec3f1"
REVISION = "65387333877723cf99086f7f29089379dd50c59a"
CHECKPOINT_SHA = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
DEADLINE = 210


def jobs():
    selections = read(MAP)
    upstream = read(UPSTREAM / "datasets/seq-id-maps/7scenes_mv-recon_seq-id-map-kf200.json")
    if selections != upstream or len(selections) != 18:
        raise ValueError("Official and local sequence manifests diverge")
    for steps in (10, 40):
        for index, (sequence, frames) in enumerate(upstream.items(), 1):
            arms = (f"TCO{steps}", f"PackedStorage{steps}")
            if (index + (steps == 40)) % 2 == 0:
                arms = arms[::-1]
            for arm in arms:
                yield dict(id=f"{sequence.replace('/', '-')}-{arm}", sequence=sequence,
                           sequence_index=index, frames=frames, steps=steps, seed=42, arm=arm,
                           execution_profile="common_retained_taps")


def case(job):
    return REPORT / "cases" / str(job["steps"]) / job["sequence"] / job["arm"]


def container_path(path):
    return "/workspace/" + path.relative_to(ROOT).as_posix()


def check_device():
    running = subprocess.check_output(DOCKER + ["ps", "-q"], text=True, timeout=15).splitlines()
    if running and any(item["HostConfig"].get("DeviceRequests") for item in docker_json(["inspect", *running])):
        raise RuntimeError("A running container owns the local GPU")


def preflight():
    if docker_json(["image", "inspect", IMAGE])[0]["Id"] != IMAGE:
        raise ValueError("Pinned local image unavailable")
    revision = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("Upstream TCO commit differs")
    patch = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "diff", "--name-only", "HEAD"], text=True).splitlines()
    if patch != ["utils/interfaces.py"]:
        raise ValueError("Unexpected tracked changes in the upstream checkout")
    checkpoint = CHECKPOINTS / "VGGT-1B/model.safetensors"
    if sha(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("The checkpoint bytes differ from the pin")
    files = [
        MAP, UPSTREAM / "utils/interfaces.py", UPSTREAM / "tco_vggt_lora.py", UPSTREAM / "peft/lora.py",
        ROOT / "configs/7scenes_baseline.yaml", ROOT / "scripts/tco_frontier_depth_storage.py",
        ROOT / "scripts/tco_frontier_projection.py", ROOT / "scripts/run_tco_official_7scenes_model.py",
        ROOT / "scripts/tco_frozen_prefix.py",
        Path(__file__).resolve(),
    ]
    pin = dict(upstream_commit=revision, image=IMAGE, checkpoint_sha256=CHECKPOINT_SHA,
               strict_native_pilot_registration_sha256=sha(REPORT / "native_probe/gpu_registration.json"),
               files={path.relative_to(ROOT).as_posix(): sha(path) for path in files})
    manifest = REPORT / "gpu_registration.json"
    if manifest.exists():
        if read(manifest) != dict(pin, jobs=list(jobs()), occupied_deadline_seconds=DEADLINE):
            raise ValueError("Existing GPU registration differs")
    else:
        write_new(manifest, dict(pin, jobs=list(jobs()), occupied_deadline_seconds=DEADLINE))


def launch(job, packet, target):
    check_device()
    target.mkdir(parents=True, exist_ok=False)
    job = dict(job, input_file_sha256=sha(packet))
    spec = target / "job.json"
    write_new(spec, job)
    name = f"tco-official-{job['id'].lower()}-{uuid.uuid4().hex[:8]}"
    command = DOCKER + [
        "create", "--name", name, "--pull", "never", "--network", "none", "--gpus", "all",
        "--shm-size", "8g", "--workdir", "/workspace",
        "--mount", f"type=bind,source={ROOT.as_posix()},target=/workspace,readonly",
        "--mount", f"type=bind,source={target.as_posix()},target={container_path(target)}",
        "--mount", f"type=bind,source={CHECKPOINTS.as_posix()},target=/data/checkpoints,readonly",
        "--mount", "type=volume,source=tco-torch-extensions,target=/root/.cache/torch_extensions",
        "--env", "OMP_NUM_THREADS=4", "--env", "MKL_NUM_THREADS=4", "--env", "OPENBLAS_NUM_THREADS=4",
        "--env", "HF_HUB_OFFLINE=1", "--env", f"PYTORCH_CUDA_ALLOC_CONF={ALLOCATOR}",
        IMAGE, "python", "-Bu", "scripts/run_tco_official_7scenes_model.py", container_path(spec), container_path(packet),
    ]
    write_new(target / "launch.json", dict(name=name, command=command, occupied_deadline_seconds=DEADLINE))
    print("Starting", job["id"], target.name, flush=True)
    status, returncode, error = "error", None, None
    started = time.monotonic()
    try:
        subprocess.run(command, timeout=20, check=True, stdout=subprocess.DEVNULL)
        with (target / "stdout.log").open("xb") as stream:
            returncode = subprocess.run(
                DOCKER + ["start", "--attach", name], stdout=stream, stderr=subprocess.STDOUT,
                timeout=max(.01, DEADLINE - 8 - (time.monotonic() - started))).returncode
        if returncode == 0 and (target / "complete.json").exists():
            status = "completed"
        elif (target / "failed.json").exists():
            failure = read(target / "failed.json")
            status = "oom" if failure["type"] == "OutOfMemoryError" else "error"
    except subprocess.TimeoutExpired as exc:
        status, error = "timeout", str(exc)
    except (OSError, subprocess.SubprocessError) as exc:
        error = str(exc)
    finally:
        try:
            cleanup = subprocess.run(DOCKER + ["rm", "-f", name], capture_output=True, text=True, timeout=8)
            stopped = cleanup.returncode == 0 or "No such container" in cleanup.stderr
        except subprocess.SubprocessError as exc:
            stopped, error = False, str(exc)
        occupied = time.monotonic() - started
        if status == "completed" and occupied > DEADLINE:
            status = "late"
        write_new(target / "terminal.json", dict(
            id=job["id"], status=status, returncode=returncode, stopped=stopped, error=error,
            occupied_seconds=occupied, occupied_deadline_seconds=DEADLINE, rental_compute_usd=0,
            complete_sha256=sha(target / "complete.json") if status == "completed" else None))
    print(job["id"], status, round(occupied, 2), "seconds", flush=True)
    if not stopped or status == "error":
        raise RuntimeError(f"Inspect {target} before continuing")


def verify_pair(pair, attempt):
    terminals = [case(job) / attempt / "terminal.json" for job in pair]
    if not all(path.exists() for path in terminals):
        return
    if not all(read(path)["status"] == "completed" for path in terminals):
        return
    first, second = [read(path.with_name("complete.json")) for path in terminals]
    for key in ("lora_initial_sha256", "lora_rng_sha256", "view_permutations", "configuration",
                "input_file_sha256", "raster_shape", "pointcloud_shape"):
        if first[key] != second[key]:
            raise ValueError(f"Paired {key} differs for {first['sequence']} {first['steps']}")


def queue(limit):
    with host_lock():
        preflight()
        panels = list(batched(jobs(), 2))
        for attempt in ("attempt01", "attempt02"):
            for pair in panels:
                if attempt == "attempt02":
                    first_pass = [read(case(job) / "attempt01/terminal.json")["status"] for job in pair]
                    if "timeout" not in first_pass:
                        continue
                    pair = pair[::-1]
                for job in pair:
                    target = case(job) / attempt
                    terminal = target / "terminal.json"
                    if terminal.exists():
                        result = read(terminal)
                        if not result["stopped"] or result["status"] == "error":
                            raise RuntimeError(f"Inspect previous failed launch in {target}")
                        continue
                    if target.exists():
                        raise RuntimeError(f"Unresolved launch in {target}")
                    if limit == 0 or (REPORT / "PAUSE").exists():
                        return
                    packet = PACKETS / (job["sequence"] + ".npz")
                    while not packet.is_file():
                        if (REPORT / "PAUSE").exists():
                            return
                        time.sleep(5)
                    launch(job, packet, target)
                    limit -= 1
                verify_pair(pair, attempt)
            if limit == 0:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=144)
    args = parser.parse_args()
    queue(args.limit)
