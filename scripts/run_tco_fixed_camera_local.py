"""Launch a stage of the fixed-camera study on the local RTX 3080."""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import time

from lock_tco_fixed_camera import FRESH_PREP, MANIFEST, PREP, PRIVATE, PUBLIC, STUDY
from run_profiled_d0_local import DOCKER, docker_json, ensure_stopped
from run_profiled_d1_local import host_lock
from run_tco_courtyard_camera_local import check_device_available
from run_tco_final_ln_local import classify, device, docker_base, mount, utc
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha

WORKER = ROOT / "scripts/run_tco_fixed_camera.py"
VJP_MANIFEST = MANIFEST.with_name(MANIFEST.stem + "_vjp.json")
WEIGHTS = PREP.parents[1] / "checkpoints/VGGT-1B"
ARCHIVE = PUBLIC / "archive_verification.json"
PAUSE = PRIVATE / "PAUSE"


def checkout(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, timeout=30).strip()


def verify_runtime(registration):
    settings = registration["runtime"]
    upstream = ROOT / "third_party/TCO"
    runtime = dict(
        docker_image=docker_json(["image", "inspect", IMAGE])[0]["Id"],
        upstream_commit=checkout("-C", str(upstream), "rev-parse", "HEAD"),
        upstream_modified_files={name: sha(upstream / name) for name in
                                 checkout("-C", str(upstream), "diff", "--name-only").splitlines()},
        checkpoint_sha256=sha(WEIGHTS / "model.safetensors"),
        device=device(),
        registration_sha256=sha(MANIFEST),
        rental_compute_usd=0,
    )
    for key in ("docker_image", "upstream_commit", "upstream_modified_files", "checkpoint_sha256"):
        if runtime[key] != settings[key]:
            raise ValueError(f"Runtime {key} differs from registered settings")
    for source, expected in registration["pins"].items():
        if sha(ROOT / source) != expected:
            raise ValueError(f"Research dependency changed: {source}")
    return runtime


def attempts(job):
    return sorted((PRIVATE / "cases" / job["id"]).glob("attempt[0-9][0-9]"))


def terminal_rows(job):
    rows = []
    for path in attempts(job):
        terminal = path / "terminal.json"
        if not terminal.exists():
            raise RuntimeError(f"Recover the interrupted owned container/attempt before resuming: {path}")
        record = read(terminal)
        if record["id"] != job["id"] or read(path / "job.json") != job or not record["stopped"]:
            raise ValueError(f"Bad attempt receipt: {path}")
        if record["status"] == "completed" and sha(path / "model/complete.json") != record["complete_sha256"]:
            raise ValueError(f"Completed receipt changed: {path}")
        rows.append((path, record))
    return rows


def launch(job, registration):
    identifier = job["id"]
    if any(re.fullmatch(r"[A-Za-z0-9_-]+", name) is None for name in (identifier, job["slug"])):
        raise ValueError("Invalid job or room identifier")
    policy = registration["evaluation"]
    previous = terminal_rows(job)
    if previous:
        last = previous[-1][1]["status"]
        if last not in policy["retry_statuses"] or len(previous) >= policy["max_attempts"]:
            return last
    check_device_available()
    prepared = FRESH_PREP if job["batch"] == "fresh" else PREP
    packet = prepared / "model" / f'{job["slug"]}.npz'
    if sha(packet) != job["input_file_sha256"]:
        raise ValueError(f"Isolated model packet differs from the registration: {identifier}")

    number = len(previous) + 1
    attempt = PRIVATE / "cases" / identifier / f"attempt{number:02d}"
    attempt.mkdir(parents=True, exist_ok=False)
    seal(attempt / "job.json", job)
    name = f'tco-fixed-{identifier.lower().replace("_", "-")}-{number}'
    argv = docker_base(name, True)
    argv[argv.index("--label") + 1] = f"tco.study={STUDY}"
    argv += mount(WEIGHTS, "/data/checkpoints/VGGT-1B")
    argv += mount(packet, "/inputs/room.npz") + mount(attempt, "/case", True)
    extra = []
    if job.get("gradient_fixture_mode") == "replay":
        capture, = [j for j in registration["jobs"] if j.get("gradient_fixture_mode") == "capture"]
        source_attempt, complete = terminal_rows(capture)[-1]
        source_model = source_attempt / "model"
        derivative = source_model / "renderer_signed_gradients.npz"
        if complete["status"] != "completed" or sha(derivative) != read(
                source_model / "complete.json")["renderer_signed_gradients_sha256"]:
            raise ValueError("Shared signed VJPs differ from the frozen capture")
        argv += mount(derivative, "/inputs/renderer_gradients.npz")
        extra = ["--gradient-fixture", "/inputs/renderer_gradients.npz"]
    argv += [IMAGE, "python", "-B", "-u", f"scripts/{WORKER.name}", "--job", "/case/job.json",
             "--inputs", "/inputs/room.npz", "--out", "/case/model", *extra]
    deadline = policy["watchdog_seconds"]
    seal(attempt / "start.json", dict(id=identifier, name=name, utc=utc(), image=IMAGE, device=device(),
                                     git=checkout("rev-parse", "HEAD"), registration_sha256=sha(MANIFEST),
                                     worker_sha256=sha(WORKER), timeout_seconds=deadline, rental_compute_usd=0))
    cid, code, error = None, None, None
    status = "provisioning"
    started = time.monotonic()
    print(utc(), "START", identifier, number, flush=True)
    try:
        cid = subprocess.check_output(argv, text=True, timeout=60).strip()
        info, = docker_json(["inspect", cid])
        config = info["HostConfig"]
        if (info["Config"]["Labels"].get("tco.study") != STUDY or info["Image"] != IMAGE
                or config["NetworkMode"] != "none" or not config.get("DeviceRequests")
                or any(m["RW"] and m["Destination"] not in ("/case", "/root/.cache/torch_extensions")
                       for m in info["Mounts"])):
            raise RuntimeError("Wrong device, image, or model mounts")
        seal(attempt / "container.json", dict(id=cid, name=name))
        with (attempt / "stdout.log").open("xb") as log:
            code = subprocess.run(DOCKER + ["start", "--attach", cid], stdout=log, stderr=subprocess.STDOUT,
                                  timeout=deadline).returncode
        status = classify(attempt / "stdout.log", code, attempt / "model")
    except subprocess.TimeoutExpired as exc:
        status, error = ("timeout" if cid else "provisioning"), str(exc)
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as exc:
        error = repr(exc)
    finally:
        if cid is None:
            # A create timeout can occur after Docker has already accepted the request.
            try:
                candidate, = docker_json(["inspect", name])
            except subprocess.CalledProcessError:
                candidate = None
            if candidate and candidate["Config"]["Labels"].get("tco.study") == STUDY:
                cid = candidate["Id"]
        if cid:
            stopped, issues = ensure_stopped(cid)
            if not stopped or stopped["State"]["Running"]:
                raise RuntimeError(f"Owned worker could not be stopped: {issues}")
        result = attempt / "model" / "complete.json"
        seal(attempt / "terminal.json", dict(id=identifier, status=status, error=error, attempt=number, utc=utc(),
             complete_sha256=sha(result) if result.is_file() else None, exit_code=code, stopped=True,
             wall_seconds=time.monotonic() - started, rental_compute_usd=0))
        if cid:
            subprocess.run(DOCKER + ["rm", cid], check=True, timeout=25, capture_output=True)
        print(utc(), status, identifier, flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=("engineering", "vjp", "pilot", "matrix", "mechanism", "fresh"))
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--status", action="store_true")
    options = parser.parse_args()
    reg = read(MANIFEST)
    if options.batch == "vjp":
        committed(VJP_MANIFEST)
        supplemental = read(VJP_MANIFEST)
        original = PUBLIC / "gpu_qualification_real_initial.json"
        if (supplemental["registration_sha256"] != sha(MANIFEST)
                or supplemental["initial_qualification_sha256"] != sha(original) or read(original)["passed"]):
            raise ValueError("Signed-VJP recovery differs from its registered failure evidence")
        reg["jobs"] = supplemental["jobs"]
    if options.batch == "fresh":
        fresh = MANIFEST.with_name(MANIFEST.stem + "_fresh.json")
        committed(fresh)
        fresh_reg = read(fresh)
        if fresh_reg["registration_sha256"] != sha(MANIFEST):
            raise ValueError("Fresh cohort has a different registration")
        reg["jobs"] = fresh_reg["jobs"]
    jobs = [job for job in reg["jobs"] if job["batch"] == options.batch]
    if options.only:
        jobs = [job for job in jobs if job["id"] in options.only]
        if set(options.only) != {job["id"] for job in jobs}:
            raise ValueError("Requested case is outside the selected batch")
    if options.status:
        counts = Counter()
        for job in jobs:
            existing = attempts(job)
            if existing and not (existing[-1] / "terminal.json").is_file():
                counts["unsealed_attempt"] += 1
                continue
            rows = terminal_rows(job)
            counts[rows[-1][1]["status"] if rows else "pending"] += 1
        print(dict(counts))
        return

    committed(MANIFEST, WORKER, Path(__file__), ROOT / "scripts/tco_fixed_camera_policy.py",
              ROOT / "scripts/tco_fixed_camera_vjp.py",
              *[ROOT / p for p in reg["pins"]])
    if not ARCHIVE.is_file() or read(ARCHIVE)["registration_sha256"] != sha(MANIFEST):
        raise ValueError("Finish the registered archive replay before starting the GPU")
    engineering = options.batch in ("engineering", "vjp")
    if not engineering:
        qualification = read(PUBLIC / "gpu_qualification.json")
        if not qualification["passed"] or qualification["worker_sha256"] != sha(WORKER):
            raise ValueError("Qualify the current worker before the clean run")
    with host_lock():
        verify_runtime(reg)
        for job in jobs:
            if PAUSE.exists():
                print(f"Paused at a case boundary via {PAUSE}", flush=True)
                break
            status = launch(job, reg)
            if status in reg["evaluation"]["retry_statuses"] and not PAUSE.exists():
                status = launch(job, reg)
            if status == "provisioning" or engineering and status != "completed":
                raise RuntimeError(f"Inspect {job['id']}: {status}")


if __name__ == "__main__":
    main()
