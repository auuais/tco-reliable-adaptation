"""Run isolated A40 jobs and collect verified attempts over SSH."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time

from stage_tco_six120_a40 import digest, read, write

ATTEMPT = re.compile(r"^([a-zA-Z0-9_.-]+)/(01|02)$")
PROGRESS = re.compile(rb"TCO_PROGRESS adam (\d+)")
ARCHIVE_CAP = 2 * 2**30


def atomic(path, data):
    partial = path.with_suffix(path.suffix + ".part")
    write(partial, data)
    partial.replace(path)


def finish_attempt(directory, job, started, status, returncode=None):
    artifact = directory / "prediction.npz"
    worker = directory / "complete.json"
    log = directory / "worker.log"
    progress = PROGRESS.findall(log.read_bytes()) if log.exists() else []
    prediction_sha256 = digest(artifact) if artifact.is_file() else None
    if status == "completed":
        try:
            receipt = read(worker)
            if (prediction_sha256 is None or receipt["predictions_sha256"] != prediction_sha256
                    or receipt["completed_adam_updates"] != job["steps"]):
                status = "failed_validation"
        except (OSError, ValueError, KeyError):
            status = "failed_validation"
    atomic(directory / "attempt.json", {
        **job, "status": status, "attempt": int(directory.name), "started_epoch": started,
        "finished_epoch": time.time(), "occupied_seconds": time.time() - started,
        "last_completed_adam_update": int(progress[-1]) if progress else 0,
        "returncode": returncode, "predictions_sha256": prediction_sha256,
    })


def export(root, directory):
    key = f"{directory.parent.name}/{directory.name}"
    archive = root / "outbox" / (key.replace("/", "~") + ".tar")
    seal = archive.with_suffix(".json")
    if seal.exists() or (directory / "download_verified.json").exists():
        return
    partial = archive.with_suffix(".tar.part")
    with tarfile.open(partial, "w") as bundle:
        for path in sorted(directory.iterdir()):
            if path.is_file() and not path.name.endswith(".part"):
                bundle.add(path, arcname=path.name)
    partial.replace(archive)
    atomic(seal, {"key": key, "bytes": archive.stat().st_size, "sha256": digest(archive)})


def execute(root, checkpoint, phase, deadline, timeout, worker, limit):
    import fcntl

    manifest = read(root / "manifest.json")
    outbox = root / "outbox"
    jobs = root / "jobs"
    outbox.mkdir(exist_ok=True)
    jobs.mkdir(exist_ok=True)
    with (root / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launched = 0
        terminal = 0
        status_path = root / f"queue-{phase}.json"

        def checkpoint_status(state, job=None):
            atomic(status_path, {"state": state, "terminal_jobs": terminal, "launched_here": launched,
                                 "last_job": None if job is None else job["job_id"],
                                 "seconds_left": deadline - time.time(), "updated_epoch": time.time()})

        checkpoint_status("running")
        sequence = sorted(manifest["jobs"], key=lambda job: job["cohort"] != "primary")
        for job in sequence:
            chosen = {"pilot": job["pilot"] and job["cohort"] == "primary",
                      "main": not job["pilot"], "controls": job["cohort"] != "primary",
                      "remaining": not job["pilot"] or job["cohort"] != "primary"}
            if not chosen[phase]:
                continue
            previous = None
            for attempt in (1, 2):
                directory = jobs / job["job_id"] / f"{attempt:02d}"
                if directory.is_dir():
                    if not (directory / "attempt.json").exists():
                        spec = directory / "job.json"
                        started = spec.stat().st_mtime if spec.exists() else directory.stat().st_mtime
                        if not spec.exists():
                            write(spec, job)
                        status = "completed" if (directory / "complete.json").exists() else "interrupted"
                        finish_attempt(directory, job, started, status)
                    previous = read(directory / "attempt.json")
                    export(root, directory)
                    if previous["status"] == "completed":
                        break
                    continue
                if attempt == 2 and previous is None:
                    break
                while sum(path.stat().st_size for path in outbox.glob("*.tar")) >= ARCHIVE_CAP:
                    if (root / "stop-dispatch").exists():
                        checkpoint_status("stopped", job)
                        return
                    if time.time() + timeout >= deadline:
                        checkpoint_status("deadline", job)
                        return
                    checkpoint_status("waiting_for_transfer", job)
                    time.sleep(5)
                if (root / "stop-dispatch").exists():
                    checkpoint_status("stopped", job)
                    return
                if time.time() + timeout >= deadline:
                    checkpoint_status("deadline", job)
                    return
                if limit is not None and launched >= limit:
                    checkpoint_status("limit", job)
                    return
                launched += 1
                packet = root / "inputs" / f"{job['slug']}.npz"
                if not packet.is_file() or digest(packet) != job["input_file_sha256"]:
                    raise ValueError(f"Bad input packet {packet}")
                directory.mkdir(parents=True)
                write(directory / "job.json", job)
                checkpoint_status("running_worker", job)
                print(f"START {job['job_id']} {attempt}", flush=True)
                started = time.time()
                code = None
                with (directory / "worker.log").open("wb") as log:
                    try:
                        result = subprocess.run(
                            [sys.executable, "-u", str(worker), str(directory / "job.json"), str(packet),
                             "--checkpoint", str(checkpoint)], timeout=timeout, stdout=log, stderr=subprocess.STDOUT,
                        )
                        code = result.returncode
                        status = "completed" if code == 0 else "execution_failed"
                    except subprocess.TimeoutExpired:
                        status = "timeout"
                finish_attempt(directory, job, started, status, code)
                export(root, directory)
                previous = read(directory / "attempt.json")
                print(f"FINISH {job['job_id']} {attempt} {previous['status']} "
                      f"{previous['occupied_seconds']:.2f}s", flush=True)
                if previous["status"] == "completed":
                    break
            terminal += 1
            checkpoint_status("running", job)
        checkpoint_status("completed")


def collect(args):
    local = args.root
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-p", str(args.port)]
    scp = ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-P", str(args.port)]
    if args.identity is not None:
        ssh += ["-i", str(args.identity)]
        scp += ["-i", str(args.identity)]
    if args.known_hosts is not None:
        opts = ["-o", f"UserKnownHostsFile={args.known_hosts}", "-o", "StrictHostKeyChecking=yes"]
        ssh += opts
        scp += opts
    incoming = local / ".incoming"
    incoming.mkdir(exist_ok=True)
    remote = args.remote_root + "/outbox"
    host = args.host
    while True:
        try:
            listed = subprocess.check_output(
                ssh + [host, f'for p in {remote}/*.json; do test ! -f "$p" || cat "$p"; done'],
                text=True, timeout=30,
            )
            decoder = json.JSONDecoder()
            while listed.strip():
                seal, end = decoder.raw_decode(listed.lstrip())
                listed = listed.lstrip()[end:]
                key = seal["key"]
                if ATTEMPT.fullmatch(key) is None:
                    raise ValueError(key)
                name = key.replace("/", "~")
                dest = local / "jobs" / key
                if not dest.is_dir():
                    archive = incoming / f"{name}.tar"
                    ticking = time.monotonic()
                    subprocess.run(scp + [f"{host}:{remote}/{name}.tar", str(archive)], check=True, timeout=150)
                    if archive.stat().st_size != seal["bytes"] or digest(archive) != seal["sha256"]:
                        raise IOError(f"Archive checksum mismatch for {key}")
                    partial = incoming / name
                    partial.mkdir(exist_ok=True)
                    with tarfile.open(archive) as bundle:
                        for member in bundle:
                            if not member.isfile() or Path(member.name).name != member.name:
                                raise ValueError(f"Invalid archive member {member.name}")
                            with bundle.extractfile(member) as source, (partial / member.name).open("wb") as target:
                                shutil.copyfileobj(source, target)
                    attempt = read(partial / "attempt.json")
                    artifact = partial / "prediction.npz"
                    if artifact.exists() and digest(artifact) != attempt["predictions_sha256"]:
                        raise IOError(f"Prediction checksum mismatch for {key}")
                    atomic(partial / "transfer.json", {
                        **seal, "download_verify_seconds": time.monotonic() - ticking,
                        "received_epoch": time.time(),
                    })
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    partial.replace(dest)
                    archive.unlink()
                    print(f"VERIFIED {key} {seal['bytes']} bytes", flush=True)
                if read(dest / "transfer.json")["sha256"] != seal["sha256"]:
                    raise ValueError(f"Different archive already collected for {key}")
                subprocess.run(ssh + [host, f"/opt/conda/bin/python {args.remote_root}/repo/scripts/run_tco_six120_a40_queue.py ack {args.remote_root} {key} {seal['sha256']}"], check=True, timeout=30)
        except (subprocess.SubprocessError, OSError) as error:
            print(f"Collection retry: {error}", flush=True)
            if args.once:
                raise
        if args.once:
            return
        time.sleep(8)


def acknowledge(root, key, checksum):
    if ATTEMPT.fullmatch(key) is None:
        raise ValueError(key)
    directory = root / "jobs" / key
    archive = root / "outbox" / (key.replace("/", "~") + ".tar")
    seal = archive.with_suffix(".json")
    ack = directory / "download_verified.json"
    if not ack.exists():
        record = read(seal)
        if record["sha256"] != checksum:
            raise ValueError(f"Wrong acknowledgement for {key}")
        atomic(ack, record)
    seal.unlink(missing_ok=True)
    archive.unlink(missing_ok=True)
    (directory / "prediction.npz").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    run = sub.add_parser("run")
    run.add_argument("root", type=Path)
    run.add_argument("checkpoint", type=Path)
    run.add_argument("phase", choices=("pilot", "main", "controls", "remaining"))
    run.add_argument("deadline", type=float)
    run.add_argument("--limit", type=int)
    run.add_argument("--timeout", type=int, default=210)
    run.add_argument("--worker", type=Path, default=Path(__file__).with_name("run_tco_six120_a40_model.py"))
    pull = sub.add_parser("collect")
    pull.add_argument("root", type=Path)
    pull.add_argument("host")
    pull.add_argument("port", type=int)
    pull.add_argument("--remote-root", default="/workspace/tco-six120")
    pull.add_argument("--identity", type=Path)
    pull.add_argument("--known-hosts", type=Path)
    pull.add_argument("--once", action="store_true")
    ack = sub.add_parser("ack")
    ack.add_argument("root", type=Path)
    ack.add_argument("key")
    ack.add_argument("checksum")
    args = parser.parse_args()
    if args.command == "run":
        execute(args.root.resolve(), args.checkpoint.resolve(), args.phase,
                args.deadline, args.timeout, args.worker.resolve(), args.limit)
    elif args.command == "collect":
        collect(args)
    else:
        acknowledge(args.root, args.key, args.checksum)
