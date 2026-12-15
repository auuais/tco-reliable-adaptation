"""Resume the registered coordinate-invariance fits and independent CPU scoring."""

import argparse
from itertools import groupby
from pathlib import Path
import re
import subprocess
from time import monotonic, sleep
from uuid import uuid4

from run_profiled_d0_local import DOCKER, docker_json
from run_profiled_d1_local import host_lock
from run_tco_camera_reliability_policy_noise import checked_file, committed
from run_tco_courtyard_camera_local import check_device_available
from run_tco_final_ln_local import device, docker_base, mount, utc
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


STUDY = "tco_coordinate_invariance_v1"
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
PLAN = ROOT / "docs/TCO_COORDINATE_INVARIANCE.md"
ARCHIVE = ROOT / "results/tco_cross_view_depth_policy_v1"
PREP = Path("E:/ResearchData/TCO/preparation/tco_cross_view_depth_policy_v1")
FROZEN_HOME = Path("E:/ResearchData/TCO/runs/tco_cross_view_depth_policy_v1/models")
SCRATCH = FROZEN_HOME.parents[1] / STUDY
WEIGHTS = Path("E:/ResearchData/TCO/checkpoints/VGGT-1B")
WEIGHTS_SHA = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
WORKER = "scripts/run_tco_coordinate_model.py"
SCORER = "scripts/score_tco_coordinate.py"
MODEL_DEPENDENCIES = (WORKER, "scripts/tco_coordinate_pose.py", "scripts/run_tco_fixed_camera.py",
                      "scripts/tco_two_track_hybrid.py", "scripts/tco_frozen_prefix.py",
                      "scripts/run_tco_final_ln_model.py", "configs/7scenes_baseline.yaml")
SHUTDOWN_RESERVE = 15
CAP_MIB = 8960
ATTEMPT_SECONDS = 210
DEADLINE_MILESTONES = (ATTEMPT_SECONDS, 1200, 1800)


def registration():
    for path in (PLAN, MANIFEST, ARCHIVE / "resources.json"):
        committed(path)
    plan = read(MANIFEST)
    source = ROOT / plan["source_packets"]
    checked_file(source, plan["source_packets_sha256"])
    rows = {row["slug"]: row for row in read(source)["rooms"]}
    rows = {slug: rows[slug] for slug in plan["model_sites"]}
    jobs = []
    for seed in plan["seeds"]:
        blocks = [(frame, delta, False) for frame, delta in zip(plan["model_frames"], (0, 1), strict=True)]
        if seed == plan["repeat"]["seed"]:
            blocks.append((plan["repeat"]["frame"], 0, True))
        for slug, row in rows.items():
            for frame, delta, duplicate in blocks:
                for arm in plan["arms"]:
                    origin = "plus1" if delta else "original"
                    identifier = f"{slug}_{seed}_{origin}_{arm}" + ("_repeat" if duplicate else "")
                    if not re.fullmatch(r"[a-z0-9_-]+", identifier):
                        raise ValueError(f"Invalid job identifier {identifier}")
                    task = {key: row[key] for key in (
                        "slug", "room", "dataset", "frames", "raster", "input_sha256", "input_file_sha256",
                    )}
                    jobs.append(dict(task, id=identifier, arm=arm, seed=seed, duplicate=duplicate,
                                     origin=origin, origin_m=[delta] * 3, model_frame=frame,
                                     translation_offset_m=float(delta), rank=plan["lora_rank"],
                                     steps=plan["updates"]))
    if (len(jobs) != plan["primary_fits"] + plan["repeat"]["fits"]
            or sum(job["duplicate"] for job in jobs) != plan["repeat"]["fits"]
            or plan["image"] != IMAGE or plan["model_allocator_cap_mib"] != CAP_MIB
            or plan["first_attempt_seconds"] != ATTEMPT_SECONDS):
        raise ValueError("Invalid coordinate-study registration")
    return plan, rows, jobs


def frozen_record(row):
    slug = row["slug"]
    cell = ARCHIVE / "cells" / f"{slug}.json"
    resources = read(ARCHIVE / "resources.json")
    resource = next(item for item in resources["attempts"]
                    if item["site"] == slug and item["method"] == "FrozenVGGT" and item["admitted"])
    checked_file(cell, resources["evidence_sha256"]["records"][f"cells/{slug}.json"])
    record = read(cell)
    for key in ("input_sha256", "input_file_sha256", "reference_sha256", "reference_file_sha256"):
        if record[key] != row[key]:
            raise ValueError(f"Frozen score packet differs: {slug}/{key}")
    attempt = FROZEN_HOME / slug / "FrozenVGGT" / f"attempt_{resource['attempt']:03d}"
    terminal = attempt / "terminal.json"
    checked_file(terminal, resource["terminal_sha256"])
    model = attempt / "model"
    checked_file(model / "complete.json", read(terminal)["receipt_sha256"])
    checked_file(model / "complete.json", record["frozen"]["receipt_sha256"])
    receipt = read(model / "complete.json")
    if (receipt["input_file_sha256"] != row["input_file_sha256"]
            or receipt["predictions_sha256"] != record["frozen"]["prediction_sha256"]):
        raise ValueError(f"Frozen prediction differs: {slug}")
    return model, cell


def preflight(plan, rows, scratch):
    image, = docker_json(["image", "inspect", IMAGE])
    if image["Id"] != IMAGE:
        raise ValueError("Incorrect historical image")
    upstream = subprocess.check_output(["git", "-C", str(ROOT / "third_party/TCO"), "rev-parse", "HEAD"], text=True).strip()
    if upstream != plan["upstream"]:
        raise ValueError(f"Incorrect model checkout: {upstream}")
    sources = {}
    for slug, row in rows.items():
        for kind in ("model", "reference"):
            key = "input" if kind == "model" else "reference"
            checked_file(PREP / kind / f"{slug}.npz", row[f"{key}_file_sha256"])
        model, cell = frozen_record(row)
        receipt = read(model / "complete.json")
        checked_file(model / "prediction.npz", receipt["predictions_sha256"])
        checked_file(model / "readouts.npz", receipt["readouts_sha256"])
        sources[slug] = dict(input_file_sha256=row["input_file_sha256"],
                             reference_file_sha256=row["reference_file_sha256"],
                             frozen_score_sha256=sha(cell), frozen_receipt_sha256=sha(model / "complete.json"),
                             frozen_prediction_sha256=receipt["predictions_sha256"])
    checked_file(WEIGHTS / "model.safetensors", WEIGHTS_SHA)
    seal(scratch / "input_provenance.json", dict(image=IMAGE, upstream=upstream, sites=sources,
         manifest_sha256=sha(MANIFEST), plan_sha256=sha(PLAN), checkpoint_sha256=WEIGHTS_SHA,
         rental_compute_usd=0))
    print("Verified original model/reference bytes, four frozen archives, historical image and VGGT weights", flush=True)


def docker_run(name, gpu):
    command = docker_base(name, gpu=gpu)
    command[command.index("--label") + 1] = f"tco.study={STUDY}"
    return command


def remaining(deadline):
    return max(0.01, deadline - monotonic())


def remove_container(name, deadline):
    """Remove the uniquely named owned container and verify absence on the local engine."""
    result = subprocess.run(DOCKER + ["rm", "-f", name], capture_output=True, text=True,
                            timeout=remaining(deadline), check=False)
    return result.returncode == 0 or "no such container" in result.stderr.lower()


def readout_receipt(model, job):
    receipt = read(model / "complete.json")
    if (any(receipt.get(key) != value for key, value in job.items())
            or receipt["completed_adam_updates"] != job["steps"]
            or receipt["cap_mib"] != CAP_MIB
            or max(receipt["peak_allocated"], receipt["peak_reserved"]) > CAP_MIB * 1024**2):
        raise ValueError(f"Model completion differs from registration: {job['id']}")
    for filename, key in (("prediction.npz", "predictions_sha256"), ("readouts.npz", "readouts_sha256"),
                          ("lora_gradients.npz", "lora_gradients_sha256"),
                          ("pose_boundaries.npz", "pose_boundaries_sha256")):
        checked_file(model / filename, receipt[key])
    return receipt


def attempts(scratch, job):
    return sorted((scratch / "fits" / job["id"]).glob("attempt_[0-9][0-9][0-9]"))


def admitted(scratch, job):
    for attempt in attempts(scratch, job):
        terminal = attempt / "terminal.json"
        if terminal.is_file() and read(terminal)["status"] == "completed":
            model = attempt / "model"
            checked_file(model / "complete.json", read(terminal)["receipt_sha256"])
            return model
    return None


def recover_attempt(attempt):
    if (attempt / "terminal.json").is_file():
        return
    start = attempt / "start.json"
    name = read(start)["container"] if start.is_file() else None
    if name and not remove_container(name, monotonic() + SHUTDOWN_RESERVE):
        raise RuntimeError(f"Unverified shutdown of previous container {name}")
    log = attempt / "docker.log"
    seal(attempt / "terminal.json", dict(status="interrupted", finished_at_utc=utc(), stopped=True,
         log_sha256=sha(log) if log.is_file() else None, receipt_sha256=None))


def monitor(command, log, attempt, begin, deadline, milestones=()):
    last, update = None, None
    crossed = set()
    with log.open("xb") as stream, subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                                   cwd=ROOT) as process:
        try:
            while True:
                try:
                    code = process.wait(timeout=min(5, remaining(deadline)))
                except subprocess.TimeoutExpired:
                    code = None
                output = log.read_text(errors="replace")
                logged = re.findall(r"^\s*(\d+)\s*\|", output, re.MULTILINE)
                step = int(logged[-1]) if logged else None
                if step is not None and step != last:
                    seal(attempt / f"progress_step_{step:02d}.json",
                         dict(step_loss_logged=step, elapsed_seconds=monotonic() - begin, utc=utc()))
                    last = step
                updates = re.findall(r"^TCO_ADAM_UPDATE (\d+) (\d+) (\d+)$", output, re.MULTILINE)
                if updates:
                    number, allocated, reserved = map(int, updates[-1])
                    if update is None or update["adam_update"] != number:
                        update = dict(adam_update=number, peak_allocated=allocated, peak_reserved=reserved,
                                      elapsed_seconds=monotonic() - begin, utc=utc())
                        seal(attempt / f"progress_adam_{number:02d}.json", update)
                elapsed = monotonic() - begin
                for limit in milestones:
                    if elapsed >= limit and limit not in crossed:
                        seal(attempt / f"elapsed_{limit:04d}s.json", dict(elapsed_seconds=elapsed, utc=utc(),
                             prior_ceiling_seconds=limit, last_logged_loss_step=last, adam_progress=update))
                        crossed.add(limit)
                if code is not None:
                    return code, last, update
                if monotonic() >= deadline:
                    return None, last, update
        finally:
            if process.poll() is None:
                process.kill()


def fit(scratch, job, timeout, reason):
    if admitted(scratch, job):
        return True
    previous = attempts(scratch, job)
    if previous and not reason:
        return False
    if previous:
        previous_terminal = read(previous[-1] / "terminal.json")
        if previous_terminal["status"] not in ("timeout", "interrupted", "provisioning", "oom", "error"):
            raise ValueError(f"Unexpected previous status for {job['id']}: {previous_terminal}")
    else:
        timeout = ATTEMPT_SECONDS
    attempt = scratch / "fits" / job["id"] / f"attempt_{len(previous) + 1:03d}"
    packet = PREP / "model" / f"{job['slug']}.npz"
    checked_file(packet, job["input_file_sha256"])
    check_device_available()
    telemetry = device()
    attempt.mkdir(parents=True, exist_ok=False)
    seal(attempt / "job.json", job)
    name = "tco-coordinate-" + uuid4().hex
    command = docker_run(name, gpu=True)
    command[command.index("create")] = "run"
    command += mount(WEIGHTS, "/data/checkpoints/VGGT-1B")
    command += mount(packet, "/inputs/room.npz") + mount(attempt, "/case", writable=True)
    command += [IMAGE, "python", "-B", "-u", WORKER, "--job", "/case/job.json",
                "--inputs", "/inputs/room.npz", "--out", "/case/model"]
    seal(attempt / "start.json", dict(container=name, job_sha256=sha(attempt / "job.json"),
         manifest_sha256=sha(MANIFEST), source_sha256=sha(ROOT / WORKER), image=IMAGE,
         source_files={relative: sha(ROOT / relative) for relative in MODEL_DEPENDENCIES},
         command=command, gpu_telemetry=telemetry, started_at_utc=utc(), timeout_seconds=timeout,
         shutdown_reserve_seconds=SHUTDOWN_RESERVE, retry_reason=reason if previous else None,
         tracked_elapsed_milestones_seconds=[limit for limit in DEADLINE_MILESTONES if limit < timeout],
         previous_terminal_sha256=sha(previous[-1] / "terminal.json") if previous else None,
         rental_compute_usd=0))
    print(utc(), "START", job["id"], attempt.name, f"{timeout}s", telemetry, flush=True)
    log = attempt / "docker.log"
    begin = monotonic()
    deadline = begin + timeout
    work_deadline = deadline - SHUTDOWN_RESERVE
    status, code, error, last, update = "provisioning", None, None, None, None
    try:
        code, last, update = monitor(command, log, attempt, begin, work_deadline,
                                     [limit for limit in DEADLINE_MILESTONES if limit < timeout])
        if code is None:
            status = "timeout"
        elif code == 0:
            status = "validating"
        elif code == 125:
            status = "provisioning"
        elif re.search(r"CUDA (?:error: out of memory|out of memory)|torch\.OutOfMemoryError",
                       log.read_text(errors="replace")):
            status = "oom"
        else:
            status = "error"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        stopped = remove_container(name, deadline)
        if not stopped:
            raise RuntimeError(f"Unverified shutdown for {name}")
        occupied = monotonic() - begin
        receipt_path = attempt / "model/complete.json"
        if status == "validating":
            try:
                readout_receipt(receipt_path.parent, job)
                status = "completed"
            except (OSError, ValueError, KeyError) as exc:
                status, error = "error", repr(exc)
        seal(attempt / "terminal.json", dict(status=status, process_code=code, error=error,
             finished_at_utc=utc(), occupied_seconds=occupied, stopped=stopped,
             timeout_seconds=timeout, log_sha256=sha(log), last_logged_loss_step=last,
             adam_progress=update,
             receipt_sha256=sha(receipt_path) if status == "completed" else None))
    print(utc(), status.upper(), job["id"], f"{occupied:.1f}s", flush=True)
    return status == "completed"


def score(scratch, row, job=None):
    slug = row["slug"]
    model = admitted(scratch, job) if job else None
    if job and not model:
        return False
    frozen, archive = frozen_record(row)
    baseline = scratch / "scores" / f"{slug}_frozen.json"
    identifier = job["id"] if job else f"{slug}_frozen"
    output = scratch / "scores" / f"{identifier}.json"
    spec = dict(row=row, job=job, manifest_sha256=sha(MANIFEST), scorer_sha256=sha(ROOT / SCORER),
                metric_sha256=sha(ROOT / "scripts/score_tco_camera_reliability_policy_noise.py"),
                published_frozen_score_sha256=sha(archive), frozen_receipt_sha256=sha(frozen / "complete.json"),
                model_receipt_sha256=sha(model / "complete.json") if model else None,
                baseline_sha256=sha(baseline) if model else None, image=IMAGE)
    if output.is_file():
        if read(output)["spec"] != spec:
            raise ValueError(f"CPU score provenance differs: {identifier}")
        return True
    folder = scratch / "scoring" / identifier / uuid4().hex
    folder.mkdir(parents=True)
    seal(folder / "spec.json", spec)
    name = "tco-coordinate-score-" + uuid4().hex
    command = docker_run(name, gpu=False)
    pos = command.index("create")
    command[pos:pos + 1] = ["run", "--rm"]
    command += mount(PREP / "model" / f"{slug}.npz", "/inputs/room.npz")
    command += mount(PREP / "reference" / f"{slug}.npz", "/inputs/reference.npz")
    command += mount(frozen, "/predictions/frozen") + mount(archive, "/published-frozen.json")
    command += mount(folder, "/scoring", writable=True)
    if model:
        command += mount(model, "/predictions/adapted") + mount(baseline, "/frozen-baseline.json")
    command += [IMAGE, "python", "-B", "-u", SCORER]
    try:
        with (folder / "docker.log").open("xb") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT,
                           timeout=600, check=True)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        remove_container(name, monotonic() + SHUTDOWN_RESERVE)
        raise
    value = read(folder / "score.json")
    if value["spec"] != spec:
        raise ValueError(f"CPU score worker provenance differs: {identifier}")
    seal(output, value)
    print(utc(), "SCORED", identifier, flush=True)
    return True


def run_paired_retries(scratch, jobs, seconds, reason):
    """Finish each pair's first attempts before admitting a common higher timeout."""
    for _, block in groupby(jobs, lambda job: (job["seed"], job["slug"], job["origin"], job["duplicate"])):
        pair = list(block)
        for job in pair:
            if not attempts(scratch, job):
                fit(scratch, job, ATTEMPT_SECONDS, None)
        for job in pair:
            recorded = attempts(scratch, job)
            last = read(recorded[-1] / "terminal.json")
            if last["status"] == "timeout" and last["timeout_seconds"] < seconds:
                fit(scratch, job, seconds, reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "score", "status"))
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--only", nargs="+", help="Registered fit identifiers")
    parser.add_argument("--seed", type=int, choices=(7, 17, 42))
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-seconds", type=int, default=ATTEMPT_SECONDS)
    parser.add_argument("--retry-reason")
    parser.add_argument("--retry-timeouts", action="store_true",
                        help="Use a documented higher deadline for either arm after a verified timeout")
    parser.add_argument("--recovery-seconds", type=int,
                        help="A further timeout retry offered after the other selected trials")
    parser.add_argument("--recovery-reason")
    parser.add_argument("--watch-minutes", type=float, default=0)
    args = parser.parse_args()
    plan, rows, jobs = registration()
    if args.seed is not None:
        jobs = [job for job in jobs if job["seed"] == args.seed]
    if args.primary_only:
        jobs = [job for job in jobs if not job["duplicate"]]
    if args.only:
        jobs = [job for job in jobs if job["id"] in args.only]
        if {job["id"] for job in jobs} != set(args.only):
            parser.error("Unknown fit identifier")
        rows = {job["slug"]: rows[job["slug"]] for job in jobs}
    scratch = args.scratch.resolve()
    if args.action == "preflight":
        if args.only or args.seed is not None:
            parser.error("Preflight verifies the complete roster")
        preflight(plan, rows, scratch)
        return
    if args.action == "status":
        fitted = scored = 0
        for job in jobs:
            seen = attempts(scratch, job)
            complete = bool(admitted(scratch, job))
            has_score = (scratch / "scores" / f"{job['id']}.json").is_file()
            fitted += complete
            scored += has_score
            flags = [read(path / "terminal.json")["status"] if (path / "terminal.json").is_file()
                     else "running/interrupted" for path in seen]
            print(job["id"], flags or "pending", "scored" if has_score else "")
        print(f"{fitted}/{len(jobs)} fits completed, {scored}/{len(jobs)} scores completed")
        return
    verified = read(scratch / "input_provenance.json")
    if verified["manifest_sha256"] != sha(MANIFEST) or verified["checkpoint_sha256"] != WEIGHTS_SHA:
        raise ValueError("Preflight does not match this registration")
    if args.action == "run":
        if args.retry_seconds < ATTEMPT_SECONDS or (args.retry_seconds > ATTEMPT_SECONDS and not args.retry_reason):
            parser.error("Supply a registered same-condition retry reason for an extended deadline")
        if args.retry_timeouts and (not args.retry_reason or args.retry_seconds <= ATTEMPT_SECONDS or args.limit):
            parser.error("Paired timeout retries require a reason and a common extended deadline")
        if args.recovery_seconds is not None and (not args.retry_timeouts or not args.recovery_reason
                                                  or args.recovery_seconds <= args.retry_seconds):
            parser.error("Deferred recovery requires a reason and a ceiling above the first retry")
        with host_lock():
            for job in jobs:
                for attempt in attempts(scratch, job):
                    recover_attempt(attempt)
            if args.retry_timeouts:
                run_paired_retries(scratch, jobs, args.retry_seconds, args.retry_reason)
                if args.recovery_seconds is not None:
                    print(utc(), "START DEFERRED TIMEOUT RECOVERY", args.recovery_seconds, flush=True)
                    run_paired_retries(scratch, jobs, args.recovery_seconds, args.recovery_reason)
                return
            queued = [job for job in jobs if not admitted(scratch, job)
                      and (args.retry_reason or not attempts(scratch, job))]
            for job in queued[:args.limit]:
                fit(scratch, job, args.retry_seconds, args.retry_reason)
        return
    deadline = monotonic() + 60 * args.watch_minutes
    for row in rows.values():
        score(scratch, row)
    while True:
        count = 0
        for job in jobs:
            count += score(scratch, rows[job["slug"]], job)
        if count == len(jobs) or monotonic() >= deadline:
            break
        sleep(15)


if __name__ == "__main__":
    main()
