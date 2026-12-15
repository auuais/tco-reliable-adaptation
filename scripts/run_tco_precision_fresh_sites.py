"""Run the published fresh-site registration on the local RTX 3080 and CPU Docker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path
import re
import subprocess
from threading import Event
from time import monotonic
from uuid import uuid4

from run_profiled_d0_local import DOCKER, docker_json
from run_profiled_d1_local import host_lock
from run_tco_camera_reliability_policy_noise import checked_file
from run_tco_coordinate_queue import (CAP_MIB, SHUTDOWN_RESERVE, admitted, attempts, monitor,
                                      readout_receipt, recover_attempt, remove_container)
from run_tco_courtyard_camera_local import check_device_available
from run_tco_final_ln_local import device, docker_base, mount, utc
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


STUDY = "tco_precision_fresh_sites_v1"
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
DATA = Path("E:/ResearchData/TCO")
SCRATCH = DATA / "runs" / STUDY
PREP = DATA / "preparation" / STUDY
WEIGHTS = DATA / "checkpoints/VGGT-1B"
WEIGHT_SHA = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
CONFIG_SHA = "a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855"
UPSTREAM = ROOT / "third_party/TCO"
EXPORT_PATCH = "1189694107cc247b8bf13580df294a44019d3042571c3c24dc4e1b19f71248e6"
MODEL = "scripts/run_tco_coordinate_model.py"
FROZEN = "scripts/run_tco_spacing_frozen.py"
SCORER = "scripts/score_tco_precision_fresh_sites.py"
METRIC = "scripts/score_tco_camera_reliability_policy_noise.py"
RUNNER = "scripts/run_tco_precision_fresh_sites.py"
SOURCE_BASE = "3355b5408b2b0b4c27791984533e33ccb85873e0"
MODEL_SHA = "32b18371b3776d9af07c03ec19e400920f7bb00e0c792eb15cdfd80140dcb011"
RUNTIME_MODULES = (
    "prior_corruptions", "run_experiment", "run_profiled_d0", "run_tco_courtyard_camera",
    "run_tco_final_ln_model", "run_tco_fixed_camera", "run_tco_frozen_prefix", "run_tco_full40_recompute",
    "run_tco_one_percent", "run_tco_render_lifetime", "tco_courtyard_camera", "tco_courtyard_camera_protocol",
    "tco_final_ln_policy", "tco_final_ln_protocol", "tco_final_ln_raster", "tco_five_view_replay_cache_protocol",
    "tco_fixed_camera_policy", "tco_frozen_prefix", "tco_frozen_prefix_protocol", "tco_full40_recompute_protocol",
    "tco_native_stalls_quality_capacity_protocol", "tco_one_percent_geometry", "tco_one_percent_protocol",
    "tco_render_lifetime", "tco_render_lifetime_protocol", "tco_two_track_hybrid",
)
RUNTIME_SOURCES = tuple(f"scripts/{module}.py" for module in RUNTIME_MODULES) + ("configs/diagnostic_profiles.json",)
MODEL_SOURCES = (MODEL, FROZEN, "configs/7scenes_baseline.yaml", "scripts/tco_coordinate_pose.py", *RUNTIME_SOURCES)
SCORE_SOURCES = (SCORER, METRIC, "scripts/score_tco_coordinate.py",
                 "scripts/run_tco_camera_reliability_policy_noise.py", *RUNTIME_SOURCES)
LAUNCH_SOURCES = (RUNNER, "scripts/run_profiled_d0_local.py", "scripts/run_profiled_d1_local.py",
                  "scripts/run_tco_coordinate_queue.py", "scripts/run_tco_courtyard_camera_local.py",
                  "scripts/run_tco_final_ln_local.py")
SCORE_SECONDS = 600
SCORE_ATTEMPTS = 2


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, timeout=60, text=True).strip()


def locked_path(plan, key):
    path = ROOT / plan[key]
    path.resolve().relative_to(ROOT.resolve())
    return path


def model_job(row, seed, arm, role):
    frozen = role == "frozen"
    duplicate = role == "repeat"
    slug = row["slug"]
    base = {key: row[key] for key in ("slug", "room", "dataset", "frames", "raster", "input_sha256",
                                      "input_file_sha256")}
    identifier = f"{slug}_frozen" if frozen else f"{slug}_{seed}_original_{arm}" + ("_repeat" if duplicate else "")
    job = dict(base, id=identifier, arm=arm, seed=seed, duplicate=duplicate, origin="original", origin_m=[0, 0, 0],
               model_frame="original", translation_offset_m=0.0, rank=4, steps=0 if frozen else 10,
               study=STUDY, role=role)
    if frozen:
        job["method"] = "FrozenVGGT"
    return job


def registration():
    plan = read(MANIFEST)
    expected = dict(study=STUDY, image=IMAGE, gpu="NVIDIA GeForce RTX 3080", model_allocator_cap_mib=CAP_MIB,
                    baseline_commit=SOURCE_BASE, checkpoint_sha256=WEIGHT_SHA, origin_m=[0, 0, 0],
                    first_attempt_seconds=210, recovery_seconds=[1800, 3600], raster_hw=[392, 518], views=5,
                    updates=10, rate=0.0003, lora_rank=4, lora_alpha=16, seeds=[7, 17, 42],
                    arms=["stock", "stable"], domains=["hypersim", "arkitscenes"], sites_per_domain=6,
                    primary_fits=72, frozen_fits=12, runpod_usd=0)
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("Fresh-site plan differs from the registered design")
    repeat = plan["repeat"]
    if any(repeat.get(key) != value for key, value in dict(seed=7, arms=plan["arms"], sites="all", fits=24).items()):
        raise ValueError("Invalid repeat registration")
    packets = read(locked_path(plan, "source_packets"))
    lock_path = locked_path(plan, "site_lock")
    if (packets["site_lock_sha256"] != packets["source_lock_sha256"] or packets["study"] != STUDY
            or packets["scores_opened"] is not False):
        raise ValueError("Packet roster lacks the prospective source-lock linkage")
    checked_file(lock_path, packets["site_lock_sha256"])
    locked = read(lock_path)
    if (locked["study"] != STUDY or locked["plan_sha256"] != sha(locked_path(plan, "protocol"))
            or locked["scores_opened"] is not False or locked["reference_payloads_opened"] is not False):
        raise ValueError("Invalid prospective site source lock")
    packet_rows = packets["rooms"]
    rows, domains = {}, []
    for domain in plan["domains"]:
        sites = sorted((row for row in packet_rows if row["dataset"] == domain), key=lambda row: row["site_rank"])
        if ([row["site_rank"] for row in sites] != list(range(1, 7))
                or len({row["site_group"] for row in sites}) != len(sites)):
            raise ValueError(f"Invalid rank or group in the {domain} packet roster")
        windows = sorted(locked[domain]["windows"], key=lambda window: window["site_rank"])
        for row, window in zip(sites, windows, strict=True):
            slug = row["slug"]
            if (not re.fullmatch(r"[a-z0-9_-]+", slug) or slug in rows or len(row["frames"]) != plan["views"]
                    or len(set(row["frames"])) != plan["views"] or row["raster"] != plan["raster_hw"]):
                raise ValueError(f"Invalid fresh-site packet identity: {slug}")
            group = window["group"] if domain == "hypersim" else window["site_group"]
            room = (f"hypersim/{window['scene']}/{window['trajectory']}" if domain == "hypersim"
                    else f"arkit/{window['visit']}/{window['video']}")
            if (row["site_group"] != group or row["room"] != room or slug != room.replace("/", "__")
                    or row["split"] != locked[domain]["split"] or row["split"] != plan["source_splits"][domain]
                    or any(row[key] != window[key] for key in ("frames", "site_rank", "site_rank_sha256"))):
                raise ValueError(f"Prepared packet identity differs from the published site lock: {slug}")
            rows[slug] = row
        domains.append(sites)
    if len(packet_rows) != len(rows):
        raise ValueError("Packet roster contains an unregistered site")

    ordered = list(chain.from_iterable(zip(*domains, strict=True)))
    frozen = [model_job(row, 7, "frozen", "frozen") for row in ordered]
    primary = []
    for seed_index, seed in enumerate(plan["seeds"]):
        for row in ordered:
            arms = plan["arms"][::(-1 if (row["site_rank"] - 1 + seed_index) % 2 else 1)]
            primary.extend(model_job(row, seed, arm, "primary") for arm in arms)
    repeats = []
    for row in ordered:
        arms = plan["arms"][::(1 if (row["site_rank"] - 1) % 2 else -1)]
        repeats.extend(model_job(row, repeat["seed"], arm, "repeat") for arm in arms)
    return plan, rows, frozen + primary + repeats


def bytes_at(path, commit):
    relative = path.relative_to(ROOT).as_posix()
    if git("hash-object", "--", relative) != git("rev-parse", f"{commit}:{relative}"):
        raise ValueError(f"Working source differs from published launch commit: {relative}")


def code_provenance(plan, launch_commit):
    commit = git("rev-parse", f"{launch_commit}^{{commit}}")
    paths = {MANIFEST, *(locked_path(plan, key) for key in ("protocol", "historical_manifest", "site_lock",
                                                           "source_packets"))}
    paths.update(ROOT / name for name in (*MODEL_SOURCES, *SCORE_SOURCES, *LAUNCH_SOURCES))
    for path in sorted(paths):
        bytes_at(path, commit)
    unchanged = sorted(set(MODEL_SOURCES + SCORE_SOURCES + LAUNCH_SOURCES) - {SCORER, RUNNER})
    if git("diff", "--name-only", SOURCE_BASE, commit, "--", *unchanged):
        raise ValueError("Historical worker or scorer dependency changed")
    checked_file(ROOT / MODEL, MODEL_SHA)
    upstream = git("rev-parse", "HEAD", cwd=UPSTREAM)
    if (upstream != plan["upstream"]
            or git("status", "--porcelain", "--untracked-files=all", cwd=UPSTREAM).strip() != "M utils/interfaces.py"):
        raise ValueError("The historical upstream checkout or patch set differs")
    checked_file(UPSTREAM / "utils/interfaces.py", EXPORT_PATCH)
    history = read(locked_path(plan, "historical_manifest"))
    if any(history[key] != plan[key] for key in ("image", "upstream", "gpu", "model_allocator_cap_mib")):
        raise ValueError("Historical runtime differs from the fresh-site registration")
    return dict(launch_commit=commit, upstream=upstream, upstream_export_patch_sha256=EXPORT_PATCH,
                source_files={path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(paths)})


def preflight(plan, rows, scratch, launch_commit):
    provenance = code_provenance(plan, launch_commit)
    remote = git("ls-remote", "--exit-code", "origin", "refs/heads/main").split()[0]
    if remote != provenance["launch_commit"] and remote != git("rev-parse", "origin/main"):
        raise ValueError("The published main tip must be available locally for launch verification")
    git("merge-base", "--is-ancestor", provenance["launch_commit"], remote)
    image, = docker_json(["image", "inspect", IMAGE])
    if image["Id"] != IMAGE:
        raise ValueError("Incorrect historical image")
    for slug, row in rows.items():
        checked_file(PREP / "model" / f"{slug}.npz", row["input_file_sha256"])
        checked_file(PREP / "reference" / f"{slug}.npz", row["reference_file_sha256"])
    checked_file(WEIGHTS / "model.safetensors", WEIGHT_SHA)
    checked_file(WEIGHTS / "config.json", CONFIG_SHA)
    provenance.update(image=IMAGE, manifest_sha256=sha(MANIFEST), checkpoint_sha256=WEIGHT_SHA,
                      checkpoint_config_sha256=CONFIG_SHA, rental_compute_usd=0,
                      sites={slug: {key: row[key] for key in ("input_sha256", "input_file_sha256", "reference_sha256",
                                                             "reference_file_sha256")}
                             for slug, row in rows.items()})
    seal(scratch / "input_provenance.json", provenance)
    print(utc(), "Verified published preregistration, sealed packets, historical source and local weights", flush=True)
    return provenance


def docker_run(name, gpu):
    command = docker_base(name, gpu=gpu)
    command[command.index("--label") + 1] = f"tco.study={STUDY}"
    command[command.index("create")] = "run"
    return command


def pinned_sources(provenance, names):
    sources = {name: provenance["source_files"][name] for name in names}
    for name, digest in sources.items():
        checked_file(ROOT / name, digest)
    return sources


def validate_model(model, job):
    if job["role"] != "frozen":
        return readout_receipt(model, job)
    receipt = read(model / "complete.json")
    if (any(receipt.get(key) != value for key, value in job.items()) or receipt["completed_adam_updates"] != 0
            or receipt["cap_mib"] != CAP_MIB or not 0 < receipt["peak_allocated"] <= receipt["peak_reserved"]
            <= CAP_MIB * 1024**2 or receipt["supplied_peak_reserved"] > CAP_MIB * 1024**2):
        raise ValueError(f"Invalid frozen worker receipt: {job['id']}")
    checked_file(model / "prediction.npz", receipt["predictions_sha256"])
    checked_file(model / "readouts.npz", receipt["readouts_sha256"])
    return receipt


def terminal_result(command, attempt, name, timeout, validate, completed_file, cpu=False):
    log = attempt / "docker.log"
    begin = monotonic()
    deadline = begin + timeout
    code = last = update = error = None
    status = "provisioning"
    try:
        code, last, update = monitor(command, log, attempt, begin, deadline - SHUTDOWN_RESERVE)
        if code is None:
            status = "timeout"
        elif code == 0:
            status = "validating"
        elif code == 125:
            status = "provisioning"
        elif not cpu and re.search(r"CUDA (?:error: out of memory|out of memory)|torch\.OutOfMemoryError",
                                   log.read_text(errors="replace")):
            status = "oom"
        else:
            status = "error"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except OSError as exc:
        error = repr(exc)
    finally:
        stopped = remove_container(name, monotonic() + SHUTDOWN_RESERVE)
        occupied = monotonic() - begin
        if not stopped:
            raise RuntimeError(f"Unverified shutdown of owned container {name}")
        if status == "validating":
            try:
                validate()
                status = "completed"
            except (OSError, KeyError, ValueError) as exc:
                status, error = "error", repr(exc)
        result = dict(status=status, process_code=code, error=error, finished_at_utc=utc(),
                      occupied_seconds=occupied, stopped=stopped, timeout_seconds=timeout,
                      log_sha256=sha(log) if log.is_file() else None, last_logged_loss_step=last,
                      adam_progress=update, receipt_sha256=sha(completed_file) if status == "completed" else None)
        # The CPU consumer can poll for a GPU receipt while this file is being written.
        staged = attempt / "terminal.pending.json"
        seal(staged, result)
        staged.replace(attempt / "terminal.json")
    return result


def fit(scratch, plan, provenance, job, timeout, reason):
    if admitted(scratch, job):
        return
    previous = attempts(scratch, job)
    packet = PREP / "model" / f"{job['slug']}.npz"
    checked_file(packet, job["input_file_sha256"])
    sources = pinned_sources(provenance, MODEL_SOURCES)
    check_device_available()
    telemetry = device()
    attempt = scratch / "fits" / job["id"] / f"attempt_{len(previous) + 1:03d}"
    attempt.mkdir(parents=True, exist_ok=False)
    seal(attempt / "job.json", job)
    name = "tco-precision-fit-" + uuid4().hex
    worker = FROZEN if job["role"] == "frozen" else MODEL
    command = docker_run(name, gpu=True)
    command += mount(WEIGHTS, "/data/checkpoints/VGGT-1B")
    command += mount(packet, "/inputs/room.npz") + mount(attempt, "/case", writable=True)
    command += [IMAGE, "python", "-B", "-u", worker, "--job", "/case/job.json",
                "--inputs", "/inputs/room.npz", "--out", "/case/model"]
    seal(attempt / "start.json", dict(container=name, job_sha256=sha(attempt / "job.json"), command=command,
         started_at_utc=utc(), gpu_telemetry=telemetry, timeout_seconds=timeout,
         source_sha256=sources[worker], source_files=sources, image=IMAGE, upstream=plan["upstream"],
         manifest_sha256=provenance["manifest_sha256"], launch_commit=provenance["launch_commit"],
         shutdown_reserve_seconds=SHUTDOWN_RESERVE, checkpoint_sha256=WEIGHT_SHA,
         retry_reason=reason, previous_terminal_sha256=sha(previous[-1] / "terminal.json") if previous else None,
         rental_compute_usd=0))
    print(utc(), "START", job["id"], attempt.name, f"{timeout}s", telemetry, flush=True)
    model = attempt / "model"
    terminal = terminal_result(command, attempt, name, timeout, lambda: validate_model(model, job),
                               model / "complete.json")
    print(utc(), terminal["status"].upper(), job["id"], round(terminal["occupied_seconds"], 1), flush=True)


def score_attempts(scratch, job):
    return sorted((scratch / "scoring" / job["id"]).glob("attempt_[0-9][0-9][0-9]"))


def score(scratch, provenance, row, job, frozen_job, gpu_done):
    model, frozen = admitted(scratch, job), admitted(scratch, frozen_job)
    baseline = scratch / "scores" / f"{frozen_job['id']}.json"
    is_frozen = job["role"] == "frozen"
    if not model or (is_frozen and not frozen):
        return False
    partial = not is_frozen and not baseline.is_file()
    if partial and not gpu_done:
        return False
    if partial:
        frozen = None
    sources = pinned_sources(provenance, SCORE_SOURCES)
    spec = dict(row=row, job=job, frozen_job=frozen_job, manifest_sha256=provenance["manifest_sha256"],
                scorer_sha256=sources[SCORER], metric_sha256=sources[METRIC], score_source_files=sources,
                frozen_receipt_sha256=sha(frozen / "complete.json") if frozen else None,
                model_receipt_sha256=sha(model / "complete.json"),
                baseline_sha256=sha(baseline) if not is_frozen and frozen else None, image=IMAGE)
    output = scratch / ("partial_scores" if partial else "scores") / f"{job['id']}.json"
    if output.is_file():
        if read(output)["spec"] != spec:
            raise ValueError(f"CPU score provenance differs: {job['id']}")
        return True

    def validate(path):
        if read(path)["spec"] != spec:
            raise ValueError(f"CPU score worker provenance differs: {job['id']}")

    previous = score_attempts(scratch, job)
    matching = [folder for folder in previous if (folder / "spec.json").is_file()
                and read(folder / "spec.json") == spec]
    for folder in matching:
        terminal = read(folder / "terminal.json")
        if terminal["status"] == "completed":
            checked_file(folder / "score.json", terminal["receipt_sha256"])
            validate(folder / "score.json")
            seal(output, read(folder / "score.json"))
            return True
    if len(matching) >= SCORE_ATTEMPTS:
        return False
    folder = scratch / "scoring" / job["id"] / f"attempt_{len(previous) + 1:03d}"
    folder.mkdir(parents=True, exist_ok=False)
    seal(folder / "spec.json", spec)
    name = "tco-precision-score-" + uuid4().hex
    command = docker_run(name, gpu=False)
    command += mount(PREP / "model" / f"{job['slug']}.npz", "/inputs/room.npz")
    command += mount(PREP / "reference" / f"{job['slug']}.npz", "/inputs/reference.npz")
    command += mount(folder, "/scoring", writable=True)
    if frozen:
        command += mount(frozen, "/predictions/frozen")
    if not is_frozen:
        command += mount(model, "/predictions/adapted")
        if frozen:
            command += mount(baseline, "/frozen-baseline.json")
    command += [IMAGE, "python", "-B", "-u", SCORER]
    seal(folder / "start.json", dict(container=name, command=command, started_at_utc=utc(),
         spec_sha256=sha(folder / "spec.json"), timeout_seconds=SCORE_SECONDS, rental_compute_usd=0))
    value = folder / "score.json"
    terminal = terminal_result(command, folder, name, SCORE_SECONDS, lambda: validate(value), value, cpu=True)
    if terminal["status"] != "completed":
        print(utc(), "CPU", terminal["status"].upper(), job["id"], folder.name, flush=True)
        return False
    seal(output, read(value))
    print(utc(), "SCORED", job["id"], flush=True)
    return True


def watch_scores(scratch, provenance, rows, jobs, gpu_done):
    frozen = {job["slug"]: job for job in jobs if job["role"] == "frozen"}
    pending = list(jobs)
    while pending:
        done = gpu_done.is_set()
        for job in pending[:]:
            if score(scratch, provenance, rows[job["slug"]], job, frozen[job["slug"]], done):
                pending.remove(job)
        if done:
            for job in pending:
                score(scratch, provenance, rows[job["slug"]], job, frozen[job["slug"]], done)
            return
        gpu_done.wait(10)


def run(plan, rows, jobs, scratch, launch_commit, extended, reason, score_only):
    with host_lock():
        provenance = preflight(plan, rows, scratch, launch_commit)
        for job in jobs:
            for attempt in chain(attempts(scratch, job), score_attempts(scratch, job)):
                recover_attempt(attempt)
        gpu_done = Event()
        if score_only:
            gpu_done.set()
            watch_scores(scratch, provenance, rows, jobs, gpu_done)
            return
        with ThreadPoolExecutor(max_workers=1) as pool:
            consumer = pool.submit(watch_scores, scratch, provenance, rows, jobs, gpu_done)
            try:
                limits = [plan["first_attempt_seconds"], *plan["recovery_seconds"]]
                if extended:
                    limits.append(extended)
                for timeout in limits:
                    for job in jobs:
                        if consumer.done():
                            consumer.result()
                        previous = attempts(scratch, job)
                        if not previous:
                            fit(scratch, plan, provenance, job, limits[0], None)
                        elif not admitted(scratch, job):
                            last = read(previous[-1] / "terminal.json")
                            if timeout > (last.get("timeout_seconds") or limits[0]):
                                retry = reason if timeout == extended else "Registered same-condition local recovery"
                                fit(scratch, plan, provenance, job, timeout, retry)
            finally:
                gpu_done.set()
            consumer.result()


def status(scratch, jobs):
    complete = scored = 0
    for job in jobs:
        fitted = bool(admitted(scratch, job))
        has_score = (scratch / "scores" / f"{job['id']}.json").is_file()
        complete += fitted
        scored += has_score
        if fitted and has_score:
            continue
        flags = [read(path / "terminal.json")["status"] if (path / "terminal.json").is_file() else "running/interrupted"
                 for path in attempts(scratch, job)]
        print(job["id"], flags or "pending", "scored" if has_score else "score pending")
    print(f"{complete}/{len(jobs)} models completed, {scored}/{len(jobs)} scores completed", flush=True)
    return complete == scored == len(jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "score", "status"))
    parser.add_argument("--launch-commit", help="Published commit holding the plan, packet roster and execution source")
    parser.add_argument("--recovery-seconds", type=int)
    parser.add_argument("--recovery-reason")
    args = parser.parse_args()
    plan, rows, jobs = registration()
    if args.action == "status":
        status(SCRATCH, jobs)
        return
    if not args.launch_commit:
        parser.error("Launch or scoring requires the published launch commit")
    if bool(args.recovery_seconds) != bool(args.recovery_reason) or (args.recovery_seconds is not None and (
            args.action != "run" or args.recovery_seconds <= plan["recovery_seconds"][-1])):
        parser.error("A further recovery requires a documented reason and a ceiling above the registered retries")
    if args.action == "preflight":
        preflight(plan, rows, SCRATCH, args.launch_commit)
        return
    run(plan, rows, jobs, SCRATCH, args.launch_commit, args.recovery_seconds, args.recovery_reason,
        args.action == "score")
    if not status(SCRATCH, jobs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
