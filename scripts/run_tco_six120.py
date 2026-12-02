"""Register and run the serial local three-method five-view study."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
import run_tco_frontier_confirmation as frontier
import run_tco_step8_adaptive as adaptive
from run_tco_final_ln_local import classify, docker_base, mount, utc
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha
from tco_six120_protocol import (ADAPTIVE, BUDGET_SECONDS, CLEANUP_SECONDS, HISTORICAL, METHODS, NUMBER_OF_DATASETS,
                                 ORDER_SEED, PRIVATE, PUBLIC, QUALIFICATION, REGISTER, REQUIRED_PINS, SEED, STATUS,
                                 STUDY, TUM, WINDOWS_PER_DATASET, WORKERS, checked_file, jobs_for, make_schedules, pin,
                                 require, shard_path, token, validate_release, validate_shards)


TUM_AMENDMENT = REGISTER.with_suffix("") / "tum_user_amendment.json"


def baseline_runtime():
    full, gated = read(HISTORICAL), read(ADAPTIVE)
    require(full["runtime"] == gated["runtime"], "Historical worker runtimes disagree")
    deps = {**full["pins"], **gated["pins"]}
    require(all(deps[key] == value for key, value in full["pins"].items()), "Historical worker source pins disagree")
    qualification = read(QUALIFICATION)["rows"]
    require([row["completed_adam_updates"] for row in qualification] == [10, 8, 10],
            "Missing historical live gate branch qualification")
    return full["runtime"], deps


def register(plan):
    require(not REGISTER.exists() and not (PRIVATE / "cases").exists(), "The study registration already exists")
    plan_record = read(plan)
    datasets = plan_record["datasets"]
    pending = plan_record.get("pending_user_dataset", False)
    require(type(pending) is bool and len(datasets) + int(pending) == NUMBER_OF_DATASETS and all(map(token, datasets)),
            f"Name the confirmed datasets and reserve at most one user-pending dataset for the {NUMBER_OF_DATASETS}-dataset study")
    selectors = {name: {item["path"]: item["sha256"] for item in map(pin, paths)} for name, paths in datasets.items()}
    runtime, pins = baseline_runtime()
    for relative in REQUIRED_PINS:
        expected = sha(ROOT / relative)
        require(relative not in pins or pins[relative] == expected, f"Historical dependency changed: {relative}")
        pins[relative] = expected
    record = dict(
        study=STUDY, registered_utc=utc(), plan=pin(plan), selectors=selectors, pending_user_dataset=pending,
        runtime=runtime, pins=pins,
        historical=pin(HISTORICAL), adaptive=pin(ADAPTIVE), adaptive_qualification=pin(QUALIFICATION), workers=WORKERS,
        rental_compute_usd=0, seed=SEED, order_seed=ORDER_SEED, windows_per_dataset=WINDOWS_PER_DATASET,
        allocation_cap_mib=8960, watchdog_seconds=BUDGET_SECONDS, teardown_reserve_seconds=CLEANUP_SECONDS,
        evaluation=dict(max_attempts=1, no_replacement=True, no_retries=True),
        order="One RGB window per distinct physical site. Within dataset, freeze seeded window order and balanced "
              "permutations of all three positions. One optimizer seed shared by all methods within each window. "
              "Each dataset freezes its own selectors and entire roster before its first case. A user-pending slot "
              "is determined by the user cohort decision, independent of model outcomes.",
        timings="Fresh serial offline Docker process per method. Warm begins with checkpoint in host RAM and ends at CPU "
                "surface export. Cold includes checkpoint load. Occupied starts before Docker create and ends when the owned "
                "container is removed. Reserve 30s of 210s for teardown. A successful process ending beyond 210s is late.",
        scoring="CPU-only Phase 1 Sim(3) fit, 0.1 m rigid ICP, then directed nearest-neighbor means over registered "
                "reference support. Primary geometry uses supplied camera calibration with each method's own final "
                "depth scale. Native geometry reported separately. No score before that dataset's prediction seal.",
        analysis="All scheduled outcomes and score coverage. Matched endpoints only, log ratios with equal sites and "
                 "equal datasets. Pairwise intersections and all-method sensitivity. Descriptive site bootstrap; "
                 "no imputation of missing predictions. Absolute distance by dataset and endpoint.",
    )
    for rel, expected in pins.items():
        require(sha(ROOT / rel) == expected, f"Registered dependency changed: {rel}")
    seal(REGISTER, record)
    print("Registered", REGISTER, sha(REGISTER), flush=True)


def read_study():
    record = read(REGISTER)
    require(record["workers"] == WORKERS and record["allocation_cap_mib"] == 8960
            and record["watchdog_seconds"] == BUDGET_SECONDS and record["teardown_reserve_seconds"] == CLEANUP_SECONDS,
            "Study configuration changed")
    for key in ("plan", "historical", "adaptive", "adaptive_qualification"):
        checked_file(record[key])
    for files in record["selectors"].values():
        for path, expected in files.items():
            checked_file({"path": path, "sha256": expected})
    if TUM_AMENDMENT.is_file():
        amendment = read(TUM_AMENDMENT)
        require(amendment["study_sha256"] == sha(REGISTER) and amendment["dataset"] == TUM
                and record["pending_user_dataset"], "TUM amendment is attached to a different study")
        checked_file(amendment["decision"])
        for rel, pins in amendment["code"].items():
            require(record["pins"][rel] == pins["original"]["sha256"], f"Original protocol pin changed: {rel}")
            checked_file(pins["original"])
            record["pins"][rel] = pins["amended_sha256"]
        record["tum_amendment_sha256"] = sha(TUM_AMENDMENT)
    for rel, expected in record["pins"].items():
        require(sha(ROOT / rel) == expected, f"Registered dependency changed: {rel}")
    return record


def read_shard(dataset, required=True):
    path = shard_path(dataset)
    if not path.exists() and not required:
        return None
    shard = read(path)
    require(shard["study_sha256"] == sha(REGISTER) and shard["dataset"] == dataset, f"Wrong dataset manifest: {path}")
    checked_file(shard["release"])
    for source, expected in shard["selectors"].items():
        checked_file({"path": source, "sha256": expected})
    require(make_schedules(dataset, [row for row, _ in shard["schedule"]]) ==
            [tuple(pair) for pair in shard["schedule"]], f"Changed paired schedule: {path}")
    return shard


def dataset_selectors(record):
    selectors = dict(record["selectors"])
    extra = REGISTER.with_suffix("") / "user_dataset.json"
    if not record["pending_user_dataset"] or not extra.is_file():
        return selectors
    choice = read(extra)
    require(choice["dataset"] not in selectors and choice["study_sha256"] == sha(REGISTER), "Invalid user dataset receipt")
    checked_file(choice["decision"])
    selectors[choice["dataset"]] = {}
    return selectors


def authorize_dataset(record, dataset, decision_path):
    require(record["pending_user_dataset"] and len(dataset_selectors(record)) == NUMBER_OF_DATASETS - 1
            and token(dataset) and dataset not in record["selectors"], "The pending user slot is already fixed or invalid")
    require(dataset == TUM and record.get("tum_amendment_sha256") == sha(TUM_AMENDMENT)
            and read(TUM_AMENDMENT)["decision"] == pin(decision_path), "Dataset must match the user's TUM amendment")
    seal(REGISTER.with_suffix("") / "user_dataset.json", dict(dataset=dataset, decision=pin(decision_path),
                                                              approved_utc=utc(), study_sha256=sha(REGISTER)))


def register_shard(record, dataset, release_path):
    require(not shard_path(dataset).exists(), f"Dataset already registered: {dataset}")
    require(not (PRIVATE / "cases" / dataset).exists(), f"Dataset already attempted: {dataset}")
    release = read(release_path)
    selectors = dataset_selectors(record)
    if dataset == TUM:
        require(record.get("tum_amendment_sha256") == sha(TUM_AMENDMENT), "TUM exception requires the user's amendment")
    sources = {Path(path).resolve().as_posix(): digest for path, digest in release["selectors"].items()}
    require(sources and all(sources.get(path) == digest for path, digest in selectors[dataset].items()),
            f"Dataset did not use its preregistered selectors: {dataset}")
    for source, expected in sources.items():
        checked_file({"path": source, "sha256": expected})
    checked = validate_release(release, dataset)
    shard = dict(dataset=dataset, study_sha256=sha(REGISTER), registered_utc=utc(), release=pin(release_path),
                 packets=Path(release["packets"]).resolve().as_posix(), gt_protocol=release["gt_protocol"],
                 selectors=sources,
                 schedule=[[row, methods] for row, methods in make_schedules(dataset, checked)])
    if dataset == TUM:
        shard["tum_amendment_sha256"] = record["tum_amendment_sha256"]
    previous = [read_shard(name, required=False) for name in selectors if name != dataset]
    validate_shards([shard, *filter(None, previous)])
    seal(shard_path(dataset), shard)
    print("Froze", dataset, len(checked), "windows across", len({str(row["site_group"]) for row in checked}),
          "site groups", sha(shard_path(dataset)), flush=True)


def runtime_check(record):
    with patch.object(gpu, "MANIFEST", REGISTER if REGISTER.is_file() else HISTORICAL):
        return gpu.verify_runtime(record)


def preflight():
    runtime, pins = baseline_runtime()
    with frontier.host_lock():
        state = frontier.observe_quiet()
        verified = runtime_check(dict(runtime=runtime, pins=pins))
        name = "tco-six120-local-preflight"
        command = docker_base(name, True)
        command[command.index("create")] = "run"
        command.insert(command.index("run") + 1, "--rm")
        command[command.index("--label") + 1] = f"tco.study={STUDY}-preflight"
        command.extend([IMAGE, "python", "-B", "-u", "-c",
                        "import sys; sys.path.insert(0, 'scripts'); "
                        "from run_tco_final_ln_model import warm_local; "
                        "from gsplat.cuda._backend import _C; "
                        "from tco_final_ln_protocol import sha; "
                        "import torch; "
                        "import run_tco_step8_adaptive_model, run_tco_frontier_depth_storage_model; "
                        "import json; print(json.dumps(dict(fraction=warm_local(), torch=torch.__version__, "
                        "cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), gsplat=sha(_C.__file__))))"])
        try:
            result = subprocess.run(command, timeout=120, check=True, capture_output=True, text=True)
        finally:
            subprocess.run(gpu.DOCKER + ["rm", "-f", name], timeout=12, capture_output=True)
        parsed = json.loads(result.stdout.splitlines()[-1])
        wanted = runtime["worker_runtime"]
        require(parsed == {key: wanted[key] for key in ("fraction", "torch", "cuda", "gpu")} |
                {"gsplat": wanted["gsplat_sha256"]}, f"GPU runtime mismatch: {parsed}")
        print(json.dumps(dict(runtime=verified, worker=parsed, quiet=state), indent=2), flush=True)


def attempt_dir(job):
    return PRIVATE / "cases" / job["dataset"] / job["id"] / "attempt01"


def inspect_container(name, timeout):
    result = subprocess.run(gpu.DOCKER + ["inspect", name], timeout=timeout, capture_output=True, text=True)
    if result.returncode == 0:
        return json.loads(result.stdout)[0]
    if "No such object" in result.stderr or "No such container" in result.stderr:
        return None
    raise RuntimeError(f"Local Docker inspect failed: {result.stderr.strip()}")


def verify_container(info, identifier):
    labels = info["Config"].get("Labels") or {}
    require(labels.get("tco.study") == STUDY and labels.get("tco.job") == identifier,
            f"Container does not belong to this registered attempt: {identifier}")


def clean_container(name, identifier, timeout):
    started = time.monotonic()
    info = inspect_container(name, min(4, timeout))
    if info is None:
        return
    verify_container(info, identifier)
    remaining = timeout - (time.monotonic() - started)
    subprocess.run(gpu.DOCKER + ["rm", "-f", info["Id"]], timeout=max(.001, remaining), check=True,
                   capture_output=True, text=True)


def run_attempt(job, shard, runtime):
    identifier = job["id"]
    directory = attempt_dir(job)
    packet = Path(shard["packets"]) / "model" / f'{job["slug"]}.npz'
    require(sha(packet) == job["input_file_sha256"], f"Model input changed: {packet}")
    quiet = frontier.observe_quiet()
    name = identifier.lower().replace("_", "-")
    worker = WORKERS[job["deployment"]]
    argv = docker_base(name, True)
    argv[argv.index("--label") + 1] = f"tco.study={STUDY}"
    argv += ["--label", f"tco.job={identifier}"]
    argv += mount(gpu.WEIGHTS, "/data/checkpoints/VGGT-1B")
    directory.mkdir(parents=True, exist_ok=False)
    argv += mount(packet, "/inputs/room.npz") + mount(directory, "/case", True)
    argv += [IMAGE, "python", "-B", "-u", worker, "--job", "/case/job.json", "--inputs", "/inputs/room.npz",
             "--out", "/case/model"]
    seal(directory / "job.json", job)
    seal(directory / "start.json", dict(id=identifier, name=name, utc=utc(), quiet=quiet, checkpoint=runtime["checkpoint_sha256"],
                                       worker_sha256=sha(ROOT / worker), registration_sha256=sha(REGISTER),
                                       dataset_manifest_sha256=sha(shard_path(job["dataset"])), rental_compute_usd=0))
    print(utc(), "START", identifier, flush=True)
    started = time.monotonic()
    status, phase, error, code, attach_seconds = "infrastructure_error", "create", None, None, None
    cleanup_error = None
    try:
        cid = subprocess.check_output(argv, text=True, timeout=60).strip()
        phase = "inspect"
        info = inspect_container(cid, 12)
        require(info is not None, f"Created container is missing: {cid}")
        verify_container(info, identifier)
        config = info["HostConfig"]
        expected = {"/case": True, "/root/.cache/torch_extensions": True, "/inputs/room.npz": False,
                    "/data/checkpoints/VGGT-1B": False, "/workspace/scripts": False, "/workspace/configs": False,
                    "/workspace/third_party/TCO": False}
        require(info["Image"] == IMAGE and config["NetworkMode"] == "none" and config["DeviceRequests"] and
                {item["Destination"]: item["RW"] for item in info["Mounts"]} == expected, "Invalid model isolation")
        seal(directory / "container.json", dict(id=cid, name=name))
        remaining = BUDGET_SECONDS - CLEANUP_SECONDS - (time.monotonic() - started)
        require(remaining > 0, "Docker setup exhausted the compute opportunity")
        phase = "attach"
        with (directory / "stdout.log").open("xb") as log:
            attached = time.monotonic()
            try:
                code = subprocess.run(gpu.DOCKER + ["start", "--attach", cid], stdout=log, stderr=subprocess.STDOUT,
                                      timeout=remaining).returncode
            finally:
                attach_seconds = time.monotonic() - attached
        phase = "worker_exit"
        if (directory / "model").is_dir():
            status = classify(directory / "stdout.log", code, directory / "model")
            if status == "error":
                status = "method_error"
        else:
            error = "Worker did not create its output directory"
    except subprocess.TimeoutExpired as exc:
        error = f"{phase} watchdog expired after {exc.timeout:.2f}s"
        if phase == "attach" and (directory / "model").is_dir():
            status = "timeout"
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, KeyboardInterrupt):
            raise
    finally:
        cleanup_start = time.monotonic()
        try:
            clean_container(name, identifier, max(.001, BUDGET_SECONDS - (cleanup_start - started)))
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            cleanup_error = f"{type(exc).__name__}: {exc}"
        occupied = time.monotonic() - started
        model_receipt = directory / "model/complete.json"
        outcome = "infrastructure_error" if cleanup_error else "late" if status == "completed" and occupied > BUDGET_SECONDS else status
        seal(directory / "terminal.json", dict(id=identifier, status=outcome, worker_status=status, phase=phase,
             error=error, cleanup_error=cleanup_error, finished_utc=utc(), complete_sha256=sha(model_receipt) if
             model_receipt.is_file() else None, exit_code=code, stopped=cleanup_error is None,
             occupied_seconds=occupied, teardown_seconds=occupied - (cleanup_start - started),
             attach_seconds=attach_seconds, budget_seconds=BUDGET_SECONDS, rental_compute_usd=0))
        print(utc(), outcome, identifier, f"{occupied:.1f}s occupied", flush=True)
    return outcome, cleanup_error


def recover(job):
    directory = attempt_dir(job)
    start = read(directory / "start.json")
    terminal = directory / "terminal.json"
    clean_container(start["name"], job["id"], CLEANUP_SECONDS)
    if not terminal.exists():
        seal(terminal, dict(id=job["id"], status="infrastructure_error", worker_status=None, phase="interrupted",
             error="Host launcher was interrupted before terminal receipt", stopped=True, occupied_seconds=None,
             finished_utc=utc(), rental_compute_usd=0))
    elif not read(terminal)["stopped"]:
        seal(directory / "recovered.json", dict(id=job["id"], terminal_sha256=sha(terminal), stopped=True,
                                                recovery_utc=utc()))


def terminal_for(job):
    directory = attempt_dir(job)
    terminal = directory / "terminal.json"
    if not terminal.exists():
        return None, "active" if directory.exists() else "pending"
    receipt = read(terminal)
    require(receipt["id"] == job["id"] and read(directory / "job.json") == job and receipt["status"] in STATUS,
            f"Bad terminal metadata: {terminal}")
    if not receipt["stopped"]:
        recovery = directory / "recovered.json"
        if not recovery.exists():
            return receipt, "cleanup_required"
        require(read(recovery)["terminal_sha256"] == sha(terminal), f"Bad recovery metadata: {recovery}")
    return receipt, receipt["status"]


def launch_shard(record, shard, limit):
    with frontier.host_lock():
        runtime = runtime_check(record)
        windows_started = set()
        for job in jobs_for(shard["dataset"], shard["schedule"]):
            if (PRIVATE / "PAUSE").exists():
                break
            _, status = terminal_for(job)
            if status in ("active", "cleanup_required"):
                raise RuntimeError(f"Recover the owned interrupted attempt first: {job['id']}")
            if status != "pending":
                continue
            window = job["slug"]
            if limit is not None and len(windows_started) >= limit and window not in windows_started:
                break
            windows_started.add(window)
            outcome, cleanup_error = run_attempt(job, shard, runtime)
            if cleanup_error or outcome in ("method_error", "infrastructure_error"):
                raise RuntimeError(f"Inspect {job['id']} ({outcome}) before continuing the frozen roster")


def collect(shard, require_finished=False):
    dataset = shard["dataset"]
    rows = []
    finished = set()
    metrics = ("cold_seconds", "scene_seconds", "supplied_scene_seconds", "peak_allocated", "peak_reserved",
               "supplied_peak_allocated", "supplied_peak_reserved", "allocation_retries", "oom_count",
               "view_permutations", "completed_adam_updates", "predictions_sha256", "readouts_sha256",
               "host_peak_bytes", "final_predicted_scale", "cuda_free_before", "cuda_free_after")
    for job in jobs_for(dataset, shard["schedule"]):
        terminal, status = terminal_for(job)
        require(not require_finished or status in STATUS, f"Unfinished deployment: {job['id']} ({status})")
        row = dict(job, status=status)
        rows.append(row)
        if terminal is None:
            continue
        directory = attempt_dir(job)
        start_path = directory / "start.json"
        start = read(start_path)
        require(start["registration_sha256"] == sha(REGISTER) and start["dataset_manifest_sha256"] == sha(shard_path(dataset))
                and start["worker_sha256"] == sha(ROOT / WORKERS[job["deployment"]]), f"Wrong launch pins: {job['id']}")
        row.update(attempt_path=directory.relative_to(PRIVATE / "cases").as_posix(), start_sha256=sha(start_path),
                   terminal_sha256=sha(directory / "terminal.json"), occupied_seconds=terminal["occupied_seconds"],
                   attach_seconds=terminal.get("attach_seconds"), teardown_seconds=terminal.get("teardown_seconds"),
                   failure_stage=terminal["phase"] if status != "completed" else None,
                   host_cuda_before=start["quiet"]["gpu_snapshot"])
        if status != "completed":
            continue
        if job["deployment"] == "AdaptiveStep8":
            receipt = adaptive.validate(job, directory / "model", terminal["complete_sha256"])
            adaptive.validate_gate_archive(directory / "model", receipt)
            row.update(decision=receipt["decision"], gate_timings=receipt["gate_timings"],
                       gate_archive_seconds=receipt["gate_archive_seconds"],
                       gate_prediction_sha256=receipt["gate_prediction_sha256"])
        else:
            receipt = frontier.validate_case(job, directory, terminal)
        require(receipt["lora_lr"] == .0003 and receipt["rank"] == 4 and receipt["alpha"] == 16
                and receipt["runtime"] == read(HISTORICAL)["runtime"]["worker_runtime"],
                f"Unexpected model configuration: {job['id']}")
        row.update({key: receipt[key] for key in metrics}, receipt_sha256=terminal["complete_sha256"])
        for prior in reversed(rows[:-1]):
            if prior["slug"] != row["slug"]:
                break
            if prior["id"] in finished:
                steps = min(row["completed_adam_updates"], prior["completed_adam_updates"])
                require(prior["view_permutations"][:steps] == row["view_permutations"][:steps],
                        f"Optimizer permutation prefix differs: {job['id']}")
        finished.add(job["id"])
    return dict(dataset=dataset, study_sha256=sha(REGISTER), dataset_manifest_sha256=sha(shard_path(dataset)), rows=rows)


def status(study):
    selectors = dataset_selectors(study)
    if len(selectors) < NUMBER_OF_DATASETS:
        print("One dataset selection pending the user's cohort decision")
    for dataset in selectors:
        shard = read_shard(dataset, required=False)
        if not shard:
            print(dataset, "awaiting frozen data")
            continue
        counts = Counter((job["deployment"], terminal_for(job)[1]) for job in jobs_for(dataset, shard["schedule"]))
        for method in METHODS:
            print(dataset, method, {label: count for (deployment, label), count in counts.items() if deployment == method})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "register", "authorize-dataset", "register-dataset", "run", "status", "recover", "seal"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--release", type=Path)
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--limit-windows", type=int)
    args = parser.parse_args()
    if args.action == "preflight":
        preflight()
        return
    if args.action == "register":
        require(args.plan is not None, "--plan required for global registration")
        register(args.plan)
        return
    study = read_study()
    if args.action == "status":
        status(study)
        return
    if args.action == "authorize-dataset":
        require(args.decision is not None, "Provide the written --decision for the user-pending dataset")
        authorize_dataset(study, args.dataset, args.decision)
        return
    require(args.dataset in dataset_selectors(study), "Choose a preregistered --dataset")
    if args.action == "register-dataset":
        require(args.release is not None, "--release required to register a dataset")
        with frontier.host_lock():
            register_shard(study, args.dataset, args.release)
        return
    shard = read_shard(args.dataset)
    if args.action == "run":
        launch_shard(study, shard, args.limit_windows)
    elif args.action == "recover":
        with frontier.host_lock():
            for job in jobs_for(args.dataset, shard["schedule"]):
                if terminal_for(job)[1] in ("active", "cleanup_required"):
                    recover(job)
    else:
        with frontier.host_lock():
            seal(PUBLIC / args.dataset / "predictions.json", collect(shard, require_finished=True))


if __name__ == "__main__":
    main()
