"""Advance a provisioned A40 through qualification, pilot, primary jobs and controls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time

from cloud_tco_six120_a40 import REMOTE, QUEUE, commands, launch, remote, upload
from forecast_tco_six120_a40 import inspect
from run_tco_six120_a40_queue import atomic
from stage_tco_six120_a40 import ROOT, digest, read

WORKER_TERMINAL = {"completed", "limit", "deadline", "stopped"}


def record(root, phase, **details):
    atomic(root / "orchestration.json", {"phase": phase, "updated_epoch": time.time(), **details})
    print(phase, details, flush=True)


def query(ssh, command):
    for _ in range(3):
        try:
            return subprocess.check_output(ssh + [command], text=True, timeout=35).strip()
        except subprocess.SubprocessError as error:
            print(f"SSH retry: {error}", flush=True)
            time.sleep(5)
    raise RuntimeError("Cannot query remote workflow")


def wait_setup(args, ssh, scp):
    record(args.root, "staging")
    checks = ("pilot-inputs.tar.ok", "checkpoint.ok", "setup.ok")
    requirement = " && ".join(f"test -f {REMOTE}/{file}" for file in checks)
    cutoff = min(args.deadline, time.time() + 2100)
    while time.time() < cutoff:
        if query(ssh, f"if {requirement}; then echo ready; fi") == "ready":
            source = ROOT / "scripts/run_tco_six120_a40_queue.py"
            upload(args, ssh, scp, [source], str(Path(QUEUE).parent).replace("\\", "/"))
            remote(ssh, f"printf '%s  %s\\n' {digest(source)} {QUEUE} | sha256sum -c")
            pins = args.root / "environment/source_pins.json"
            if not pins.exists() or read(pins)["queue_source_sha256"] != digest(source):
                collect_environment(args, scp)
            return
        time.sleep(12)
    raise RuntimeError("Checkpoint, environment or pilot inputs did not finish staging")


def current(args, ssh, phase):
    state = query(ssh, f"if test -f {REMOTE}/queue-{phase}.json; then cat {REMOTE}/queue-{phase}.json; fi")
    if not state:
        return {}
    return json.loads(state)


def scan_scores(root, jobs):
    by_status = Counter()
    scored = []
    for job in jobs:
        key = job["job_id"]
        for attempt_path in sorted((root / "jobs" / key).glob("*/attempt.json")):
            attempt = read(attempt_path)
            by_status[attempt["status"]] += 1
            if attempt["status"] != "completed":
                continue
            score_path = root / "scoring/scores" / key / f"{attempt_path.parent.name}.json"
            if score_path.exists():
                score = read(score_path)
                by_status[score["status"]] += 1
                scored.append(score)
    return by_status, scored


def run_phase(args, ssh, phase, limit=None, watch_cost=False, attached=False):
    previous = 0
    if not attached:
        previous = current(args, ssh, phase).get("updated_epoch", 0)
        args.phase, args.limit = phase, limit
        launch(args, ssh)
    record(args.root, f"running_{phase}", limit=limit, reattached=attached)
    started = time.time()
    while time.time() < args.deadline + 220:
        state = current(args, ssh, phase)
        if state.get("updated_epoch", 0) > previous:
            if state["state"] in WORKER_TERMINAL:
                record(args.root, f"remote_{phase}_{state['state']}", queue=state)
                return state
            if time.time() - state["updated_epoch"] > 500:
                raise RuntimeError(f"Remote {phase} worker stopped updating: {state}")
        elif time.time() - started > 75:
            raise RuntimeError(f"Remote {phase} queue did not start")
        if watch_cost:
            forecast = inspect(args.root, args.deadline)
            recent = sorted((read(path) for path in (args.root / "jobs").glob("*/*/attempt.json")),
                            key=lambda attempt: attempt["finished_epoch"])[-12:]
            faults = sum(a["status"] in {"execution_failed", "failed_validation"} for a in recent)
            score_faults = 0
            for attempt in recent:
                score_path = (args.root / "scoring/scores" / attempt["job_id"] /
                              f"{attempt['attempt']:02d}.json")
                if score_path.exists() and read(score_path)["status"] == "score_error":
                    score_faults += 1
            projected = forecast["projected_primary_wall_hours" if phase == "main" else "projected_wall_hours"]
            if faults >= 6 or score_faults >= 3 or projected > forecast["hours_until_work_deadline"]:
                remote(ssh, f"touch {REMOTE}/stop-dispatch")
                record(args.root, "stop_requested", recent_execution_faults=faults, recent_score_faults=score_faults,
                       projected_remaining_worker_hours=projected)
        time.sleep(15)
    raise RuntimeError(f"Remote {phase} queue did not stop near its deadline")


def wait_scores(args, jobs, minimum, strict):
    cutoff = min(args.deadline, time.time() + 900)
    while time.time() < cutoff:
        status, scored = scan_scores(args.root, jobs)
        if status["score_error"]:
            raise RuntimeError(f"CPU replay rejected a pilot prediction: {dict(status)}")
        if len(scored) >= minimum and len(scored) == status["completed"]:
            forecast = inspect(args.root, args.deadline)
            if forecast["validation_problems"]:
                raise RuntimeError(str(forecast["validation_problems"]))
            if strict and any(status[key] for key in ("execution_failed", "failed_validation",
                                                       "interrupted", "timeout")):
                raise RuntimeError(f"Qualification worker failed: {dict(status)}")
            return forecast, scored
        time.sleep(12)
    raise RuntimeError("Timed out waiting for verified pilot scores")


def collect_environment(args, scp):
    source = f"{REMOTE}/repo/reports/tco_six120_a40_v1/environment"
    dest = args.root / "environment"
    dest.mkdir(exist_ok=True)
    files = ("admission.json", "renderer.json", "runtime_install.json", "device.csv", "pip-freeze.txt")
    inputs = [(name, f"{source}/{name}") for name in files]
    inputs.append(("checkpoint.log", f"{REMOTE}/checkpoint.log"))
    for name in ("config.json.download.json", "model.safetensors.download.json"):
        inputs.append((name, f"{REMOTE}/assets/checkpoints/VGGT-1B/{name}"))
    for name, path in inputs:
        subprocess.run(scp + [f"{args.host}:{path}", str(dest / name)], check=True, timeout=120)
    expected = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
    model = read(dest / "model.safetensors.download.json")
    if model["sha256"] != expected or "model.safetensors: OK" not in (dest / "checkpoint.log").read_text():
        raise RuntimeError("Checkpoint download digest or independent verification differs")

    atomic(dest / "source_pins.json", {
        "bootstrap_archive_sha256": digest(args.root / "bootstrap-code.tar.gz"),
        "queue_source_sha256": digest(ROOT / "scripts/run_tco_six120_a40_queue.py"),
        "manifest_sha256": digest(args.root / "manifest.json"),
        "checkpoint_sha256": model["sha256"],
        "checkpoint_verification_log_sha256": digest(dest / "checkpoint.log"),
        "checkpoint_model_download_receipt_sha256": digest(dest / "model.safetensors.download.json"),
        "checkpoint_config_download_receipt_sha256": digest(dest / "config.json.download.json"),
    })


def verify_exports(args, ssh, jobs, controls_disposition):
    diagnostic_count = sum(job["cohort"] != "primary" for job in jobs)
    cutoff = min(args.deadline + 1800, time.time() + 1500)
    while time.time() < cutoff:
        verified = Counter()
        predictions = Counter()
        seals = []
        for job in jobs:
            key = job["job_id"]
            group = "primary" if job["cohort"] == "primary" else "diagnostic"
            for number in ("01", "02"):
                attempt_dir = args.root / "jobs" / key / number
                transfer_path = attempt_dir / "transfer.json"
                if not transfer_path.is_file():
                    break
                transfer = read(transfer_path)
                attempt = read(attempt_dir / "attempt.json")
                seals.append((key, number, transfer["sha256"]))
                if attempt["status"] == "completed":
                    predictions[group] += 1
                    verified[group] += 1
                    break
                if number == "02":
                    verified[group] += 1
        if verified["primary"] == 1080 and verified["diagnostic"] == diagnostic_count:
            backlog = query(ssh, f"find {REMOTE}/outbox -maxdepth 1 -type f -print -quit")
            if not backlog:
                selection = json.dumps([job["job_id"] for job in jobs if job["cohort"] != "primary"])
                seals_sha = hashlib.sha256(json.dumps(seals).encode("utf-8")).hexdigest()
                record(args.root, "all_exports_verified", counts=dict(verified))
                atomic(args.root / "all_exports_verified.json", {
                    "study": "tco_six120_a40_v1", "pod_id": args.pod_id,
                    "manifest_sha256": digest(args.root / "manifest.json"),
                    "created_epoch": time.time(), "rental_start_epoch": args.rental_start_epoch,
                    "primary_verified": verified["primary"], "diagnostics_verified": verified["diagnostic"],
                    "primary_predictions_verified": predictions["primary"],
                    "diagnostic_predictions_verified": predictions["diagnostic"],
                    "selected_diagnostics_verified": True, "controls_disposition": controls_disposition,
                    "diagnostic_selection_sha256": hashlib.sha256(selection.encode("utf-8")).hexdigest(),
                    "archive_seals_sha256": seals_sha,
                })
                return
        time.sleep(12)
    raise RuntimeError("Remote workers ended but not every terminal archive was verified")


def main(args):
    ssh, scp = commands(args)
    jobs = read(args.root / "manifest.json")["jobs"]
    pilot = [job for job in jobs if job["pilot"] and job["cohort"] == "primary"]
    if not args.reattach_pilot:
        wait_setup(args, ssh, scp)
        first = run_phase(args, ssh, "pilot", limit=5)
        if first["terminal_jobs"] < 5:
            raise RuntimeError(f"Qualification exited before five workers completed: {first}")
    _, initial = wait_scores(args, pilot[:5], 5, strict=True)
    record(args.root, "qualification_scored", jobs=[score["id"] for score in initial])
    state = run_phase(args, ssh, "pilot", attached=args.reattach_pilot)
    if state["state"] != "completed" or state["terminal_jobs"] != len(pilot):
        raise RuntimeError(f"Pilot ended early: {state}")
    terminal_forecast = inspect(args.root, args.deadline)
    gate_cutoff = min(args.deadline, time.time() + 300)
    while terminal_forecast["pilot_terminal"] < len(pilot) and time.time() < gate_cutoff:
        time.sleep(10)
        terminal_forecast = inspect(args.root, args.deadline)
    if terminal_forecast["pilot_terminal"] != len(pilot):
        raise RuntimeError("Pilot attempts did not all reach verified local storage")
    forecast, scores = wait_scores(args, pilot, terminal_forecast["pilot_completed"], strict=False)
    coverage = {(tuple(score["job"]["raster"]), score["job"]["arm"]) for score in scores}
    required = {(tuple(job["raster"]), job["arm"]) for job in pilot}
    if coverage != required:
        raise RuntimeError(f"Pilot did not qualify both raster shapes for every arm: {required - coverage}")
    if forecast["projected_primary_wall_hours"] * 1.10 > forecast["hours_until_work_deadline"]:
        raise RuntimeError(f"Pilot forecast exceeds authorized work time: {forecast}")
    record(args.root, "pilot_validated", forecast=forecast)
    state = run_phase(args, ssh, "main", watch_cost=True)
    if state["state"] != "completed":
        raise RuntimeError(f"Primary queue stopped early: {state}")
    forecast = inspect(args.root, args.deadline)
    if forecast["projected_wall_hours"] * 1.10 <= forecast["hours_until_work_deadline"]:
        state = run_phase(args, ssh, "controls", watch_cost=True)
        if state["state"] != "completed":
            raise RuntimeError(f"Controls queue stopped early: {state}")
        controls_disposition = "completed"
    else:
        jobs = [job for job in jobs if job["cohort"] == "primary"]
        controls_disposition = "skipped_budget"
        record(args.root, "controls_skipped_budget", forecast=forecast)
    record(args.root, "all_gpu_jobs_terminal", queue=state, controls_disposition=controls_disposition)
    verify_exports(args, ssh, jobs, controls_disposition)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("known_hosts", type=Path)
    parser.add_argument("deadline", type=float)
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--rental-start-epoch", type=float, required=True)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--reattach-pilot", action="store_true")
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        record(args.root, "halted", reason=str(error))
        raise
