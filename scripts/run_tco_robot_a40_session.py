"""Supervise one already-staged A40 experiment on Linux. No cloud provisioning."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from queue import Empty, Queue
import re
import signal
import subprocess
import sys
from threading import Thread
import time
from zipfile import BadZipFile, ZipFile


REPO = Path(__file__).resolve().parents[1]
RESIDENT = "scripts/tco_robot_resident_worker.py"
CACHE = "scripts/tco_robot_projection_runner.py"
STREAM = "scripts/tco_robot_stream_gpu.py"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def checked_path(root, argument):
    check(argument.startswith("@RUN@/"), f"Unregistered run path: {argument}")
    path = (root / argument[6:]).resolve()
    check(path.is_relative_to(root), "Run path escapes staging root")
    return path


def session_inputs(root, session):
    args = session["argv"]
    check(args[0] == "python" and args[1] in (RESIDENT, CACHE, STREAM), "Unexpected worker")
    script = args[1]
    args = [str(checked_path(root, arg)) if arg.startswith("@RUN@/") else arg for arg in args]
    out = Path(args[-1] if script == CACHE else args[args.index("--out") + 1])
    check(out.is_relative_to(root / "outputs") and not out.exists(), "Output must be a fresh staging directory")
    if script == CACHE:
        check(args[2] == "run", "Only a registered GPU session is supported")
        plan = read(Path(args[3]))
    elif script == RESIDENT:
        plan = read(Path(args[args.index("--plan") + 1]))
    else:
        plan = read(Path(args[args.index("--input-registry") + 1]))
    jobs = [w["job"] for w in plan["windows"]]
    if script == STREAM:
        check(len(jobs) == 3 and args[args.index("--device-profile") + 1] == session["profile"],
              "Streaming sources or device changed")
        jobs = [dict(jobs[0], event_id=f"warmup/{jobs[0]['id']}")] + [
            dict(job, event_id=f"block_{block}/{job['id']}") for block in range(4) for job in jobs]
        check([w["id"] for w in session["windows"]] == [j["event_id"] for j in jobs],
              "Stream markers differ from the scheduled ABBA sequence")
    else:
        check(plan["device_profile"] == session["profile"], "Worker device profile differs")
        check([w["id"] for w in session["windows"]] == [j["id"] for j in jobs], "Worker window order differs")
        if script == CACHE:
            check(plan["mode"] == session["mode"] and plan["scope"] == session["scope"], "Cache protocol differs")
            check([w["budget_mib"] for w in session["windows"]] == [w["budget_mib"] for w in plan["windows"]],
                  "Cache budgets differ")
        else:
            check(plan["arm"] == session["arm"], "Resident arm differs")
    check(len(jobs) == len(session["windows"]), "Registered window count differs")
    return [sys.executable, "-u", str(REPO / script), *args[2:]], script, jobs, plan, out


def supervise(command, events, rows, log, cutoff):
    """Read worker markers without blocking the parent watchdog inside CUDA or on a quiet worker."""
    phase, active, index = "initialization", None, 0
    deadline = time.monotonic() + 180
    error = None
    queue = Queue()
    process = subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               start_new_session=True)

    def forward_lines():
        try:
            for line in process.stdout:
                queue.put(line)
        finally:
            queue.put(None)

    Thread(target=forward_lines, daemon=True).start()
    try:
        while True:
            seconds = min(deadline - time.monotonic(), cutoff - time.time())
            if seconds <= 0:
                error = "UTC cutoff" if time.time() >= cutoff else f"{phase} watchdog"
                break
            try:
                raw = queue.get(timeout=min(1, seconds))
            except Empty:
                continue
            if raw is None:
                # A process may close stdout while it continues to run.
                if process.poll() is not None:
                    break
                queue.put(None)
                time.sleep(min(.05, seconds))
                continue
            log.write(raw)
            line = raw.decode("utf-8", errors="replace").strip().split()
            if not line or line[0] not in ("window_begin", "window_compute_end", "window_end"):
                continue
            if len(line) < 2 or index >= len(events) or line[1] != events[index]:
                error = f"unexpected marker: {' '.join(line)}"
                break
            if line[0] == "window_begin" and active is None:
                active = index
                rows[index]["began_utc"] = utc()
                phase, deadline = "window", time.monotonic() + 210
            elif line[0] == "window_compute_end" and active == index and phase == "window":
                rows[index]["compute_ended_utc"] = utc()
                phase, deadline = "export", time.monotonic() + 180
            elif line[0] == "window_end" and active == index:
                rows[index]["ended_utc"] = utc()
                index += 1
                active = None
                phase = "export" if index == len(events) else "between windows"
                deadline = time.monotonic() + 180
            else:
                error = f"out-of-order marker: {' '.join(line)}"
                break
    except BaseException:
        if active is not None:
            rows[active].update(status="incomplete", detail="Supervisor interrupted")
        raise
    finally:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()
        process.stdout.close()
    if error and active is not None:
        status = {"UTC cutoff": "budget_cutoff", "window watchdog": "timeout",
                  "export watchdog": "export_timeout"}.get(error, "failed")
        rows[active].update(status=status, detail=error)
    return dict(returncode=process.returncode, last_phase=phase, stop_reason=error)


def check_native(row, job, session):
    check(row["id"] == job["id"] and row["input_sha256"] == job["input_sha256"]
          and row["arm"] == session["arm"] and row["device_profile"] == session["profile"]
          and "A40" in row["gpu"] and row["completed_adam_updates"] == 10 and row["seed"] == 7
          and math.isclose(row["lora_lr"], .0003) and row["readout"] == "native"
          and row["initial_optimizer_states"] == 0 and row["frozen_state_restored"]
          and 0 < row["peak_allocated"] <= row["peak_reserved"] <= row["cap_bytes"], "Invalid model receipt")


def archive_has(path, keys):
    with ZipFile(path) as archive:
        for key in keys:
            check(archive.getinfo(key + ".npy").file_size > 0, f"Empty {key} array in {path.name}")


def failure_status(error):
    if error.get("status") == "resource_gated":
        return "resource_gated"
    return {"OutOfMemoryError": "oom", "WindowTimeout": "timeout"}.get(error.get("error_type"), "failed")


def receipt(out, script, session, window, job, plan):
    if script == STREAM:
        phase = job["event_id"].split("/")[0]
        path = out / ("startup.json" if phase == "warmup" else phase + ".json")
        if not path.is_file() and (out / "failed_window.json").is_file():
            failure = read(out / "failed_window.json")
            if failure["id"] == job["event_id"]:
                return failure_status(failure), failure
        block = read(path)
        if phase == "warmup":
            block = block["excluded_warmup"]
        else:
            index = int(phase.split("_")[1])
            check(block["block"] == index and block["policy"] == ("lookahead_1" if index in (1, 2) else "serial"),
                  "Streaming policy differs")
            archive_has(out / f"{phase}_{job['slug']}.npz", ["canonical"])
        matches = [w for w in block["windows"] if w["slug"] == job["slug"] and w["input_sha256"] == job["input_sha256"]]
        check(len(matches) == 1, "Missing or repeated stream receipt")
        check_native(matches[0]["consumer_receipt"], job, session)
        return "completed", None
    directory = out / job["id"]
    for name in ("projection_failed.json", "failed.json"):
        if (directory / name).is_file():
            error = read(directory / name)
            return failure_status(error), error
    model = read(directory / "complete.json")
    check_native(model, job, session)
    archive_has(directory / "prediction.npz", ["canonical"])
    if script == CACHE:
        proof = read(directory / "projection.json")
        budget = window["budget_mib"]
        check(proof["status"] == "completed" and proof["id"] == job["id"] and proof["mode"] == plan["mode"]
              and proof["budget_mib"] == budget and proof["output_sha256"] == model["output_sha256"],
              "Projection receipt differs")
        if plan["mode"] == "diagnostic":
            observations = proof["projection_policy"]["candidates"]
            check(len({row["key"] for row in observations}) == len(observations) == 192
                  and all(row["replayed"] and row["bytes"] > 0 and row["replay_cuda_ms"] > 0
                          for row in observations), "Incomplete projection diagnostic")
        if budget:
            policy = proof["projection_policy"]
            keys = sorted(plan["projection_plans"][str(budget)]["plan"])
            check(keys and len(keys) == len(set(keys)) and policy["plan"] == keys and policy["scope"] == session["scope"]
                  and len(policy["updates"]) == 10 and policy["budget_bytes"] == budget * 2**20,
                  "Projection plan changed")
            for step in policy["updates"]:
                check(step["hits"] == keys and step["saved"] == keys and 0 < step["retained_bytes"] <= budget * 2**20,
                      "Unqualified projection replay")
                if plan["mode"] == "verify":
                    check(step["exact_replay_values"] == len(keys), "Missing exact projection comparisons")
            if plan["mode"] == "verify":
                archive_has(directory / "signed_gradients.npz", ["names", "update_1", "update_10"])
    return "completed", None


def execute(root, target, cutoff):
    import fcntl
    from plan_tco_robot_a40 import build

    schedule = root / "plans/schedule.json"
    digest = hashlib.sha256(schedule.read_bytes()).hexdigest()
    spec = read(schedule)
    check(spec.get("schema", spec.get("schema_version")) == 1, "Unknown schedule schema")
    check(str(root) == spec["remote_root"], "Staged path differs from the registered remote root")
    expected, workers, _ = build(PurePosixPath(spec["remote_root"]))
    check(spec == expected, "Staged schedule differs from the registered study")
    sessions = {s["id"]: s for s in spec["sessions"]}
    check(len(sessions) == len(spec["sessions"]) and all(re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in sessions),
          "Invalid or duplicate session IDs")
    session = sessions[target]
    command, script, jobs, plan, output = session_inputs(root, session)
    name = "stream-inputs.json" if script == STREAM else f"{target}.json"
    check(plan == workers[name], "Staged worker plan differs from its registration")
    ledger = root / "ledger"
    ledger.mkdir(exist_ok=True)
    ledger_path = ledger / f"{target}.json"
    with (ledger / ".gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(not ledger_path.exists(), "An attempt already exists for this session")
        for key in session["prerequisites"]:
            check(key in sessions, "Unknown prerequisite session")
            previous = read(ledger / (key + ".json"))
            check(previous["status"] == "completed" and previous["schedule_sha256"] == digest,
                  f"Prerequisite {key} has no qualifying complete ledger")
        check(time.time() < cutoff, "The UTC cutoff has passed")
        rows = [dict(window, status="not_observed") for window in session["windows"]]
        entry = dict(session_id=target, profile=session["profile"], schedule_sha256=digest, started_utc=utc(),
                     cutoff_utc=datetime.fromtimestamp(cutoff, timezone.utc).isoformat(), windows=rows, status="incomplete")
        with ledger_path.open("x", encoding="utf-8") as handle:
            json.dump(entry, handle, indent=2)
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            events = [job.get("event_id", job["id"]) for job in jobs]
            with (ledger / f"{target}.log").open("xb", buffering=0) as log:
                entry.update(supervise(command, events, rows, log, cutoff))
            for row, job in zip(rows, jobs, strict=True):
                if "began_utc" not in row or row["status"] != "not_observed":
                    continue
                try:
                    status, detail = receipt(output, script, session, row, job, plan)
                    row["status"] = status if status != "completed" or "ended_utc" in row else "incomplete"
                    if detail:
                        row["detail"] = detail
                except (ValueError, OSError, KeyError, TypeError, RuntimeError, EOFError, BadZipFile) as exc:
                    row.update(status="incomplete", detail=str(exc))
            if entry["returncode"] == 0 and not entry["stop_reason"] and all(r["status"] == "completed" for r in rows):
                if script == STREAM:
                    final = read(output / "complete.json")
                    check(len(final["paired_makespan_reductions"]) == 2 and len(final["paired_maps"]) == 2
                          and all(len(block) == 3 for block in final["paired_maps"]), "Missing ABBA completion check")
                entry["status"] = "completed"
        except BaseException as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["finished_utc"] = utc()
            temp = ledger_path.with_suffix(".final.tmp")
            with temp.open("x", encoding="utf-8") as handle:
                json.dump(entry, handle, indent=2, allow_nan=False)
                handle.write("\n")
            temp.replace(ledger_path)
    return entry["status"] == "completed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("session_id")
    parser.add_argument("--execute", required=True, action="store_true")
    parser.add_argument("--cutoff-utc", required=True, help="Absolute UTC deadline, e.g. 2030-01-01T12:00:00Z")
    args = parser.parse_args()
    cutoff = datetime.fromisoformat(args.cutoff_utc.replace("Z", "+00:00"))
    if cutoff.utcoffset() != timezone.utc.utcoffset(None) or not sys.platform.startswith("linux"):
        parser.error("A Linux worker and an explicit UTC deadline (+00:00 or Z) are required")
    def terminate(_signum, _frame):
        raise KeyboardInterrupt("Supervisor received SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    sys.exit(0 if execute(args.run_root.resolve(), args.session_id, cutoff.timestamp()) else 1)
