"""Run the registered matched-spacing study on the local RTX 3080."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import run_tco_six120 as local
from tco_final_ln_protocol import IMAGE, ROOT, read, sha
from tco_six120_protocol import BUDGET_SECONDS, CLEANUP_SECONDS, require, token


STUDY = "tco_matched_spacing_v1"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
SCRATCH = Path("E:/ResearchData/TCO/runs/five_view_spacing_3080_v1")
PACKETS = SCRATCH / "inputs"
WORKERS = {
    "FrozenVGGT": "scripts/run_tco_spacing_frozen.py",
    "TCO10": "scripts/run_tco_fixed_camera.py",
    "TCO40": "scripts/tco_frontier_40step_worker.py",
}
ARMS = {"FrozenVGGT": ("FrozenVGGT", 0), "TCO10": ("Full10", 10), "TCO40": ("Full40", 40)}


def build_jobs(record, windows):
    spacings = tuple((name, record["spacing_frames"][name]) for name in ("short", "medium", "long"))
    recordings = record["recordings"]
    require(len(recordings) == len(set(recordings)) == 4, "Expected four distinct recordings")
    require(dict(spacings) == {"short": 4, "medium": 20, "long": 80}, "Unexpected spacing roster")
    lookup = {(window["recording"], window["stride_frames"]): window for window in windows}
    require(len(windows) == len(lookup) == len(spacings)*len(recordings), "Incomplete or duplicate window roster")
    jobs = []
    for index, recording in enumerate(recordings):
        offset = index % len(spacings)
        for spacing, stride in spacings[offset:] + spacings[:offset]:
            window = lookup[recording, stride]
            slug = window["id"]
            center = record["center_frame"]
            frames = [center + position*stride for position in range(-2, 3)]
            require(token(slug) and window["center_frame_id"] == center and window["frame_ids"] == frames and
                    window["temporal_span_frames"] == 4*stride, f"Changed spacing or frame order for {slug}")
            adaptation_order = ("TCO10", "TCO40") if len(jobs)//3 % 2 == 0 else ("TCO40", "TCO10")
            base = dict(slug=slug, recording=recording, spacing=spacing, room=recording,
                        frames=frames, dataset="7scenes", cohort="7scenes", batch="fresh", profile="clean",
                        phase="spacing", seed=record["seed"], raster=record["raster_hw"],
                        center_frame_id=center, stride_frames=stride, temporal_span_frames=4*stride,
                        input_sha256=window["input_sha256"], input_file_sha256=window["input_file_sha256"])
            for method in ("FrozenVGGT", *adaptation_order):
                arm, steps = ARMS[method]
                jobs.append(dict(base, id=f"spacing_{slug}_{method}", deployment=method, method=method,
                                 arm=arm, steps=steps, readout_update=steps,
                                 model_worker_sha256=sha(ROOT / WORKERS[method])))
    return jobs


def verify_record(record):
    require(record["study"] == STUDY and record["seed"] == 7 and record["learning_rate"] == 0.0003 and
            record["center_frame"] == 250 and record["raster_hw"] == [392, 518] and
            record["arms"] == ["FrozenVGGT", "FrozenSupplied", "TCO10", "TCO40"] and
            record["occupied_limit_seconds"] == BUDGET_SECONDS and
            record["teardown_reserve_seconds"] == CLEANUP_SECONDS, "Changed registered execution contract")
    input_manifest = ROOT / record["input_manifest"]
    jobs = build_jobs(record, read(input_manifest)["windows"])
    return input_manifest, jobs


def require_published(*paths):
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        remote = subprocess.check_output(["git", "rev-parse", f"origin/main:{relative}"], cwd=ROOT, text=True).strip()
        actual = subprocess.check_output(["git", "hash-object", "--", relative], cwd=ROOT, text=True).strip()
        require(remote == actual, f"Working file differs from origin/main: {relative}")


def verify_runtime(record):
    runtime = record["runtime"]
    require(runtime["docker_image"] == IMAGE and runtime["cap_mib"] == record["allocated_cap_mib"] and
            runtime["checkpoint_sha256"] == record["checkpoint_sha256"] and
            runtime["upstream_commit"] == record["upstream_tco_commit"], "Runtime conflicts with registration")
    for path, expected in record.get("normalized_text_pins", {}).items():
        canonical = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(canonical).hexdigest() == expected, f"Source text changed: {path}")
    return local.gpu.verify_runtime(record)


def precheck(record):
    with local.frontier.host_lock(), patch.object(local.gpu, "MANIFEST", REGISTER):
        quiet = local.frontier.observe_quiet()
        verified = verify_runtime(record)
        name = "tco-matched-spacing-cpu-precheck"
        command = local.docker_base(name, False)
        index = command.index("create")
        command[index:index+1] = ["run", "--rm"]
        probe = ("import sys; sys.path.insert(0, 'scripts'); import torch; "
                 "import run_tco_spacing_frozen, tco_frontier_40step_worker; "
                 "assert not torch.cuda.is_available(); "
                 "print(torch.__version__, torch.version.cuda)")
        result = subprocess.check_output(command + [IMAGE, "python", "-B", "-u", "-c", probe],
                                         cwd=ROOT, text=True, timeout=90)
        worker = record["runtime"]["worker_runtime"]
        require(result.strip().splitlines()[-1] == f"{worker['torch']} {worker['cuda']}",
                "Unexpected offline worker software")
    print(json.dumps(dict(runtime=verified, quiet=quiet, worker=result.strip()), indent=2))


def attempt_dir(job, number):
    return SCRATCH / "cases" / job["dataset"] / job["id"] / f"attempt{number:02d}"


def get_terminal(job, number):
    directory = attempt_dir(job, number)
    terminal = directory / "terminal.json"
    if not directory.exists():
        return None
    require(terminal.is_file(), f"Interrupted or active attempt requires recovery: {directory}")
    result = read(terminal)
    require(result["id"] == job["id"] and read(directory / "job.json") == job,
            f"Changed job or terminal receipt: {directory}")
    require(result["stopped"], f"Owned container requires recovery before relaunch: {directory}")
    if result["status"] == "completed":
        model = directory / "model"
        receipt = read(model / "complete.json")
        require(sha(model / "complete.json") == result["complete_sha256"] and
                all(receipt.get(key) == value for key, value in job.items()) and
                receipt["completed_adam_updates"] == job["steps"] and
                receipt["active_counts"] == [384]*job["steps"] and receipt["cap_mib"] == 8960 and
                len(receipt["view_permutations"]) == job["steps"] and
                sha(model / "prediction.npz") == receipt["predictions_sha256"] and
                sha(model / "readouts.npz") == receipt["readouts_sha256"], f"Invalid model receipt: {directory}")
    return result


def launch(job, number, input_manifest, runtime):
    # The enclosing six120 launcher uses name-derived ownership and bounded cleanup.
    # Reusing its exact watchdog preserves all deadline and phase semantics.
    with patch.multiple(local, PRIVATE=SCRATCH, STUDY=STUDY, REGISTER=REGISTER, WORKERS=WORKERS,
                        shard_path=lambda _: input_manifest, attempt_dir=lambda current: attempt_dir(current, number)):
        status, cleanup_error = local.run_attempt(job, {"packets": PACKETS.as_posix()}, runtime)
    get_terminal(job, number)
    if cleanup_error:
        raise RuntimeError(f"Cleanup required for {job['id']}: {cleanup_error}")
    return status


def run(record, jobs, input_manifest, limit):
    require_published(REGISTER, input_manifest, ROOT / "scripts/run_tco_spacing_3080.py",
                      *(ROOT / worker for worker in WORKERS.values()))
    with local.frontier.host_lock(), patch.object(local.gpu, "MANIFEST", REGISTER):
        local.frontier.observe_quiet()
        runtime = verify_runtime(record)
        for job in jobs:
            packet = PACKETS / "model" / (job["slug"] + ".npz")
            require(sha(packet) == job["input_file_sha256"], f"Changed packet: {packet}")
        started = 0
        for job in jobs:
            if (SCRATCH / "PAUSE").exists() or (limit is not None and started >= limit):
                break
            first = get_terminal(job, 1)
            if first is not None and (first["status"] != "infrastructure_error" or get_terminal(job, 2)):
                continue
            number = 2 if first else 1
            if number == 2:
                require(not (SCRATCH / "scores").exists(), "Scoring has already begun")
            status = launch(job, number, input_manifest, runtime)
            started += 1
            if status == "infrastructure_error" and number == 1 and (limit is None or started < limit):
                require(not (SCRATCH / "scores").exists(), "Scoring has already begun")
                status = launch(job, 2, input_manifest, runtime)
                number = 2
                started += 1
            if status == "infrastructure_error" and number == 2:
                raise RuntimeError(f"Repeated infrastructure failure for {job['id']}; inspect the preserved receipts")
            if status == "method_error":
                raise RuntimeError(f"Unexpected model error for {job['id']}; inspect the preserved receipt")


def status_rows(jobs):
    rows = []
    for job in jobs:
        attempts = []
        for number in (1, 2):
            directory = attempt_dir(job, number)
            if not directory.exists():
                continue
            terminal = directory / "terminal.json"
            if terminal.is_file():
                attempts.append(dict(read(terminal), attempt=number, terminal_sha256=sha(terminal)))
            else:
                attempts.append(dict(status="active", attempt=number))
        rows.append(dict(job, attempts=attempts, status=attempts[-1]["status"] if attempts else "pending"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "precheck", "run", "status"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    record = read(REGISTER)
    input_manifest, jobs = verify_record(record)
    if args.action == "plan":
        print(json.dumps(jobs, indent=2))
    elif args.action == "precheck":
        precheck(record)
    elif args.action == "run":
        run(record, jobs, input_manifest, args.limit)
    else:
        rows = status_rows(jobs)
        for row in rows:
            terminal = row["attempts"][-1] if row["attempts"] else {}
            print(row["recording"], row["spacing"], row["method"], row["status"], terminal.get("occupied_seconds"))
        print(dict(Counter(row["status"] for row in rows)))


if __name__ == "__main__":
    main()
