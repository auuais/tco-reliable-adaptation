"""Run isolated frozen and Full40 predictions for the prospective depth policy."""

import argparse
from pathlib import Path
import re
from time import monotonic

from run_tco_camera_reliability_policy_noise import (
    FROZEN_WORKER, FULL_WORKER, checked_file, committed, completed, monitor_extended_attempt,
)
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


STUDY = "tco_cross_view_depth_policy_v1"
PUBLIC = ROOT / "results" / STUDY
SCRATCH = Path("E:/ResearchData/TCO/runs") / STUDY
PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
RASTER = [392, 518]
SEED = 7
TIMEOUT = 2700
METHODS = {"FrozenVGGT": (FROZEN_WORKER, "FrozenVGGT", 0), "TCO40": (FULL_WORKER, "Full40", 40)}


def load_roster(path, sites):
    roster = read(path)
    checked_file(sites, roster["source_lock_sha256"])
    source = read(sites)
    expected = [
        ("hypersim", "hypersim/{scene}/{trajectory}".format(**window), window["group"], window["frames"])
        for window in source["hypersim"]["windows"]
    ] + [
        ("arkitscenes", "arkit/{visit}/{video}".format(**window), window["site_group"], window["frames"])
        for window in source["arkitscenes"]["windows"]
    ]
    rows = roster["rooms"]
    if [(row["dataset"], row["room"], row["site_group"], row["frames"]) for row in rows] != expected:
        raise ValueError("Packet identities or order differ from the committed source roster")
    identities = set()
    slugs = set()
    for row in rows:
        slug = row["slug"]
        site = (row["dataset"], row["site_group"])
        if (not re.fullmatch(r"[a-zA-Z0-9_-]+", slug) or slug in slugs or site in identities
                or row["raster"] != RASTER or len(set(row["frames"])) != 5):
            raise ValueError(f"Invalid site or five-view packet registration: {slug}")
        identities.add(site)
        slugs.add(slug)
    return rows


def job(row, method):
    worker, arm, steps = METHODS[method]
    task = {key: row[key] for key in (
        "slug", "room", "dataset", "frames", "raster", "input_sha256", "input_file_sha256",
    )}
    return dict(task, id=f"depth_policy_{row['slug']}_{method}", method=method, arm=arm, steps=steps,
                profile="clean", seed=SEED, model_worker_sha256=sha(ROOT / worker))


def model_home(scratch, row, method, repeat=False):
    return scratch / ("repeats" if repeat else "models") / row["slug"] / method


def model_receipt(scratch, row, method, repeat=False):
    return completed(model_home(scratch, row, method, repeat), job(row, method))


def run_model(scratch, prep, row, method, retry, repeat=False, retry_timeout=TIMEOUT, retry_reason=None):
    from run_tco_courtyard_camera_local import check_device_available
    from run_tco_final_ln_local import device, docker_base, mount, utc
    from run_tco_fixed_camera_local import WEIGHTS

    task = job(row, method)
    home = model_home(scratch, row, method, repeat)
    if completed(home, task):
        return True
    previous = sorted(home.glob("attempt_*"))
    if previous and (not retry or repeat):
        print(f"Prior attempt requires explicit retry: {task['id']}", flush=True)
        return False
    timeout = retry_timeout if previous else TIMEOUT
    packet = prep / "model" / f"{row['slug']}.npz"
    checked_file(packet, row["input_file_sha256"])
    device()
    check_device_available()
    attempt = home / f"attempt_{len(previous) + 1:03d}"
    attempt.mkdir(parents=True, exist_ok=False)
    seal(attempt / "job.json", task)
    if previous:
        prior_terminal = previous[-1] / "terminal.json"
        seal(attempt / "retry.json", dict(previous_attempt=previous[-1].name,
                                         previous_terminal_sha256=sha(prior_terminal) if prior_terminal.is_file() else None,
                                         reason=retry_reason, timeout_seconds=timeout))
    name = task["id"].lower().replace("_", "-") + ("-repeat" if repeat else "")
    command = docker_base(name, gpu=True)
    position = command.index("create")
    command[command.index("--label") + 1] = f"tco.study={STUDY}"
    docker = command[:position]
    command[position:position + 1] = ["run", "--rm"]
    command += mount(WEIGHTS, "/data/checkpoints/VGGT-1B")
    command += mount(packet, "/inputs/room.npz") + mount(attempt, "/case", writable=True)
    command += [IMAGE, "python", "-B", "-u", METHODS[method][0], "--job", "/case/job.json",
                "--inputs", "/inputs/room.npz", "--out", "/case/model"]
    log = attempt / "docker.log"
    print(f"Start {task['id']}", flush=True)
    start = monotonic()
    started_at_utc = utc()
    code = monitor_extended_attempt(command, docker, name, log, attempt, timeout)
    receipt = attempt / "model" / "complete.json"
    success = code == 0 and receipt.is_file()
    seal(attempt / "terminal.json", dict(status="completed" if success else "failed", process_code=code,
                                        started_at_utc=started_at_utc, finished_at_utc=utc(),
                                        occupied_seconds=monotonic() - start, timeout_seconds=timeout,
                                        worker_log_sha256=sha(log), receipt_sha256=sha(receipt) if success else None))
    if success and not completed(home, task):
        raise ValueError(f"Completed case failed receipt verification: {task['id']}")
    print(f"{task['id']} {'complete' if success else f'failed ({code})'}", flush=True)
    return success


def repeat_rows(args, rows):
    selected = []
    for row in rows:
        decision = args.scratch / "decisions" / f"{row['slug']}.json"
        if not decision.is_file():
            raise ValueError(f"Cannot select repeats past an unsealed frozen decision: {row['slug']}")
        if not read(decision)["signal"]["camera_adapt"]:
            selected.append(row)
            if len(selected) == 2:
                break
    return selected


def main():
    from run_profiled_d1_local import host_lock
    from score_tco_cross_view_depth_policy import process_cpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "run", "score", "repeat", "repeat-score"))
    parser.add_argument("--plan", type=Path, default=ROOT / "docs/TCO_CROSS_VIEW_DEPTH_POLICY.md")
    parser.add_argument("--registration", type=Path, default=ROOT / "manifests" / f"{STUDY}.json")
    parser.add_argument("--sites", type=Path, default=ROOT / "manifests" / f"{STUDY}_sites.json")
    parser.add_argument("--threshold", type=Path, default=PUBLIC / "development_threshold.json")
    parser.add_argument("--roster", type=Path, default=PUBLIC / "fresh_packets.json")
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--prep", type=Path, default=PREP)
    parser.add_argument("--slugs", nargs="+")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--retry-timeout", type=int, default=TIMEOUT)
    parser.add_argument("--retry-reason")
    args = parser.parse_args()
    if args.retry_timeout != TIMEOUT and (
        args.retry_timeout < TIMEOUT or not args.retry or not args.slugs or not args.retry_reason
    ):
        parser.error("A longer retry requires an explicit site selection and evidence reason")
    for name in ("plan", "registration", "sites", "threshold", "roster"):
        path = getattr(args, name).resolve()
        committed(path)
        setattr(args, name, path)
    rows = load_roster(args.roster, args.sites)
    if args.action.startswith("repeat"):
        if args.slugs:
            raise ValueError("Repeat selection uses the entire immutable site order")
        rows = repeat_rows(args, rows)
    if args.slugs:
        unknown = set(args.slugs) - {row["slug"] for row in rows}
        if unknown:
            raise ValueError(f"Unregistered sites: {sorted(unknown)}")
        rows = [row for row in rows if row["slug"] in args.slugs]
    if args.action == "status":
        for row in rows:
            state = {method: bool(model_receipt(args.scratch, row, method)) for method in METHODS}
            state["decision"] = (args.scratch / "decisions" / f"{row['slug']}.json").is_file()
            state["score"] = (PUBLIC / "cells" / f"{row['slug']}.json").is_file()
            print(row["slug"], state)
        return
    if args.action in ("score", "repeat-score"):
        for row in rows:
            process_cpu(args.action, args, row)
        return
    with host_lock():
        for row in rows:
            if args.action == "repeat":
                if model_receipt(args.scratch, row, "TCO40"):
                    process_cpu("decision", args, row)
                    run_model(args.scratch, args.prep, row, "TCO40", retry=False, repeat=True)
                continue
            retry = dict(retry=args.retry, retry_timeout=args.retry_timeout, retry_reason=args.retry_reason)
            if run_model(args.scratch, args.prep, row, "FrozenVGGT", **retry):
                process_cpu("decision", args, row)
                run_model(args.scratch, args.prep, row, "TCO40", **retry)


if __name__ == "__main__":
    main()
