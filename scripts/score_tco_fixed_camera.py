"""Score sealed five-view GPU predictions with isolated CPU reference access."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path
import subprocess
import tempfile
import time
from uuid import uuid4

from lock_tco_fixed_camera import FRESH_PREP, MANIFEST, PREP, PRIVATE, PUBLIC, STUDY
from run_tco_fixed_camera_local import terminal_rows
from tco_final_ln_protocol import IMAGE, read, seal, sha


def metric(points, images, surface, mask, seed):
    import numpy as np
    import torch
    from run_experiment import evaluate
    from run_tco_courtyard_camera import seed_model

    if points.dtype != np.float32 or points.shape != surface.shape or not np.isfinite(points).all():
        raise ValueError("Invalid FP32 point map")
    seed_model(seed)
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        scores = evaluate(points, dict(images=torch.from_numpy(images), pointclouds=surface, valid_mask=mask),
                          Path(folder))
    if scores["valid_points"] != int(mask.sum()):
        raise ValueError("Evaluation support changed")
    if not all(math.isfinite(scores[key]) and scores[key] > 0
               for key in ("accuracy_mean_m", "completeness_mean_m")):
        raise ValueError("Invalid directed surface distance")
    return dict(accuracy_mm=1000 * scores["accuracy_mean_m"],
                completeness_mm=1000 * scores["completeness_mean_m"],
                valid_points=scores["valid_points"], emitted_points=int(mask.size),
                protocol=scores["protocol"], scoring_seconds=time.monotonic() - started)


def score(task):
    import numpy as np
    import torch
    from run_tco_frozen_prefix import signature

    if torch.cuda.is_available():
        raise RuntimeError("Scoring must run on CPU")
    job = task["job"]
    identifier = job["id"]
    directory = Path("/cases") / task["path"] / "model"
    receipt_path = directory / "complete.json"
    receipt = read(receipt_path)
    if sha(receipt_path) != task["receipt_sha256"] or any(receipt.get(key) != value for key, value in job.items()):
        raise ValueError(f"Model receipt disagrees with registered case {identifier}")
    if (receipt["rental_compute_usd"] != 0 or receipt["completed_adam_updates"] != job["steps"]
            or receipt["cap_mib"] != 8960 or receipt["runtime"]["gpu"] != "NVIDIA GeForce RTX 3080"):
        raise ValueError(f"Model receipt is outside the registered run limits: {identifier}")

    prepared = Path("/fresh") if job["batch"] == "fresh" else Path("/prepared")
    model = prepared / "model" / f'{job["slug"]}.npz'
    reference = prepared / "reference" / f'{job["slug"]}.npz'
    if sha(model) != job["input_file_sha256"] or sha(reference) != job["reference_file_sha256"]:
        raise ValueError("Registered packets changed")
    with np.load(model, allow_pickle=False) as packet, np.load(reference, allow_pickle=False) as truth:
        images, poses, intrinsics = packet["images"], packet["extrs"], packet["intrs"]
        surface, mask = truth["pointclouds"], truth["valid_mask"]
    if signature(dict(rgb=images, poses=poses, intrinsics=intrinsics)) != job["input_sha256"] or (
            signature(dict(surface=surface, mask=mask)) != job["reference_sha256"]):
        raise ValueError("Decoded inputs differ from the registration")
    if (mask.dtype != np.bool_ or mask.shape != surface.shape[:-1] or not mask.reshape(5, -1).any(axis=1).all()
            or not np.isfinite(surface[mask]).all() or images.shape != (5, 3, *job["raster"])):
        raise ValueError("Invalid scoring support")

    prediction = directory / "prediction.npz"
    readouts = directory / "readouts.npz"
    if sha(prediction) != receipt["predictions_sha256"] or sha(readouts) != receipt["readouts_sha256"]:
        raise ValueError("A sealed prediction changed")
    with np.load(prediction, allow_pickle=False) as arrays:
        if receipt["output_sha256"] != signature(dict(arrays)):
            raise ValueError("Named primary prediction arrays changed")
        primary = arrays["canonical"]
    primary_key = "supplied" if job["arm"].startswith("Fixed") else "native"
    base = {key: job[key] for key in ("dataset", "room", "frames", "seed", "arm", "steps", "cohort",
                                     "phase", "batch", "input_sha256", "reference_sha256")}
    base.update(id=identifier, status="completed",
                model_receipt_sha256=task["receipt_sha256"], predictions_sha256=receipt["predictions_sha256"],
                readouts_sha256=receipt["readouts_sha256"], rental_compute_usd=0,
                completed_adam_updates=receipt["completed_adam_updates"],
                view_permutations=receipt["view_permutations"], cache=receipt["cache"],
                initial_scale=receipt["initial_scale"], scalar_trajectory=receipt["scalar_trajectory"],
                scalar_gradient_trajectory=receipt["scalar_gradient_trajectory"],
                valid_fraction_per_view=receipt["valid_fraction_per_view"],
                confidence_per_view=receipt["confidence_per_view"])
    resource_keys = ("scene_seconds", "peak_allocated", "peak_reserved")

    rows = []
    with np.load(readouts, allow_pickle=False) as outputs:
        if receipt["readouts_array_sha256"] != signature(dict(outputs)):
            raise ValueError("Named diagnostic prediction arrays changed")
        points_by_readout = {primary_key: primary}
        for key in ("native", "supplied", "shared_s0"):
            name = f"canonical_{key}"
            if name in outputs.files:
                if key in points_by_readout and not np.array_equal(outputs[name], primary):
                    raise ValueError("Primary and diagnostic reconstructions disagree")
                points_by_readout[key] = outputs[name]
        if "supplied" not in points_by_readout:
            raise ValueError("Registered supplied readout is missing")
        for key, points in points_by_readout.items():
            observation = dict(base, readout=key, **metric(points, images, surface, mask, job["seed"]))
            if key == primary_key:
                timings = [receipt[item] for item in resource_keys]
                observation["cold_seconds"] = receipt["cold_seconds"]
            elif key == "supplied":
                timings = [receipt["supplied_" + item] for item in resource_keys]
                observation["cold_seconds"] = receipt["cold_seconds"] - receipt["scene_seconds"] + timings[0]
            else:
                timings = [None, None, None]
            if timings[0] is not None:
                if not (0 < timings[0] and 0 < timings[1] <= receipt["cap_bytes"] and timings[1] <= timings[2]):
                    raise ValueError("Unregistered timed resource values")
                observation.update(scene_seconds=timings[0], peak_allocated_bytes=timings[1],
                                   peak_reserved_bytes=timings[2])
            rows.append(observation)
    return rows


def score_and_seal(task, mode):
    target = Path("/scores") / mode / (task["job"]["id"] + ".json")
    if not target.is_file():
        observations = score(task)
        seal(target, dict(rows=observations, receipt_sha256=task["receipt_sha256"]))
        print(mode, task["job"]["id"], flush=True)


def inside(independent):
    mode = "independent" if independent else "first"
    tasks = read(Path("/scoring_plan.json"))["tasks"]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        for future in [pool.submit(score_and_seal, task, mode) for task in tasks]:
            future.result()


def launch(tasks, independent):
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import docker_base, mount

    mode = "independent" if independent else "first"
    destination = PRIVATE / "scores"
    destination.mkdir(parents=True, exist_ok=True)
    pending = [task for task in tasks if not (destination / mode / (task["job"]["id"] + ".json")).is_file()]
    if not pending:
        return
    name = "tco-fixed-score-" + uuid4().hex[:12]
    logs = PRIVATE / "scoring" / name
    plan = logs / "plan.json"
    seal(plan, dict(tasks=pending))
    cmd = docker_base(name)
    cmd[cmd.index("--label") + 1] = f"tco.study={STUDY}"
    cmd[cmd.index("--cpus") + 1] = "6"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        cmd[cmd.index(key + "=3")] = key + "=2"
    cmd[cmd.index("create")] = "run"
    cmd.insert(cmd.index("run") + 1, "--rm")
    cmd += mount(plan, "/scoring_plan.json") + mount(PREP, "/prepared")
    if any(task["job"]["batch"] == "fresh" for task in pending):
        cmd += mount(FRESH_PREP, "/fresh")
    cmd += mount(PRIVATE / "cases", "/cases") + mount(destination, "/scores", True)
    cmd += [IMAGE, "python", "-B", "-u", "scripts/score_tco_fixed_camera.py", "--inside"]
    if independent:
        cmd.append("--independent")
    with host_lock(), (logs / "stdout.log").open("wb") as log:
        try:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180 + 360 * len(pending))
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)


def release(fresh=False):
    if fresh:
        roster_path = MANIFEST.with_name(MANIFEST.stem + "_fresh.json")
        nominee_path = PUBLIC / "fresh_nominee.json"
        roster = read(roster_path)
        if roster["registration_sha256"] != sha(MANIFEST) or roster["nominee_sha256"] != sha(nominee_path):
            raise ValueError("Fresh cohort registration differs")
        jobs = roster["jobs"]
    else:
        jobs = [job for job in read(MANIFEST)["jobs"] if job["phase"] != "engineering"]
    rows, tasks = [], []
    by_arm = {}
    for job in jobs:
        attempts = terminal_rows(job)
        latest = attempts[-1][1] if attempts else {}
        path = attempts[-1][0] if attempts else None
        status = latest.get("status", "pending")
        if status == "completed":
            task = dict(job=job, path=path.relative_to(PRIVATE / "cases").as_posix(),
                        receipt_sha256=latest["complete_sha256"])
            tasks.append(task)
            key = (job["cohort"], job["dataset"], job["arm"], job["phase"])
            by_arm.setdefault(key, task)
        else:
            keys = ("id", "dataset", "room", "frames", "seed", "arm", "steps",
                    "cohort", "phase", "batch", "input_sha256", "reference_sha256")
            row = {k: job[k] for k in keys}
            row.update(status=status, readout="supplied" if job["arm"].startswith("Fixed") else "native")
            if path:
                row["terminal_sha256"] = sha(path / "terminal.json")
                row["attempt"] = latest["attempt"]
            rows.append(row)

    launch(tasks, independent=False)
    launch(list(by_arm.values()), independent=True)
    repeats = {task["job"]["id"] for task in by_arm.values()}
    orders = {}
    for task in tasks:
        identifier = task["job"]["id"]
        location = PRIVATE / "scores" / "first" / (identifier + ".json")
        first = read(location)
        if first["receipt_sha256"] != task["receipt_sha256"]:
            raise ValueError("Score does not correspond to the completed attempt")
        job = task["job"]
        key = (job["dataset"], job["room"], job["seed"])
        order = first["rows"][0]["view_permutations"]
        previous = orders.get(key, [])
        overlap = min(len(previous), len(order))
        if len(order) != job["steps"] or previous[:overlap] != order[:overlap]:
            raise ValueError(f"Seeded paired view order differs for {identifier}")
        if len(order) > len(previous):
            orders[key] = order
        if identifier in repeats:
            other = read(PRIVATE / "scores" / "independent" / location.name)
            audited = {row["readout"]: row for row in other["rows"]}
            if other["receipt_sha256"] != task["receipt_sha256"]:
                raise ValueError("Independent score diverged in provenance")
            for row in first["rows"]:
                audit = audited[row["readout"]]
                delta = max(abs(audit[key] - row[key]) for key in ("accuracy_mm", "completeness_mm"))
                row["independent_rescore_max_abs_mm"] = delta
                if delta > 0.0001 or audit["valid_points"] != row["valid_points"]:
                    raise ValueError(f"Independent replay drift for {identifier}")
        for row in first["rows"]:
            verified = terminal_rows(job)
            model = verified[-1][0] / "model" / "complete.json"
            receipt = read(model)
            attempts = [dict(status=terminal["status"], wall_seconds=terminal["wall_seconds"],
                             terminal_sha256=sha(path / "terminal.json")) for path, terminal in verified]
            rows.append(dict(row, score_sha256=sha(location), attempts=attempts,
                             allocation_retries=receipt["allocation_retries"], oom_count=receipt["oom_count"]))

    # Intermediate releases are snapshots of the immutable job and score records.
    record = dict(study=STUDY, registration_sha256=sha(MANIFEST), rows=rows, rental_compute_usd=0)
    if fresh:
        record.update(fresh_manifest_sha256=sha(roster_path), nominee_sha256=sha(nominee_path))
    target = PUBLIC / ("fresh_rows.json" if fresh else "gpu_rows.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_suffix(".tmp")
    staging.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(target)
    print(f"{len(tasks)} model jobs scored with {len(repeats)} repeat CPU checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", action="store_true")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    arguments = parser.parse_args()
    if arguments.inside:
        inside(arguments.independent)
    else:
        release(arguments.fresh)
