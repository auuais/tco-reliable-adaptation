"""Validate incoming SIX120 A40 attempts and replay the registered scorer on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from tco_final_ln_protocol import IMAGE, ROOT, read, sha


WORK = Path("E:/ResearchData/TCO/runs/tco_six120_a40_v1")
ARCHIVE = WORK.with_name("tco_six120_frozen_native_both_uncached_v1")
STUDY = "tco_six120_forty_v1"
REGISTER = ROOT / "manifests" / (STUDY + ".json")
LEDGER = ROOT / "results" / STUDY / "completion_only/public/attempts_and_selection.json"
PUBLIC = ROOT / "results/tco_six120_a40_v1"
PILOT = {
    "argoverse2": "av2__d5d6f11c_3026_3e0e_9d67_c111233e22de",
    "arkitscenes": "arkit__421845__42444953__224995154",
    "kitti": "kitti__2011_09_30_drive_0016",
    "scenenn": "scenenn__521",
    "sun3d": "sun3d__brown_cogsci_1__brown_cogsci_1__seq-01__0",
    "tum_rgbd": "tum_rgbd__freiburg3_large_cabinet__w04",
}
ARMS = ("FrozenVGGT", "TCO10", "TCO40", "PackedStorage10", "PackedStorage40")
RATES = (.0003, .001)
RESOURCES = ("scene_seconds", "cold_seconds", "occupied_seconds", "peak_allocated", "peak_reserved")
ENDPOINTS = ("accuracy_mm", "completeness_mm")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def publish(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def roster():
    registration = read(REGISTER)
    ledger = read(LEDGER)["datasets"]
    rows, pools = {}, {}
    for dataset, group in registration["groups"].items():
        shard_path = ROOT / "manifests/tco_six120_v1" / f"{dataset}.json"
        require(sha(shard_path) == group["original_shard"]["sha256"], f"Registered shard changed {dataset}")
        shard = read(shard_path)
        schedule = [window for window, _ in group["schedule"]]
        require(schedule == [window for window, _ in shard["schedule"]], f"Registered roster changed {dataset}")
        require(len(schedule) == 20, f"Expected 20 registered windows for {dataset}")
        for window in schedule:
            slug = window["slug"]
            require(slug not in rows and len(window["frames"]) == 5, f"Invalid registered window {slug}")
            rows[slug] = dict(window, dataset=dataset, packets=shard["packets"],
                              missing_local_pair=ledger[dataset]["selections"][slug]["through_completion"]["geometry_pass"]
                              is None)
        candidates = [w["slug"] for w in schedule if rows[w["slug"]]["missing_local_pair"]
                      or dataset not in ("arkitscenes", "scenenn")]
        ranks = {slug: hashlib.sha256(f"six120-a40-pilot-v1/{dataset}/{slug}".encode()).hexdigest()
                 for slug in candidates}
        chosen = min(ranks, key=ranks.get)
        require(chosen == PILOT[dataset], f"Unexpected pilot window for {dataset}: {chosen}")
        pools[dataset] = dict(candidates=len(candidates), slug=chosen, selection_sha256=ranks[chosen])
    require(len(rows) == 120 and sum(w["missing_local_pair"] for w in rows.values()) == 21,
            "Expected 120 windows and 21 missing 3080 pairs")
    return rows, pools


def verify_job(job, row):
    for key in ("dataset", "slug", "raster", "site_group", "room", "frames", "input_file_sha256", "input_sha256",
                "reference_file_sha256", "reference_sha256"):
        require(job[key] == row[key], f"Job changes registered {key}")
    arm, cohort = job["arm"], job["cohort"]
    require(arm in ARMS and cohort in ("primary", "bridge", "repeat7", "repeat42"), "Unknown arm/cohort")
    require(job["pilot"] == (PILOT[row["dataset"]] == row["slug"]), "Incorrect pilot flag")
    require(job["legacy_missing"] == row["missing_local_pair"], "Incorrect historical completion cohort")
    require(cohort == "primary" or job["pilot"], "Unexpected diagnostic window")
    require(job["seed"] == (42 if cohort == "repeat42" else 7), "Incorrect study seed")
    if arm == "FrozenVGGT":
        require(job["steps"] == 0 and job["lr"] is None and cohort == "primary"
                and job["execution_profile"] == "frozen", "Malformed frozen control")
    else:
        require(job["steps"] == int(arm[-2:]), "Incorrect update count")
        if cohort == "bridge":
            require(arm.startswith("TCO") and job["lr"] == .0003
                    and job["execution_profile"] == "common_retained_taps", "Malformed bridge")
        else:
            profile = "strict_native" if arm.startswith("TCO") else "packed_storage"
            require(job["execution_profile"] == profile and job["lr"] in RATES
                    and (cohort == "primary" or job["lr"] == .001), "Malformed adapted control")


def packet_arrays(row):
    import numpy as np
    from prepare_tco_final_ln_data import array_signature

    packets = Path("/packets") / row["dataset"]
    model = packets / "model" / (row["slug"] + ".npz")
    ref = packets / "reference" / (row["slug"] + ".npz")
    require(sha(model) == row["input_file_sha256"] and sha(ref) == row["reference_file_sha256"],
            "Registered packet bytes changed")
    with np.load(model, allow_pickle=False) as source, np.load(ref, allow_pickle=False) as truth:
        rgb, poses, intrinsics = source["images"], source["extrs"], source["intrs"]
        surface, mask = truth["pointclouds"], truth["valid_mask"]
    require(array_signature(dict(rgb=rgb, poses=poses, intrinsics=intrinsics)) == row["input_sha256"]
            and array_signature(dict(surface=surface, mask=mask)) == row["reference_sha256"],
            "Registered arrays changed")
    require(rgb.shape == (5, 3, *row["raster"]) and surface.shape == (5, *row["raster"], 3)
            and mask.shape == surface.shape[:-1] and mask.dtype == np.bool_
            and np.isfinite(surface[mask]).all()
            and mask.reshape(5, -1).sum(1).tolist() == row["valid_reference_points_per_view"],
            "Invalid registered reference support")
    return rgb, surface, mask


def validate_resources(receipt, attempt):
    from numbers import Real

    result = {key: (attempt if key == "occupied_seconds" else receipt)[key] for key in RESOURCES}
    require(all(isinstance(value, Real) and math.isfinite(value) and value > 0 for value in result.values()),
            "Invalid timing or memory receipt")
    require(result["scene_seconds"] <= result["cold_seconds"] <= min(result["occupied_seconds"], 210),
            "Inconsistent warm, cold and occupied times")
    require(result["peak_allocated"] <= result["peak_reserved"] <= 48 * 1024**3, "Invalid peak VRAM")
    return result


def validate_execution(receipt, job, row):
    frozen, packed, bridge = (job["execution_profile"] == value for value in
                             ("frozen", "packed_storage", "common_retained_taps"))
    expected_backward = None if frozen else "source_storage" if packed else "ordinary"
    require(receipt["input_sha256"] == row["input_sha256"] and
            receipt["raster_shape"] == [5, 3, *row["raster"]] and
            receipt["pointcloud_shape"] == [5, *row["raster"], 3], "Worker input or output shape differs")
    require("A40" in receipt["gpu"] and receipt["cap_bytes"] is None and
            receipt["cuda_total_bytes"] >= 44 * 1024**3 and receipt["autocast_dtype"] == "bfloat16",
            "Worker was outside full A40/BF16 study limits")
    require(receipt["depth_backward"] == expected_backward and receipt["direct_parameter_restore"] == packed,
            "Incorrect depth backward or retention mode")
    require(receipt["complete_decoder_stages"] == 24 and
            receipt["retained_taps"] == ([4, 11, 17, 23] if bridge or packed else list(range(24))),
            "Incorrect decoder intermediates")
    permutations = receipt["view_permutations"]
    require(len(permutations) == job["steps"] and all(sorted(order) == list(range(5)) for order in permutations),
            "Missing or malformed view permutations")
    require(receipt["optimizer_tensors"] == (0 if frozen else 384) and
            receipt["lora_initializer"] == (None if frozen else "archived_name_seeded" if bridge else "upstream"),
            "Incorrect optimizer initialization")
    require((receipt["lora_initial_sha256"] is None) == frozen, "Missing or unexpected initial adapter digest")
    tapes = receipt["depth_storage_tapes"]
    require(len(tapes) == (job["steps"] if packed else 0) and
            all(tape["native_views"] == 5 for tape in tapes), "Incorrect depth storage tape coverage")
    if not frozen:
        cfg = receipt["configuration"]
        require(cfg["tco_steps"] == job["steps"] and cfg["tco_lr"] == job["lr"] and cfg["seed"] == job["seed"],
                "Worker configuration differs from the schedule")
    keys = ("gpu", "torch_version", "cuda_version", "gsplat_sha256", "depth_backward",
            "depth_storage_path_counts", "direct_parameter_restore", "retained_taps", "timing_scope",
            "completed_adam_updates", "lora_initial_sha256", "lora_initializer", "view_permutations",
            "lora_rng_before_sha256", "lora_rng_after_sha256",
            "allocation_retries", "oom_count")
    return {key: receipt[key] for key in keys}


def replay(path, names, row, seed):
    import numpy as np
    from score_tco_fixed_camera import metric

    images, surface, mask = packet_arrays(row)
    with np.load(path, allow_pickle=False) as prediction:
        return {name: metric(prediction[key], images, surface, mask, seed) for name, key in names.items()}


def evaluate_attempt(task):
    started = time.monotonic()
    row = task["row"]
    attempt_path = Path("/incoming") / "jobs" / task["id"] / task["attempt"]
    job = read(attempt_path / "job.json")
    verify_job(job, row)
    require(job == task["job"], "Job changed since collection")
    path = attempt_path / "complete.json"
    receipt = read(path)
    require(sha(path) == task["complete_sha256"] and receipt["job"] == job and
            receipt["completed_adam_updates"] == job["steps"], "Completion receipt or update count changed")
    attempt = read(attempt_path / "attempt.json")
    require(sha(attempt_path / "attempt.json") == task["attempt_sha256"]
            and attempt["predictions_sha256"] == receipt["predictions_sha256"]
            and attempt["last_completed_adam_update"] == job["steps"], "Launcher progress or prediction differs")
    execution = validate_execution(receipt, job, row)
    resources = validate_resources(receipt, attempt)
    prediction = attempt_path / "prediction.npz"
    require(sha(prediction) == receipt["predictions_sha256"], "Sealed prediction bytes changed")
    names = {"direct": "direct", "depth": "depth"} if job["arm"] == "FrozenVGGT" else {"native": "pred_pts"}
    require(receipt["exported_arrays"] == list(names.values()), "Unexpected geometry export keys")
    geometry = replay(prediction, names, row, job["seed"])
    replay_delta = None
    if job["pilot"]:
        repeated = replay(prediction, names, row, job["seed"])
        replay_delta = {name: {metric: abs(repeated[name][metric] - score[metric]) for metric in ENDPOINTS}
                        for name, score in geometry.items()}
        require(max(delta for values in replay_delta.values() for delta in values.values()) <= .1,
                "Repeated CPU scores differ by more than 0.1 mm")
    return dict(status="scored", geometry=geometry, resources=resources, execution=execution,
                replay_delta_mm=replay_delta, wall_seconds=time.monotonic() - started, scored_epoch=time.time(),
                prediction_sha256=receipt["predictions_sha256"], prediction_bytes=prediction.stat().st_size)


def archived_parity(row):
    import numpy as np
    from audit_tco_six120_a40 import TOLERANCE_MM
    from audit_tco_six120_independent import independent_metric

    slug, dataset = row["slug"], row["dataset"]
    path = Path("/archive/prediction") / dataset / (slug + ".npz")
    receipt = read(path.with_suffix(".json"))
    require(sha(path) == receipt["prediction_sha256"] and receipt["optimizer_updates"] == 0,
            "Archived frozen prediction changed")
    expected_file = Path("/archive/score") / dataset / (slug + ".json")
    expected = read(expected_file)
    replayed = replay(path, {"native": "canonical", "direct": "world_points"}, row, 7)
    deltas = {name: {key: abs(value[key] - expected["geometry"][name][key]) for key in ENDPOINTS}
              for name, value in replayed.items()}
    require(max(d for value in deltas.values() for d in value.values()) <= .1, "Archived scoring parity failed")
    _, surface, mask = packet_arrays(row)
    with np.load(path, allow_pickle=False) as source:
        independent = {name: independent_metric(source[key][mask], surface[mask])
                       for name, key in (("native", "canonical"), ("direct", "world_points"))}
    independent_deltas = {name: {key: abs(value[key] - expected["geometry"][name][key]) for key in ENDPOINTS}
                          for name, value in independent.items()}
    require(max(d for value in independent_deltas.values() for d in value.values()) <= TOLERANCE_MM,
            "Archived independent scoring parity failed")
    return dict(slug=slug, dataset=dataset, raster=row["raster"], valid_points=replayed["native"]["valid_points"],
                archived_score_sha256=sha(expected_file), parity_delta_mm=deltas,
                independent_parity_delta_mm=independent_deltas)


def inside(batch):
    import torch

    require(not torch.cuda.is_available(), "Scoring must run without GPU")
    plan = read(Path("/scoring") / batch)
    if "parity" in plan:
        publish(Path("/scoring") / "archive_parity.json", dict(rows=[archived_parity(row) for row in plan["parity"]]))
    for task in plan.get("tasks", []):
        destination = Path("/scoring") / "scores" / task["id"] / (task["attempt"] + ".json")
        base = {key: task[key] for key in ("id", "attempt", "job", "complete_sha256", "attempt_sha256")}
        try:
            result = evaluate_attempt(task)
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            result = dict(status="score_error", error=f"{type(exc).__name__}: {exc}")
        publish(destination, dict(base, **result))
        print(task["id"], task["attempt"], result["status"], result.get("error", ""), flush=True)
    if plan.get("audit"):
        from audit_tco_six120_a40 import local_replay

        for task in plan["audit"]:
            try:
                local_replay(task)
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                path = Path("/scoring/audit") / task["id"] / (task["attempt"] + ".json")
                publish(path, dict(status="audit_error", error=f"{type(exc).__name__}: {exc}",
                                   prediction_sha256=read(Path("/scoring/scores") / task["id"] /
                                                         (task["attempt"] + ".json"))["prediction_sha256"]))
                print("audit_error", task["id"], str(exc), flush=True)


def launch(work, rows, plan, archive=None):
    from run_tco_final_ln_local import docker_base, mount

    scoring = work / "scoring"
    batch = "batch-" + uuid4().hex + ".json"
    publish(scoring / batch, plan)
    cmd = docker_base("tco-six120-a40-score-" + uuid4().hex[:10])
    cmd[cmd.index("create")] = "run"
    cmd.insert(cmd.index("run") + 1, "--rm")
    cmd[cmd.index("--label") + 1] = "tco.study=tco-six120-a40-score"
    cmd += mount(scoring, "/scoring", True) + mount(work / "jobs", "/incoming/jobs")
    packets = {row["dataset"]: Path(row["packets"]) for row in rows.values()}
    for dataset, packet in packets.items():
        cmd += mount(packet, f"/packets/{dataset}")
    if archive is not None:
        cmd += mount(archive, "/archive")
    cmd += [IMAGE, "python", "-B", "-u", "scripts/score_tco_six120_a40.py", "--inside", batch]
    try:
        subprocess.run(cmd, check=True)
    finally:
        (scoring / batch).unlink(missing_ok=True)


def preflight(work, rows, pools):
    (work / "jobs").mkdir(parents=True, exist_ok=True)
    parity_path = work / "scoring/archive_parity.json"
    launch(work, rows, dict(parity=[rows[slug] for slug in PILOT.values()]), ARCHIVE)
    details = {slug: {f"{key}_sha256": sha(Path(row["packets"]) / key / (slug + ".npz"))
                      for key in ("model", "reference")} for slug, row in rows.items()}
    for slug, row in rows.items():
        require(details[slug] == dict(model_sha256=row["input_file_sha256"],
                                     reference_sha256=row["reference_file_sha256"]), f"Packet mismatch {slug}")
    receipt = dict(status="ready", packet_pairs_verified=len(details), pilot=pools,
                   registration_sha256=sha(REGISTER), previous_attempt_selection_sha256=sha(LEDGER),
                   evaluator_sha256=sha(ROOT / "scripts/score_tco_fixed_camera.py"),
                   evaluation_driver_sha256=sha(ROOT / "scripts/run_experiment.py"),
                   pinned_image=IMAGE, archive_parity=read(parity_path)["rows"])
    publish(work / "scoring/readiness.json", receipt)
    publish(PUBLIC / "scoring_readiness.json", receipt)


def schedule(work, rows):
    path = work / "manifest.json"
    manifest = read(path)
    require(manifest["study"] == "tco_six120_a40_v1" and manifest["timeout_seconds"] == 210,
            "Unexpected execution manifest")
    jobs = {job["job_id"]: job for job in manifest["jobs"]}
    require(len(jobs) == len(manifest["jobs"]) == 1140, "Wrong schedule size or duplicated job")
    combinations = set()
    for job in jobs.values():
        verify_job(job, rows[job["slug"]])
        combinations.add((job["slug"], job["arm"], job["lr"], job["cohort"]))
    require(len(combinations) == len(jobs), "Schedule has replicated configurations")
    return jobs, sha(path)


def scan(work, rows, jobs):
    attempts, tasks = [], []
    for path in sorted((work / "jobs").glob("*/*/attempt.json")):
        attempt_path = path.parent
        identifier, number = attempt_path.parent.name, attempt_path.name
        require(number in ("01", "02"), f"Unexpected attempt {path}")
        job = read(attempt_path / "job.json")
        require(jobs[identifier] == job, f"Collected attempt differs from schedule: {identifier}")
        attempt = read(path)
        require(all(attempt[key] == value for key, value in job.items()) and attempt["attempt"] == int(number),
                f"Launcher receipt differs from schedule: {identifier}")
        transfer = read(attempt_path / "transfer.json")
        require(transfer["key"] == f"{identifier}/{number}" and transfer["bytes"] > 0
                and transfer["download_verify_seconds"] > 0, f"Invalid transfer receipt {identifier}")
        complete = attempt_path / "complete.json"
        complete_sha = sha(complete) if attempt["status"] == "completed" else None
        attempt_sha = sha(path)
        attempts.append(dict(id=identifier, attempt=number, job=job, attempt_receipt=attempt, transfer=transfer,
                             complete_sha256=complete_sha, attempt_sha256=attempt_sha))
        if complete_sha is None:
            continue
        target = work / "scoring/scores" / identifier / (number + ".json")
        head = dict(id=identifier, attempt=number, job=job, complete_sha256=complete_sha, attempt_sha256=attempt_sha)
        if not target.is_file():
            tasks.append(dict(head, row=rows[job["slug"]]))
        else:
            record = read(target)
            require(all(record[key] == value for key, value in head.items()), f"Scored attempt changed: {path}")
    return attempts, tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", default=WORK, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--inside", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        return inside(args.inside)
    rows, pools = roster()
    if args.preflight:
        preflight(args.work, rows, pools)
        return
    from report_tco_six120_a40 import report

    jobs, manifest_sha = schedule(args.work, rows)
    last = None
    while True:
        require(sha(args.work / "manifest.json") == manifest_sha, "Manifest changed while scoring")
        attempts, tasks = scan(args.work, rows, jobs)
        if tasks:
            launch(args.work, rows, dict(tasks=tasks))
        markers = [args.work / name for name in
                   ("checkpoint_verification.json", "startup_admission_receipt.json", "all_exports_verified.json")]
        fingerprint = [(attempt["attempt_sha256"], attempt["complete_sha256"]) for attempt in attempts]
        fingerprint += [sha(marker) if marker.is_file() else None for marker in markers]
        pending_audits = []
        for attempt in attempts:
            if not attempt["complete_sha256"] or attempt["job"]["cohort"] != "primary":
                continue
            file = attempt["id"] + "/" + attempt["attempt"] + ".json"
            score = read(args.work / "scoring/scores" / file)
            if score["status"] == "scored" and not (args.work / "scoring/audit" / file).is_file():
                pending_audits.append(dict(attempt, row=rows[attempt["job"]["slug"]]))
        if fingerprint != last:
            report(args.work, rows, attempts)
            last = fingerprint
        if pending_audits:
            launch(args.work, rows, dict(audit=pending_audits[:8]))
            report(args.work, rows, attempts)
        if not args.watch:
            return
        if not pending_audits:
            time.sleep(15)


if __name__ == "__main__":
    main()
