"""Score a fresh sealed focal-length and principal-point factorial on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import subprocess
from uuid import uuid4

from score_tco_spacing_3080 import require
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


BASE = "FrozenSupplied"
ARMS = ("TCONative", "TCOFocalOnly", "TCOPrincipalPointOnly", "TCOFocalAndPrincipalPoint")
METRICS = ("accuracy_mm", "completeness_mm")
METHODS = (BASE, *ARMS)
SOURCES = {"FrozenVGGT": 0, "TCO40": 40}
RASTERS = {"392x518": [392, 518], "224x294": [224, 294]}
STUDY = "tco_fresh_focal_v1"
SCRATCH = Path("E:/ResearchData/TCO/runs") / STUDY
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
OUTPUT = ROOT / "results" / STUDY


def read_prediction(task):
    import numpy as np
    from run_tco_frozen_prefix import signature

    job = task["job"]
    folder = Path("/cases") / task["attempt_path"] / "model"
    receipt_path = folder / "complete.json"
    require(sha(receipt_path) == task["receipt_sha256"], f"Prediction seal changed: {job['id']}")
    receipt = read(receipt_path)
    require(all(receipt.get(k) == value for k, value in job.items())
            and receipt["completed_adam_updates"] == job["steps"]
            and receipt["rental_compute_usd"] == 0
            and receipt["runtime"]["gpu"] == "NVIDIA GeForce RTX 3080"
            and receipt["cap_mib"] == 8960, f"Model receipt differs from registration: {job['id']}")
    prediction, readouts = folder / "prediction.npz", folder / "readouts.npz"
    require(sha(prediction) == receipt["predictions_sha256"] and sha(readouts) == receipt["readouts_sha256"],
            f"Prediction files changed: {job['id']}")
    with np.load(prediction, allow_pickle=False) as saved, np.load(readouts, allow_pickle=False) as alternate:
        arrays, maps = dict(saved), dict(alternate)
    require(signature(arrays) == receipt["output_sha256"]
            and signature(maps) == receipt["readouts_array_sha256"]
            and np.array_equal(arrays["canonical"], maps["canonical_native"]),
            f"Decoded predictions changed: {job['id']}")
    provenance = {key: receipt[key] for key in ("predictions_sha256", "readouts_sha256", "final_predicted_scale")}
    return arrays, maps, dict(provenance, model_receipt_sha256=task["receipt_sha256"])


def build_factorial(arrays, supplied_intrinsics, raster):
    import numpy as np
    import torch
    from run_tco_fixed_camera import cloud
    from run_tco_frozen_prefix import signature

    depth = torch.from_numpy(arrays["depth"]).reshape(1, 5, *raster)
    native_pose = torch.from_numpy(arrays["extrinsics"]).reshape(1, 5, -1, 4)
    native_k = torch.from_numpy(arrays["intrinsics"]).reshape(1, 5, 3, 3)
    supplied_k = torch.from_numpy(supplied_intrinsics).reshape(1, 5, 3, 3)
    h, w = raster
    for intr in (native_k, supplied_k):
        require(torch.isfinite(intr).all() and (intr[..., (0, 1), (0, 1)] > 0).all()
                and torch.all(intr[..., (0, 1, 2, 2), (1, 0, 0, 1)] == 0)
                and torch.all(intr[..., 2, 2] == 1), "Expected zero-skew pinhole intrinsics")
    require(torch.all(native_k[..., :2, 2] == torch.tensor([w / 2, h / 2])),
            "VGGT coordinates differ from the registered raster center")

    focal = native_k.clone()
    focal[..., (0, 1), (0, 1)] = supplied_k[..., (0, 1), (0, 1)]
    principal = native_k.clone()
    principal[..., :2, 2] = supplied_k[..., :2, 2]
    maps = {name: cloud(depth, native_pose, intr)
            for name, intr in zip(ARMS, (native_k, focal, principal, supplied_k))}
    native = maps[ARMS[0]]
    require(np.allclose(native, arrays["canonical"], rtol=2e-5, atol=2e-5),
            "CPU native unprojection differs from the sealed GPU map")
    principal_px = (supplied_k - native_k)[0, :, :2, 2].numpy()
    focal_delta = 100 * (supplied_k[..., (0, 1), (0, 1)] / native_k[..., (0, 1), (0, 1)] - 1)
    point_shifts = {}
    for method in ARMS[1:]:
        shift = np.linalg.norm(maps[method] - native, axis=-1)
        point_shifts[method] = dict(median=float(np.median(shift)), maximum=float(shift.max()))
    audit = dict(
        principal_point_displacement_xy_px=principal_px.tolist(),
        principal_point_displacement_norm_px=np.linalg.norm(principal_px, axis=-1).tolist(),
        focal_length_change_xy_percent=focal_delta[0].tolist(),
        point_displacement_from_native_model_units=point_shifts,
        native_cpu_vs_gpu_max_abs=float(np.max(np.abs(native - arrays["canonical"]))),
        native_depth_sha256=signature(dict(depth=arrays["depth"])),
        native_pose_sha256=signature(dict(extrinsics=arrays["extrinsics"])),
        geometry_sha256={name: signature(dict(points=points)) for name, points in maps.items()},
    )
    return maps, audit


def verify_frozen_supplied(arrays, supplied_points, poses, intrinsics, raster, expected):
    import math

    import numpy as np
    import torch
    from run_tco_fixed_camera import cloud
    from tco_fixed_camera_policy import gauge, homogeneous

    supplied_pose = homogeneous(torch.from_numpy(poses).reshape(1, 5, -1, 4))
    native_pose = torch.from_numpy(arrays["extrinsics"]).reshape(1, 5, -1, 4)
    scale, measured = gauge(supplied_pose, native_pose)
    require(measured["pairs"] == expected["pairs"] and math.isclose(float(scale), expected["scale"], rel_tol=2e-5),
            "FrozenSupplied camera gauge differs from its registered receipt")
    depth = torch.from_numpy(arrays["depth"]).reshape(1, 5, *raster)
    k = torch.from_numpy(intrinsics).reshape(1, 5, 3, 3)
    replay = cloud(depth * depth.new_tensor(expected["scale"]), supplied_pose, k)
    require(np.allclose(replay, supplied_points, rtol=2e-5, atol=2e-5),
            "FrozenSupplied CPU projection differs from the sealed GPU point map")
    return float(np.max(np.abs(replay - supplied_points)))


def score(task):
    import numpy as np
    import torch
    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric

    require(not torch.cuda.is_available(), "CPU scoring container was given a CUDA device")
    torch.set_num_threads(2)
    row = task["window"]
    model, reference = (Path("/inputs") / row[key] for key in ("model", "reference"))
    require(sha(model) == row["input_file_sha256"] and sha(reference) == row["reference_file_sha256"],
            f"Locked input or reference file changed: {row['id']}")
    with np.load(model, allow_pickle=False) as packet, np.load(reference, allow_pickle=False) as truth:
        images, poses, intrinsics = (packet[key] for key in ("images", "extrs", "intrs"))
        surface, mask = (truth[key] for key in ("pointclouds", "valid_mask"))
    raster = row["raster"]
    require(signature(dict(rgb=images, poses=poses, intrinsics=intrinsics)) == row["input_sha256"]
            and signature(dict(surface=surface, mask=mask)) == row["reference_sha256"]
            and mask.dtype == np.bool_ and mask.shape == (5, *raster)
            and surface.shape == (*mask.shape, 3) and images.shape == (5, 3, *raster)
            and mask.reshape(5, -1).sum(1).tolist() == row["valid_points"]
            and np.isfinite(surface[mask]).all(), f"Invalid registered support: {row['id']}")
    h, w = raster
    center = np.array([w / 2, h / 2], dtype=np.float32)
    shift = intrinsics[..., :2, 2] - center
    audit = dict(calibration=dict(principal_point_shift_from_decoder_center_xy_px=shift.tolist(),
                                  principal_point_shift_lengths_px=np.linalg.norm(shift, axis=-1).tolist()))
    metrics = {}
    for source, prediction in task["predictions"].items():
        if prediction is None:
            continue
        job = prediction["job"]
        require(job["raster"] == raster and job["seed"] == row["seed"] and job["slug"] == row["id"]
                and job["input_sha256"] == row["input_sha256"]
                and job["input_file_sha256"] == row["input_file_sha256"],
                f"Prediction input differs from registered window: {job['id']}")
        arrays, readouts, audit[source] = read_prediction(prediction)
        require(np.all(arrays["intrinsics"][..., :2, 2] == center),
                f"Observed native decoder principal point differs from raster center: {job['id']}")
        if source == "FrozenVGGT":
            points = readouts["canonical_supplied"]
            expected = audit[source]["final_predicted_scale"]
            audit[source]["supplied_cpu_vs_gpu_max_abs"] = verify_frozen_supplied(
                arrays, points, poses, intrinsics, raster, expected)
            maps = {BASE: points}
        else:
            require(source == "TCO40", f"Unknown prediction source: {source}")
            maps, audit["factorial"] = build_factorial(arrays, intrinsics, raster)
        for name, points in maps.items():
            metrics[name] = metric(points, images, surface, mask, row["seed"])
    paired = BASE in metrics and all(method in metrics for method in ARMS)
    return dict(window=row, metrics=metrics, audit=audit, paired=paired,
                input_status=task["input_status"], mask_sha256=signature(dict(mask=mask)))


def score_and_save(task):
    row = task["window"]
    raster = "x".join(map(str, row["raster"]))
    path = Path("/scores") / f"{raster}_{row['id']}.json"
    result = score(task)
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    seal(temp, dict(task=task, result=result))
    temp.rename(path)
    print(raster, row["id"], "paired" if result["paired"] else "unpaired", flush=True)


def attempt_task(row, scratch):
    job = row["job"]
    require(job["dataset"] == "7scenes" and job["steps"] == SOURCES[job["method"]],
            f"Unexpected GPU job: {job['id']}")
    folder = scratch / "cases" / job["dataset"] / job["id"]
    attempts = []
    for directory in sorted(folder.glob("attempt[0-9][0-9]")):
        terminal_path = directory / "terminal.json"
        terminal = read(terminal_path)
        require(terminal["id"] == job["id"] and terminal["rental_compute_usd"] == 0 and terminal["stopped"]
                and read(directory / "job.json") == job, f"Invalid terminal receipt: {directory}")
        entry = dict(terminal, attempt=int(directory.name[-2:]), terminal_sha256=sha(terminal_path))
        attempts.append(entry)
    require(attempts and attempts == row["attempts"] and row["status"] == attempts[-1]["status"]
            and row["status"] not in {"active", "pending"}, f"Changed terminal ledger: {job['id']}")
    completed = [entry for entry in attempts if entry["status"] == "completed"]
    if not completed:
        return None
    require(completed == attempts[-1:], f"Duplicate or superseded success: {job['id']}")
    receipt_sha = completed[0]["complete_sha256"]
    directory = folder / f"attempt{completed[0]['attempt']:02d}"
    require(sha(directory / "model" / "complete.json") == receipt_sha, f"Completed receipt changed: {directory}")
    return dict(job=job, receipt_sha256=receipt_sha, attempt_path=directory.relative_to(scratch / "cases").as_posix())


def scoring_plan(scratch, register_path):
    register = read(register_path)
    prediction_seal = scratch / "predictions.json"
    prediction_pin = read(prediction_seal)
    require(prediction_pin["registration_sha256"] == sha(register_path)
            and prediction_pin["retry_policy_sha256"] is None
            and set(prediction_pin["ledgers"]) == set(RASTERS),
            "This report requires the sealed standard policy from both rasters")
    registered = register["jobs"]
    require(len(registered) == len({job["id"] for job in registered}) == 48, "Unexpected GPU job roster")
    plans, sources = [], {}
    for panel, raster in RASTERS.items():
        manifest = scratch / "inputs" / panel / "manifest.json"
        ledger_path = scratch / f"predictions_{panel}.json"
        require(sha(ledger_path) == prediction_pin["ledgers"][panel], f"Prediction ledger changed: {panel}")
        ledger = read(ledger_path)
        require(ledger["registration_sha256"] == sha(register_path)
                and ledger["raster"] == raster
                and [r["job"] for r in ledger["rows"]] == [j for j in registered if j["raster"] == raster],
                f"Prediction roster differs from registration: {panel}")
        require(all(r["status"] == r["standard_status"] for r in ledger["rows"]),
                f"Results include nonstandard recovery: {panel}")
        require(sha(manifest) == sha(ROOT / register["input_manifests"][panel]),
                f"Prepared input manifest differs from the public registration: {panel}")
        windows = {row["id"]: row for row in read(manifest)["windows"]}
        require(len(windows) == 12, f"Unexpected window count: {panel}")
        sources[panel] = dict(input_manifest_sha256=sha(manifest), predictions_sha256=sha(ledger_path))
        by_slug = {}
        for row in ledger["rows"]:
            job = row["job"]
            require(job["method"] not in by_slug.get(job["slug"], {}), f"Duplicate method: {job['id']}")
            by_slug.setdefault(job["slug"], {})[job["method"]] = row
        require(set(windows) == set(by_slug), f"Window and model roster disagree: {panel}")
        for slug, window in windows.items():
            rows = by_slug[slug]
            require(set(rows) == set(SOURCES), f"Missing GPU job: {panel}/{slug}")
            for row in rows.values():
                job = row["job"]
                require(all(job[key] == window[key] for key in (
                    "raster", "room", "frames", "stride_frames", "input_sha256", "input_file_sha256")),
                    f"Prediction input differs from prepared window: {job['id']}")
            entry = {key: window[key] for key in (
                "id", "recording", "frames", "stride_frames", "raster", "input_sha256", "input_file_sha256",
                "reference_sha256", "reference_file_sha256")}
            entry.update(model=f"{panel}/{window['model_path']}", reference=f"{panel}/{window['reference_path']}",
                         valid_points=window["valid_reference_points_per_view"], seed=rows["TCO40"]["job"]["seed"])
            plans.append(dict(window=entry, predictions={name: attempt_task(row, scratch) for name, row in rows.items()},
                              input_status={name: row["status"] for name, row in rows.items()}))
    return dict(registration_sha256=sha(register_path), prediction_seal_sha256=sha(prediction_seal),
                sources=sources, tasks=plans)


def run_cpu(plan, scratch, workers):
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import docker_base, mount
    from run_tco_frontier_confirmation import observe_quiet

    output = scratch / "factorial_scores"
    output.mkdir(parents=True, exist_ok=True)
    pending = []
    for task in plan["tasks"]:
        row = task["window"]
        raster = "x".join(map(str, row["raster"]))
        path = output / f"{raster}_{row['id']}.json"
        if path.is_file():
            require(read(path)["task"] == task, f"Score cache is from a different prediction: {path}")
        else:
            pending.append(task)
    if not pending:
        return
    name = "tco-fresh-focal-score-" + uuid4().hex[:12]
    work = scratch / "scoring" / name
    pending_path = work / "tasks.json"
    seal(pending_path, dict(tasks=pending))
    command = docker_base(name)
    command[command.index("--label") + 1] = "tco.study=fresh_focal_factorial_reference_score"
    command[command.index("--cpus") + 1] = str(2 * workers)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        command[command.index(key + "=3")] = key + "=2"
    command[command.index("create"):command.index("create") + 1] = ["run", "--rm"]
    command += mount(pending_path, "/tasks.json") + mount(scratch / "inputs", "/inputs")
    command += mount(scratch / "cases", "/cases") + mount(output, "/scores", True)
    command += [IMAGE, "python", "-B", "-u", "scripts/score_tco_fresh_focal.py", "--inside", "--workers", str(workers)]
    print(f"Scoring {len(pending)} windows. Log {work / 'stdout.log'}", flush=True)
    with host_lock(), (work / "stdout.log").open("xb") as log:
        observe_quiet()
        try:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180 + 720 * len(pending))
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--registration", type=Path, default=REGISTER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    if args.inside:
        tasks = read(Path("/tasks.json"))["tasks"]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            list(pool.map(score_and_save, tasks))
        return
    from report_tco_fresh_focal import publish

    plan = scoring_plan(args.scratch, args.registration)
    seal(args.scratch / "scoring_plan.json", plan)
    run_cpu(plan, args.scratch, args.workers)
    publish(plan, args.scratch / "factorial_scores", args.output)


if __name__ == "__main__":
    main()
