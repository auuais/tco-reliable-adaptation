"""Score sealed five-view spacing predictions in a CPU-only container."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
import subprocess
from uuid import uuid4

from tco_final_ln_protocol import IMAGE, read, seal, sha


METHODS = ("FrozenVGGT", "FrozenSupplied", "TCO10", "TCO40")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def score(task):
    import numpy as np
    import torch

    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric

    require(not torch.cuda.is_available(), "CPU scoring container was given a CUDA device")
    job = task["job"]
    folder = Path("/spacing-cases") / task["attempt_path"] / "model"
    receipt_path = folder / "complete.json"
    receipt = read(receipt_path)
    require(sha(receipt_path) == task["receipt_sha256"], f"Prediction seal changed: {job['id']}")
    require(receipt["rental_compute_usd"] == 0 and receipt["runtime"]["gpu"] == "NVIDIA GeForce RTX 3080"
            and receipt["completed_adam_updates"] == job["steps"] and receipt["cap_mib"] == 8960,
            f"Invalid local-model receipt: {job['id']}")
    require(all(receipt.get(k) == value for k, value in job.items()),
            f"Model used a different input or configuration: {job['id']}")

    model = Path("/spacing-inputs") / task["model"]
    reference = Path("/spacing-inputs") / task["reference"]
    require(sha(model) == job["input_file_sha256"] and sha(reference) == task["reference_file_sha256"],
            f"Locked input or reference file changed: {job['id']}")
    with np.load(model, allow_pickle=False) as packet, np.load(reference, allow_pickle=False) as truth:
        require(set(packet.files) == {"images", "extrs", "intrs"}, "Model packet contains unexpected arrays")
        images, poses, intrinsics = packet["images"], packet["extrs"], packet["intrs"]
        surface, mask = truth["pointclouds"], truth["valid_mask"]
    require(signature(dict(rgb=images, poses=poses, intrinsics=intrinsics)) == job["input_sha256"]
            and signature(dict(surface=surface, mask=mask)) == task["reference_sha256"],
            f"Decoded input or reference arrays changed: {job['id']}")
    require(images.shape == (5, 3, *job["raster"]) and surface.shape == (5, *job["raster"], 3)
            and mask.shape == surface.shape[:-1] and mask.dtype == np.bool_
            and mask.reshape(5, -1).sum(1).tolist() == task["valid_points"] and np.isfinite(surface[mask]).all(),
            f"Invalid reference geometry support: {job['id']}")

    prediction, readouts = folder / "prediction.npz", folder / "readouts.npz"
    require(sha(prediction) == receipt["predictions_sha256"] and sha(readouts) == receipt["readouts_sha256"],
            f"Prediction files changed: {job['id']}")
    with np.load(prediction, allow_pickle=False) as arrays, np.load(readouts, allow_pickle=False) as alternate:
        require(signature(dict(arrays)) == receipt["output_sha256"]
                and signature(dict(alternate)) == receipt["readouts_array_sha256"],
                f"Decoded predictions changed: {job['id']}")
        geometry = dict(alternate)
        primary = "canonical_native"
        require(primary in geometry and np.array_equal(arrays["canonical"], geometry[primary]),
                f"Canonical prediction/readout disagree: {job['id']}")
        predicted = np.asarray(arrays["extrinsics"], dtype=np.float64).reshape(5, -1, 4)[:, :3, :3]
        depth = np.asarray(arrays["depth"], dtype=np.float64).reshape(mask.shape)[2]
    camera = np.asarray(poses, dtype=np.float64).reshape(5, -1, 4)
    supplied = camera[:, :3, :3]
    # Relative world-to-camera rotations remove the arbitrary world-axis gauge.
    residual = (predicted @ predicted[2].T) @ (supplied @ supplied[2].T).transpose(0, 2, 1)
    angle = np.rad2deg(np.arccos(np.clip((np.trace(residual, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    axial = surface[2] @ camera[2, 2, :3] + camera[2, 2, 3]
    fixed_support = mask[2] & np.isfinite(axial) & (axial > 0)
    predicted_support = fixed_support & np.isfinite(depth) & (depth > 0)
    fixed_count, predicted_count = int(fixed_support.sum()), int(predicted_support.sum())
    require(fixed_count > 0, f"Missing center view axial-depth support: {job['id']}")
    log_shape_error = None
    if fixed_count == predicted_count:
        log_ratio = np.log(depth[fixed_support] / axial[fixed_support])
        log_shape_error = float(np.median(np.abs(log_ratio - np.median(log_ratio))))
    center = dict(median_absolute_log_shape_error=log_shape_error, supported_pixels=predicted_count,
                  fixed_support_pixels=fixed_count, coverage=predicted_count / fixed_count,
                  support_sha256=signature(dict(depth=axial[fixed_support], support=fixed_support)))
    readouts = ("native", "supplied") if job["method"] == "FrozenVGGT" else ("native",)
    scores = {key: metric(geometry["canonical_" + key], images, surface, mask, job["seed"]) for key in readouts}
    return dict(job_id=job["id"], model_receipt_sha256=task["receipt_sha256"], scores=scores,
                center_axial_depth=center,
                mean_relative_rotation_error_deg=float(np.delete(angle, 2).mean()))


def score_and_save(task):
    path = Path("/spacing-scores") / (task["job"]["id"] + ".json")
    seal(path, score(task))
    print(task["job"]["id"], flush=True)


def launch(tasks, scratch, packet_root, *, lock=True):
    """Run only completed cases after the timed GPU queue has released the host lock."""
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import docker_base, mount

    output = scratch / "scores"
    output.mkdir(parents=True, exist_ok=True)
    pending = []
    for task in tasks:
        path = output / (task["job"]["id"] + ".json")
        if path.is_file():
            cached = read(path)
            require(cached["job_id"] == task["job"]["id"] and
                    cached["model_receipt_sha256"] == task["receipt_sha256"],
                    f"Score cache refers to a different completed attempt: {path}")
        else:
            pending.append(task)
    if not pending:
        return
    name = "tco-spacing-score-" + uuid4().hex[:12]
    work = scratch / "scoring" / name
    plan = work / "tasks.json"
    seal(plan, dict(tasks=pending))
    command = docker_base(name)
    command[command.index("--label") + 1] = "tco.study=five_view_spacing_3080_v1"
    command[command.index("--cpus") + 1] = "6"
    command[command.index("create")] = "run"
    command.insert(command.index("run") + 1, "--rm")
    command += mount(plan, "/spacing-tasks.json") + mount(packet_root, "/spacing-inputs")
    command += mount(scratch / "cases", "/spacing-cases") + mount(output, "/spacing-scores", True)
    command += [IMAGE, "python", "-B", "-u", "scripts/score_tco_spacing_3080.py", "--inside"]
    with (host_lock() if lock else nullcontext()), (work / "stdout.log").open("wb") as log:
        try:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180 + 360 * len(pending))
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", action="store_true", required=True)
    parser.parse_args()
    tasks = read(Path("/spacing-tasks.json"))["tasks"]
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as workers:
        list(workers.map(score_and_save, tasks))
