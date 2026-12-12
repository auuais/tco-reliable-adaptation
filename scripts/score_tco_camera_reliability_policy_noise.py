"""Evaluate registered camera policy and prior perturbations on CPU."""
import argparse
from pathlib import Path
import subprocess
from time import monotonic, sleep

import numpy as np

from run_tco_camera_reliability_policy_noise import (
    ARCHIVE, FOCAL_DIAGONAL, PREP, PROTOCOL, PUBLIC, SCRATCH, ROOT, checked_file, committed,
    completed, input_signature, jobs, load_npz, make_job, policy_windows, signature,
)
from tco_final_ln_protocol import IMAGE, read, seal, sha

METRICS = ("accuracy_mm", "completeness_mm")
FROZEN = "FrozenSupplied"
ADAPTED = "TCO40SuppliedFocal"


def agreement(prediction, packet):
    a, b = (poses.reshape(5, -1, 4)[:, :3, :3].astype(np.float64)
            for poses in (prediction["extrinsics"], packet["extrs"]))
    a_relative = a[1:] @ a[0].T
    b_relative = b[1:] @ b[0].T
    errors = a_relative @ b_relative.transpose(0, 2, 1)
    skew = np.stack((errors[:, 2, 1] - errors[:, 1, 2], errors[:, 0, 2] - errors[:, 2, 0],
                     errors[:, 1, 0] - errors[:, 0, 1]), axis=1)
    angles = np.rad2deg(np.arctan2(np.linalg.norm(skew, axis=1), np.trace(errors, axis1=1, axis2=2) - 1))
    diag = FOCAL_DIAGONAL
    k1 = prediction["intrinsics"].reshape(5, 3, 3).astype(np.float64)
    k2 = packet["intrs"].reshape(5, 3, 3).astype(np.float64)
    ratio = k1[:, diag[0], diag[1]] / k2[:, diag[0], diag[1]]
    if (ratio <= 0).any() or not np.isfinite(ratio).all() or not np.isfinite(angles).all():
        raise ValueError("Invalid camera predictions for pre-adaptation decision")
    return dict(rotation_deg=float(angles.mean()), absolute_log_focal=float(np.abs(np.log(ratio)).mean()),
                per_view_nonanchor_rotation_deg=angles.tolist(), per_view_xy_focal_ratio=ratio.tolist())


def decision(features, policy):
    return bool(features["rotation_deg"] >= policy["rotation_threshold_deg"]
                or features["absolute_log_focal"] >= np.log(policy["focal_threshold_factor"]))


def score_prediction(path, expected_file_sha=None):
    receipt_path = path / "complete.json"
    if expected_file_sha:
        checked_file(receipt_path, expected_file_sha)
    receipt = read(receipt_path)
    prediction_file = path / "prediction.npz"
    checked_file(prediction_file, receipt["predictions_sha256"])
    prediction = load_npz(prediction_file)
    if signature(prediction) != receipt["output_sha256"]:
        raise ValueError(f"Invalid decoded prediction: {path}")
    return prediction, dict(
        receipt_sha256=sha(receipt_path), prediction_sha256=receipt["predictions_sha256"],
        scene_seconds=receipt["scene_seconds"], shared_model_seconds=receipt["shared_model_seconds"],
        supplied_scene_seconds=receipt["supplied_scene_seconds"], gpu=receipt["runtime"]["gpu"],
    )


def render(prediction, packet, readout):
    import torch
    from run_tco_fixed_camera import cloud
    from tco_fixed_camera_policy import gauge, homogeneous

    h, w = packet["images"].shape[-2:]
    depth = torch.from_numpy(prediction["depth"]).reshape(1, 5, h, w)
    native_pose = torch.from_numpy(prediction["extrinsics"]).reshape(1, 5, -1, 4)
    prior_k = torch.from_numpy(packet["intrs"]).reshape(1, 5, 3, 3)
    if readout == "supplied":
        prior_pose = homogeneous(torch.from_numpy(packet["extrs"]).reshape(1, 5, -1, 4))
        scale, _ = gauge(prior_pose, native_pose)
        return cloud(depth * scale, prior_pose, prior_k)
    if readout == "focal":
        decoded_k = torch.from_numpy(prediction["intrinsics"]).reshape(1, 5, 3, 3).clone()
        ix, iy = FOCAL_DIAGONAL
        decoded_k[..., ix, iy] = prior_k[..., ix, iy]
        return cloud(depth, native_pose, decoded_k)
    raise ValueError(f"Unsupported camera readout: {readout}")


def measure(cloud, truth):
    """Match upstream geometric alignment/means, skipping unused normal estimates."""
    from run_experiment import accuracy, completion, o3d, umeyama

    started = monotonic()
    surface, mask = (truth[key] for key in ("pointclouds", "valid_mask"))
    if cloud.shape != surface.shape or not np.isfinite(cloud).all() or mask.dtype != np.bool_:
        raise ValueError("Invalid scoring support")
    predicted, reference = cloud[mask], surface[mask]
    scale, rotation, translation = umeyama(predicted.T, reference.T)
    aligned = scale * np.einsum("nj,ij->ni", predicted, rotation) + translation.T
    pred_cloud, ref_cloud = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
    pred_cloud.points = o3d.utility.Vector3dVector(aligned)
    ref_cloud.points = o3d.utility.Vector3dVector(reference)
    icp = o3d.pipelines.registration.registration_icp(
        pred_cloud, ref_cloud, 0.1, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )
    pred_cloud.transform(icp.transformation)
    acc, _ = accuracy(ref_cloud.points, pred_cloud.points)
    comp, _ = completion(ref_cloud.points, pred_cloud.points)
    return dict(accuracy_mm=float(1000 * acc), completeness_mm=float(1000 * comp),
                valid_points=int(mask.sum()), align_scale=float(scale), seconds=monotonic()-started)


def model_input(model, reference, row):
    checked_file(model, row["input_file_sha256"])
    checked_file(reference, row["reference_file_sha256"])
    packet, truth = load_npz(model), load_npz(reference)
    if (input_signature(packet) != row["input_sha256"] or
            signature(dict(surface=truth["pointclouds"], mask=truth["valid_mask"])) != row["reference_sha256"]):
        raise ValueError("Decoded scoring packet differs from roster")
    return packet, truth


def read_archive(slug, method):
    seal_path = ARCHIVE / "predictions.json"
    ledger = ARCHIVE / "predictions_224x294.json"
    checked_file(ledger, read(seal_path)["ledgers"]["224x294"])
    row = next(r for r in read(ledger)["rows"] if r["job"]["slug"] == slug and r["job"]["method"] == method)
    terminal = row["attempts"][-1]
    if terminal["status"] != "completed":
        raise ValueError(f"Required archival anchor not completed: {slug}/{method}")
    parent = ARCHIVE / "cases" / "7scenes" / row["job"]["id"] / f"attempt{terminal['attempt']:02d}"
    return score_prediction(parent / "model", terminal["complete_sha256"])


def evaluate_noise(window, condition, project_only=False):
    row = window["clean"]
    slug = row["id"]
    root = ARCHIVE / "inputs" / "224x294"
    packet, truth = model_input(root / row["model_path"], root / row["reference_path"], row)
    frozen, frozen_provenance = read_archive(slug, "FrozenVGGT")
    control, control_provenance = read_archive(slug, "TCO40")
    if condition is None:
        return dict(id=slug, readout="clean", provenance=[frozen_provenance, control_provenance],
                    features=agreement(frozen, packet),
                    scores={FROZEN: measure(render(frozen, packet, "supplied"), truth),
                            "clean_train_clean_projection": measure(render(control, packet, "supplied"), truth),
                            ADAPTED: measure(render(control, packet, "focal"), truth)})
    task, _ = make_job("noise", condition, "TCO40")
    folder = completed(SCRATCH / "noise" / task["id"], task) if not project_only else None
    if folder is None and not project_only:
        return None
    noisy_path = Path(condition["packet"])
    if not noisy_path.is_absolute():
        noisy_path = SCRATCH / "noise_packets" / noisy_path.name
    checked_file(noisy_path, condition["input_file_sha256"])
    noisy_packet = load_npz(noisy_path)
    if not np.array_equal(packet["images"], noisy_packet["images"]):
        raise ValueError("Images differ between clean and noisy cells")
    provenance = [frozen_provenance, control_provenance]
    projected = PUBLIC / "noise" / "projection_cells" / f'{slug}__{condition["name"]}.json'
    use_cached = not project_only and projected.exists()
    if use_cached:
        replay = read(projected)
        if (replay["provenance"] != provenance or replay["perturbed_input_sha256"] != condition["input_sha256"]
                or replay["id"] != slug or replay["readout"] != condition["name"]):
            raise ValueError(f"Cached projection provenance differs: {projected}")
        scores = dict(replay["scores"])
    else:
        scores = dict(frozen_noisy_projection=measure(render(frozen, noisy_packet, "supplied"), truth),
                      clean_train_noisy_projection=measure(render(control, noisy_packet, "supplied"), truth))
        if condition["name"].startswith("focal_"):
            scores["clean_train_noisy_focal"] = measure(render(control, noisy_packet, "focal"), truth)
    if not project_only:
        noisy, noisy_provenance = score_prediction(folder)
        provenance.append(noisy_provenance)
        scores["noisy_train_clean_projection"] = measure(render(noisy, packet, "supplied"), truth)
        scores["noisy_train_noisy_projection"] = measure(render(noisy, noisy_packet, "supplied"), truth)
        if condition["name"].startswith("focal_"):
            scores["noisy_train_clean_focal"] = measure(render(noisy, packet, "focal"), truth)
            scores["noisy_train_noisy_focal"] = measure(render(noisy, noisy_packet, "focal"), truth)
    return dict(id=slug, readout=condition["name"], provenance=provenance,
                perturbed_input_sha256=condition["input_sha256"],
                features=agreement(frozen, noisy_packet), scores=scores)


def clean_repeat(row):
    slug = row["slug"]
    task, _ = make_job("noisecontrol", row, "TCO40")
    folder = completed(SCRATCH / "noisecontrol" / task["id"], task)
    if folder is None:
        return None
    root = ARCHIVE / "inputs" / "224x294"
    packet, truth = model_input(root / row["model_path"], root / row["reference_path"], row)
    archived, archive_receipt = read_archive(slug, "TCO40")
    repeated, repeat_receipt = score_prediction(folder)
    out = dict(id=slug, archive_receipt=archive_receipt, repeat_receipt=repeat_receipt, scores={})
    for readout in ("supplied", "focal"):
        clean = measure(render(archived, packet, readout), truth)
        repeat = measure(render(repeated, packet, readout), truth)
        out["scores"][readout] = dict(archive=clean, repeat=repeat,
                                      relative_change_percent={m:100*(repeat[m]/clean[m]-1) for m in METRICS})
    return out


def evaluate_policy(row, policy, storage_panel):
    packet, truth = model_input(Path(row["packet"]), PREP/"reference"/(row["slug"]+".npz"), row)
    results = {}
    for method in ("FrozenVGGT", "TCO40"):
        task, _ = make_job("policy", row, method)
        folder = completed(SCRATCH / storage_panel / task["id"], task)
        if folder:
            results[method] = score_prediction(folder)
    scores, timing = {}, {}
    features, choose = None, None
    if "FrozenVGGT" in results:
        prediction, receipt = results["FrozenVGGT"]
        started = monotonic()
        features = agreement(prediction, packet)
        choose = decision(features, policy)
        timing.update(decision_seconds=monotonic()-started,
                      frozen_seconds=receipt["scene_seconds"], frozen_supplied_seconds=receipt["supplied_scene_seconds"])
        scores[FROZEN] = measure(render(prediction, packet, "supplied"), truth)
    if "TCO40" in results:
        prediction, receipt = results["TCO40"]
        started = monotonic()
        adapted_pointmap = render(prediction, packet, "focal")
        focal_readout_seconds = monotonic()-started
        timing.update(adapted_focal_prepared_cpu_seconds=focal_readout_seconds,
                      adapted_native_seconds=receipt["scene_seconds"],
                      adapted_focal_seconds=receipt["shared_model_seconds"] + focal_readout_seconds)
        scores[ADAPTED] = measure(adapted_pointmap, truth)
    selected = ADAPTED if choose else FROZEN
    if choose is not None and selected in scores:
        scores["Policy"] = scores[selected]
        timing["estimated_policy_warm_seconds"] = (timing["frozen_seconds"] + timing["decision_seconds"]
                                                    + timing["adapted_focal_seconds"] if choose else
                                                    timing["frozen_supplied_seconds"] + timing["decision_seconds"])
    return dict(id=row["slug"], dataset=row["dataset"], site_group=row["site_group"], raster=row["raster"],
                features=features, adapt=choose, timings=timing, scores=scores,
                provenance={name:receipt for name, (_, receipt) in results.items()})


def cpu_task(panel, key, output):
    import torch

    if torch.cuda.is_available():
        raise RuntimeError("CPU scoring must not have access to accelerators")
    torch.set_num_threads(2)
    policy = read(PROTOCOL)["policy"]
    if panel == "noisecontrol":
        row = next(row for row, _ in jobs(panel) if row["slug"] == key)
        value = clean_repeat(row)
    elif panel in ("policy", "policy_a40", "policy_anchor"):
        row = next(row for row in policy_windows() if row["slug"] == key)
        value = evaluate_policy(row, policy, "policy" if panel == "policy_anchor" else panel)
    else:
        slug, name = key.rsplit(":", 1)
        clean = next(row for row in read(PROTOCOL)["noise"]["windows"] if row["id"] == slug)
        conditions = read(SCRATCH/"noise_jobs.json")["windows"]
        condition = next((r for r in conditions if r["slug"] == slug and r["name"] == name), None)
        if name != "clean" and condition is None:
            raise ValueError(f"Unknown noise experiment condition {key}")
        value = evaluate_noise(dict(clean=clean), condition, project_only=panel == "noise_projection")
        if value:
            value["adapt"] = decision(value["features"], policy)
    if value is not None:
        seal(output, value)


def docker_scoring(panel, keys):
    from run_tco_final_ln_local import docker_base, mount

    shell_output = SCRATCH / "score_scratch" / panel
    shell_output.mkdir(parents=True, exist_ok=True)
    if panel == "noise_projection":
        score_root = PUBLIC / "noise" / "projection_cells"
    elif panel == "noisecontrol":
        score_root = PUBLIC / "noise" / "repeat_cells"
    elif panel == "policy_a40":
        score_root = PUBLIC / "policy" / "a40_cells"
    elif panel == "policy_anchor":
        score_root = PUBLIC / "policy" / "local_anchor_cells"
    else:
        score_root = PUBLIC / panel / "cells"
    score_root.mkdir(parents=True, exist_ok=True)
    completed_keys = 0
    for key in keys:
        slug = key.replace(":", "__")
        output = score_root / f"{slug}.json"
        if output.exists():
            completed_keys += 1
            continue
        name = f"tco-reliability-cpu-{panel}-{slug.replace('_', '-').lower()}"
        command = docker_base(name, False)
        position = command.index("create")
        command[position:position+1] = ["run", "--rm"]
        command.extend(mount(PUBLIC, "/workspace/results/" + PUBLIC.name))
        command.extend(mount(SCRATCH, SCRATCH.as_posix().replace("E:/", "/e/")))
        command.extend(mount(PREP, PREP.as_posix().replace("E:/", "/e/")))
        if panel in ("noise", "noisecontrol", "noise_projection"):
            command.extend(mount(ARCHIVE, ARCHIVE.as_posix().replace("E:/", "/e/")))
        command.extend(mount(shell_output, "/cpu-output", writable=True))
        command.extend([IMAGE, "python", "-u", "scripts/score_tco_camera_reliability_policy_noise.py",
                        panel, "--cpu-key", key, "--cpu-output", f"/cpu-output/{slug}.json"])
        subprocess.run(command, check=True, timeout=1200, cwd=ROOT)
        candidate = shell_output / f"{slug}.json"
        if candidate.is_file():
            seal(output, read(candidate))
            print("Scored", key, flush=True)
            completed_keys += 1
    return completed_keys


def ready_keys(panel):
    if panel == "noise_projection":
        return [f'{row["slug"]}:{row["name"]}' for row, _ in jobs("noise")]
    if panel == "noise":
        clean = [f'{r["id"]}:clean' for r in read(PROTOCOL)["noise"]["windows"]]
        noisy = [f'{row["slug"]}:{row["name"]}' for row, _ in ready_noise()]
        return clean + noisy
    if panel == "noisecontrol":
        methods = ("TCO40",)
        roster = [row for row, _ in jobs(panel)]
    else:
        methods = ("FrozenVGGT", "TCO40")
        roster = policy_windows()
    ready = []
    for row in roster:
        case_jobs = [make_job("policy" if panel == "policy_a40" else panel, row, method)[0] for method in methods]
        if all(completed(SCRATCH/panel/task["id"], task) is not None for task in case_jobs):
            ready.append(row["slug"])
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("noise", "noisecontrol", "noise_projection", "policy", "policy_a40", "policy_anchor"))
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--cpu-key")
    parser.add_argument("--cpu-output", type=Path)
    parser.add_argument("--watch-minutes", type=float, default=0)
    args = parser.parse_args()
    if args.cpu_key:
        cpu_tasks_in_container(args.panel, args.cpu_key, args.cpu_output)
        return
    committed(PROTOCOL)
    if args.panel in ("policy", "policy_a40", "policy_anchor") and args.keys:
        policy_windows()
    deadline = monotonic() + args.watch_minutes * 60
    expected = {"noise": 28, "noise_projection": 24, "noisecontrol": 4, "policy": 6, "policy_a40": 6, "policy_anchor": 1}[args.panel]
    while True:
        keys = args.keys or ready_keys(args.panel)
        scored = docker_scoring(args.panel, keys)
        if scored >= expected or monotonic() >= deadline:
            break
        sleep(25)


def ready_noise():
    from run_tco_camera_reliability_policy_noise import jobs

    for row, method in jobs("noise"):
        task, _ = make_job("noise", row, method)
        if completed(SCRATCH/"noise"/task["id"], task):
            yield row, method


def cpu_tasks_in_container(panel, key, output):
    import run_tco_camera_reliability_policy_noise as runner

    global ARCHIVE, PREP, SCRATCH
    remap = lambda path: Path(path.as_posix().replace("E:/", "/e/"))
    SCRATCH, PREP, ARCHIVE = map(remap, (SCRATCH, PREP, ARCHIVE))
    runner.SCRATCH, runner.PREP, runner.ARCHIVE = SCRATCH, PREP, ARCHIVE
    runner.committed = lambda path: None  # Host verified exact committed packets prior to the isolated mount.
    cpu_task(panel, key, output)


if __name__ == "__main__":
    main()
