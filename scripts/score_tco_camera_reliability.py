"""Replay cached focal and same-camera depth comparisons without model forwards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import subprocess
from time import perf_counter
from uuid import uuid4

from score_tco_fresh_focal import REGISTER as SOURCE_REGISTER, SCRATCH as SOURCE_RUN
from score_tco_fresh_focal import read_prediction, require, scoring_plan, verify_frozen_supplied
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


STUDY = "tco_camera_reliability_v1"
OUTPUT = ROOT / "results" / STUDY / "calibration"
SCRATCH = SOURCE_RUN.parent / STUDY / "calibration"
RAW = Path("E:/ResearchData/TCO/data/7scenes")
PANELS = {"low": "224x294", "high": "392x518"}
ENDPOINTS = ("accuracy_mm", "completeness_mm")
FOCAL_ARMS = ("native", "525_fx", "525_fy", "525_both", "554_fx", "554_fy", "554_both",
              "vertical_aspect", "high_frozen")
CAMERAS = ("supplied", "frozen", "adapted")
DEPTHS = ("frozen", "adapted")


def residual_visibility(surface, mask, poses, intrinsics, depths, scales):
    """Use geometric visibility and same-supplied-camera axial residuals at the center view."""
    import numpy as np

    height, width = mask.shape[1:]
    valid = mask[2]
    support = np.zeros(int(valid.sum()), dtype=np.uint8)
    in_frame = support.copy()
    for index in (0, 1, 3, 4):
        pose = poses[index]
        camera = surface[2][valid] @ pose[:3, :3].T + pose[:3, 3]
        z = camera[:, 2]
        pixels = camera @ intrinsics[index].T
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = np.rint(pixels[:, :2] / z[:, None])
        inside = ((z > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < width)
                  & (xy[:, 1] >= 0) & (xy[:, 1] < height))
        x, y = xy[inside].astype(int).T
        truth = surface[index, y, x] @ pose[2, :3] + pose[2, 3]
        consistent = mask[index, y, x] & (np.abs(truth - z[inside]) <= np.maximum(.05, .03 * z[inside]))
        in_frame[inside] += 1
        support[inside] += consistent
    truth = surface[2][valid] @ poses[2, 2, :3] + poses[2, 2, 3]
    residuals = {name: 1000 * np.abs(depth[2][valid] * scales[name] - truth) for name, depth in depths.items()}
    groups = {"no_supported_neighbor": support == 0, "any_supported_neighbor": support > 0}
    strata = {}
    for name, subset in groups.items():
        count = int(subset.sum())
        strata[name] = dict(count=count, fraction=float(subset.mean()),
                            mean_abs_axial_error_mm={source: float(error[subset].mean()) if count else None
                                                     for source, error in residuals.items()},
                            median_abs_axial_error_mm={source: float(np.median(error[subset])) if count else None
                                                       for source, error in residuals.items()})
    return dict(strata=strata, in_frame_neighbor_count=np.bincount(in_frame, minlength=5).tolist(),
                depth_consistent_neighbor_count=np.bincount(support, minlength=5).tolist())


def score_window(task):
    import numpy as np
    import torch
    from audit_tco_camera_reliability import resize_affine
    from calibration_audit import NOMINAL_FOCAL
    from run_tco_fixed_camera import cloud
    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric
    from tco_fixed_camera_policy import gauge, homogeneous

    require(not torch.cuda.is_available(), "CUDA must be disabled")
    torch.set_num_threads(2)
    low, high = task["low"], task["high"]
    row = low["window"]
    raster = row["raster"]
    require(row["frames"] == high["window"]["frames"] and row["recording"] == high["window"]["recording"],
            "Cross-raster views must match")
    packet_path, ref_path = (Path("/inputs") / row[key] for key in ("model", "reference"))
    require(sha(packet_path) == row["input_file_sha256"] and sha(ref_path) == row["reference_file_sha256"],
            "Low-raster packet files changed")
    with np.load(packet_path, allow_pickle=False) as packet, np.load(ref_path, allow_pickle=False) as ref:
        images, poses, intrinsics = (packet[key] for key in ("images", "extrs", "intrs"))
        surface, mask = (ref[key] for key in ("pointclouds", "valid_mask"))
    require(signature(dict(rgb=images, poses=poses, intrinsics=intrinsics)) == row["input_sha256"]
            and signature(dict(surface=surface, mask=mask)) == row["reference_sha256"]
            and mask.sum((1, 2)).tolist() == row["valid_points"], "Decoded reference or model packet changed")
    frozen, frozen_maps, frozen_receipt = read_prediction(low["predictions"]["FrozenVGGT"])
    adapted, _, adapted_receipt = read_prediction(low["predictions"]["TCO40"])
    high_frozen, _, high_receipt = read_prediction(high["predictions"]["FrozenVGGT"])
    hi_adapted_receipt = None
    if high["predictions"]["TCO40"] is not None:
        high_adapted, _, hi_adapted_receipt = read_prediction(high["predictions"]["TCO40"])
    supplied_replay = verify_frozen_supplied(frozen, frozen_maps["canonical_supplied"], poses, intrinsics,
                                            raster, frozen_receipt["final_predicted_scale"])
    arrays = dict(frozen=frozen, adapted=adapted)
    axial = {name: torch.from_numpy(item["depth"]).reshape(1, 5, *raster) for name, item in arrays.items()}
    pose = {name: homogeneous(torch.from_numpy(item["extrinsics"]).reshape(1, 5, -1, 4))
            for name, item in arrays.items()}
    pose["supplied"] = homogeneous(torch.from_numpy(poses).reshape(1, 5, -1, 4))
    k = {name: torch.from_numpy(item["intrinsics"]).reshape(1, 5, 3, 3) for name, item in arrays.items()}
    k["supplied"] = torch.from_numpy(intrinsics).reshape(1, 5, 3, 3)
    native = k["adapted"]
    require(torch.isfinite(native).all() and torch.all(native[..., :2, 2] == torch.tensor(raster[::-1]) / 2),
            "Adapted decoder principal point changed")
    for intrinsic in k.values():
        require(torch.isfinite(intrinsic).all() and torch.all(intrinsic[..., (0, 1), (0, 1)] > 0)
                and torch.all(intrinsic[..., (0, 1, 2, 2), (1, 0, 0, 1)] == 0)
                and torch.all(intrinsic[..., 2, 2] == 1), "Expected a zero-skew pinhole matrix")
    low_affine = resize_affine(*raster)
    high_affine = resize_affine(*high["window"]["raster"])
    transport = low_affine @ np.linalg.inv(high_affine)
    high_k = np.asarray(high_frozen["intrinsics"]).reshape(5, 3, 3)
    k_focal = {"native": native}
    for label, source_focal in (("525", 525), ("554", NOMINAL_FOCAL)):
        for suffix, axes in (("fx", (0,)), ("fy", (1,)), ("both", (0, 1))):
            change = native.clone()
            for axis in axes:
                change[..., axis, axis] = source_focal * low_affine[axis, axis]
            k_focal[f"{label}_{suffix}"] = change
    def aspect_readout():
        changed = native.clone()
        changed[..., 0, 0] = native[..., 1, 1] * (low_affine[0, 0] / low_affine[1, 1])
        return changed

    def high_frozen_readout():
        changed = native.clone()
        mapped = transport @ high_k
        for axis in (0, 1):
            changed[..., axis, axis] = torch.from_numpy(mapped[:, axis, axis])
        return changed

    latency_ms = {}
    for name, builder in (("native", lambda: native), ("vertical_aspect", aspect_readout),
                          ("high_frozen", high_frozen_readout)):
        k_focal[name] = builder()
        cloud(axial["adapted"], pose["adapted"], k_focal[name])
        timings = []
        for _ in range(11):
            start = perf_counter()
            cloud(axial["adapted"], pose["adapted"], builder())
            timings.append(1000 * (perf_counter() - start))
        latency_ms[name] = timings
    scores, point_hashes = {}, {}

    def measure(name, points):
        point_hashes[name] = signature(dict(points=points))
        scores[name] = metric(points, images, surface, mask, row["seed"])

    focal_xy = {}
    for arm in FOCAL_ARMS:
        intrinsic = k_focal[arm]
        focal_xy[arm] = intrinsic[0, :, (0, 1), (0, 1)].tolist()
        points = cloud(axial["adapted"], pose["adapted"], intrinsic)
        if arm == "native":
            np.testing.assert_allclose(points, adapted["canonical"], atol=2e-5, rtol=2e-5)
            native_replay = float(np.abs(points - adapted["canonical"]).max())
        measure(arm, points)
    scale_reports, scalar = {}, {}
    for camera in CAMERAS:
        scale_reports[camera], scalar[camera] = {}, {}
        for depth_type in DEPTHS:
            scale, scale_report = gauge(pose[camera], pose[depth_type])
            scale_reports[camera][depth_type] = scale_report
            scalar[camera][depth_type] = float(scale)
            if camera == depth_type == "adapted":
                require(float(scale) == 1, "Adapted same-native scale must be 1")
                continue  # The native focal control has identical points.
            points = cloud(axial[depth_type] * scale, pose[camera], k[camera])
            if camera == depth_type == "frozen":
                np.testing.assert_allclose(points, frozen["canonical"], atol=2e-5, rtol=2e-5)
            measure(f"same_{camera}_{depth_type}", points)
    visibility = None
    if row["recording"].split("/")[0] in {"office", "stairs"}:
        visibility = residual_visibility(surface, mask, poses, intrinsics,
                                         {key: value[0].numpy() for key, value in axial.items()}, scalar["supplied"])
    return dict(window=row, scores=scores, focal_xy_px=focal_xy, point_sha256=point_hashes,
                cpu_output_side_latency_ms=latency_ms,
                camera_gauge=scale_reports, visibility=visibility, frozen_supplied_replay_max=supplied_replay,
                adapted_native_replay_max=native_replay, mask_sha256=signature(dict(mask=mask)),
                native_focal_xy_px={source: intr[0, :, (0, 1), (0, 1)].tolist() for source, intr in k.items()},
                high_frozen_focal_xy_px=high_k[:, (0, 1), (0, 1)].tolist(),
                high_adapted_focal_xy_px=(high_adapted["intrinsics"].reshape(5, 3, 3)[:, (0, 1), (0, 1)].tolist()
                                         if hi_adapted_receipt is not None else None),
                high_to_low_pixel_transform=transport.tolist(),
                prediction_receipts=dict(low_frozen=frozen_receipt, low_adapted=adapted_receipt,
                                         high_frozen=high_receipt, high_adapted=hi_adapted_receipt))


def receipt_path(root, task):
    return root / f"{task['low']['window']['id']}.json"


def score_and_save(task):
    target = receipt_path(Path("/scores"), task)
    output = score_window(task)
    temp = target.with_suffix(f".{uuid4().hex}.tmp")
    seal(temp, dict(task=task, result=output))
    temp.rename(target)
    print(target.name, flush=True)


def run_docker(tasks, scores, raw, workers):
    from run_profiled_d0_local import DOCKER
    from run_tco_final_ln_local import docker_base, mount

    name = "tco-camera-calibration-" + uuid4().hex[:12]
    attempt = scores.parent / name
    seal(attempt / "tasks.json", dict(tasks=tasks))
    command = docker_base(name)
    command[command.index("--label") + 1] = "tco.study=camera_reliability_calibration"
    command[command.index("--cpus") + 1] = str(2 * workers)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        command[command.index(key + "=3")] = key + "=2"
    command[command.index("create"):command.index("create") + 1] = ["run", "--rm"]
    command += mount(attempt / "tasks.json", "/tasks.json") + mount(SOURCE_RUN / "inputs", "/inputs")
    command += mount(SOURCE_RUN / "cases", "/cases") + mount(raw, "/native") + mount(scores, "/scores", True)
    command += [IMAGE, "python", "-B", "-u", "scripts/score_tco_camera_reliability.py", "--inside",
                "--workers", str(workers)]
    print(f"Scoring {len(tasks)} pending windows. Log {attempt / 'stdout.log'}", flush=True)
    with (attempt / "stdout.log").open("xb") as log:
        try:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=240 + 720 * len(tasks))
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)


def inside(workers):
    from audit_tco_camera_reliability import raw_closure

    for panel in PANELS.values():
        root = Path("/inputs") / panel
        path = Path("/scores") / f"closure_{panel}.json"
        manifest = root / "manifest.json"
        if path.is_file():
            require(read(path)["manifest_sha256"] == sha(manifest), "Raw closure manifest changed")
        else:
            seal(path, dict(manifest_sha256=sha(manifest),
                            **raw_closure(read(manifest), root, Path("/native"))))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(score_and_save, read("/tasks.json")["tasks"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--registration-sha256")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.inside:
        inside(args.workers)
        return
    if args.registration is None or sha(args.registration) != args.registration_sha256:
        parser.error("A matching calibration registration SHA-256 is required")
    plan = scoring_plan(SOURCE_RUN, SOURCE_REGISTER)
    by_panel = {side: {row["window"]["id"]: row for row in plan["tasks"]
                       if "x".join(map(str, row["window"]["raster"])) == panel}
                for side, panel in PANELS.items()}
    require(len(by_panel["low"]) == 12 and by_panel["low"].keys() == by_panel["high"].keys(),
            "Expected 12 paired low/high windows")
    code_hashes = {filename: sha(ROOT / "scripts" / filename)
                   for filename in ("audit_tco_camera_reliability.py", "score_tco_camera_reliability.py")}
    tasks = [dict(low=low, high=by_panel["high"][name], registration_sha256=args.registration_sha256,
                  code_sha256=code_hashes) for name, low in by_panel["low"].items()]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    scores = SCRATCH / "scores"
    scores.mkdir(exist_ok=True)
    pending = []
    for task in tasks:
        path = receipt_path(scores, task)
        if path.is_file():
            require(read(path)["task"] == task, f"Score cache inputs changed: {path}")
        else:
            pending.append(task)
    if pending or any(not (scores / f"closure_{panel}.json").is_file() for panel in PANELS.values()):
        run_docker(pending, scores, args.raw, args.workers)
    from report_tco_camera_reliability_calibration import publish

    publish(OUTPUT, scores, tasks, plan, args.registration_sha256, code_hashes)


if __name__ == "__main__":
    main()
