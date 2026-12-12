"""Verify upstream preprocessing and score isolated recovery/sweep predictions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median
import subprocess
from uuid import uuid4

from run_tco_camera_reliability_raster import (
    PUBLIC, REGISTER, SCRATCH, SOURCE, STUDY, case_dir, history, observe_gpu_quiet, packet_root,
    progress, raster_key,
)
from tco_final_ln_protocol import IMAGE, read, seal, sha
from tco_six120_protocol import require


METRICS = ("accuracy_mm", "completeness_mm")
OUT = SCRATCH / "raster_scores"
IN_TABLE = Path("/task.json")
IN_RUNS = Path("/runs")
IN_SCORES = Path("/raster_scores")


def task_path(task):
    return IN_SCORES / (task.get("cache_key", task["job"]["id"]) + ".json")


def upstream_check(entries):
    import numpy as np
    import run_experiment  # Set up the pinned upstream package paths.
    from vggt.utils.load_fn import load_and_preprocess_images

    views = 0
    for task in entries:
        window = task["window"]
        if window["raster"] != [392, 518]:
            continue
        sources = [Path("/source") / (stem + ".color.png") for stem in window["source_frame_ids"]]
        upstream = load_and_preprocess_images([str(path) for path in sources], mode="crop").numpy()
        path = IN_RUNS / task["packet_root"] / window["model_path"]
        require(sha(path) == window["input_file_sha256"], f"Changed endpoint packet: {path}")
        with np.load(path, allow_pickle=False) as packet:
            require(np.array_equal(upstream, packet["images"]), f"Upstream preprocessing differs: {window['id']}")
        views += len(sources)
    require(views == 60, f"Expected 60 verified views, saw {views}")
    seal(IN_SCORES / "upstream_518_audit.json", dict(
        mode="crop", width=518, height=392, views=views, windows=views // 5,
        pixelwise_exact=True, upstream_source_sha256=sha(
            Path("third_party/TCO/base_models/vggt/vggt/utils/load_fn.py")),
    ))


def camera_diagnostics(predicted_k, supplied_k, predicted_pose, supplied_pose):
    import numpy as np

    predicted_k, supplied_k = (value.reshape(5, 3, 3).astype(np.float64)
                               for value in (predicted_k, supplied_k))
    predicted_f, supplied_f = (value[:, (0, 1), (0, 1)] for value in (predicted_k, supplied_k))
    ratio = predicted_f / supplied_f
    require(np.isfinite(ratio).all() and (ratio > 0).all(), "Invalid focal ratios")

    def poses(value):
        value = value.reshape(5, -1, 4).astype(np.float64)
        rotations = value[:, :3, :3]
        centers = -np.einsum("nkj,nk->nj", rotations, value[:, :3, 3])
        return rotations, centers

    rp, cp = poses(predicted_pose)
    rs, cs = poses(supplied_pose)
    angles, pred_dist, supplied_dist = [], [], []
    for i in range(5):
        for j in range(i + 1, 5):
            discrepancy = (rp[j] @ rp[i].T) @ (rs[j] @ rs[i].T).T
            angles.append(float(np.degrees(np.arccos(np.clip((np.trace(discrepancy) - 1) / 2, -1, 1)))))
            pred_dist.append(np.linalg.norm(cp[j] - cp[i]))
            supplied_dist.append(np.linalg.norm(cs[j] - cs[i]))
    p, s = np.asarray(pred_dist), np.asarray(supplied_dist)
    pn, sn = np.linalg.norm(p), np.linalg.norm(s)
    return dict(focal_predicted_over_supplied_xy=ratio.tolist(),
                focal_log_disagreement_xy=np.log(ratio).tolist(),
                predicted_pixel_aspect_fx_over_fy=(predicted_f[:, 0] / predicted_f[:, 1]).tolist(),
                supplied_pixel_aspect_fx_over_fy=(supplied_f[:, 0] / supplied_f[:, 1]).tolist(),
                relative_rotation_error_deg=angles,
                relative_baseline_shape_rmse=float(np.sqrt(np.mean((p / pn - s / sn) ** 2)))
                if pn > 0 and sn > 0 else None)


def score_task(task):
    import numpy as np
    import torch
    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric
    from score_tco_fresh_focal import build_factorial, verify_frozen_supplied

    target = task_path(task)
    if target.is_file():
        require(read(target)["task"] == task, f"Existing score refers to a different task: {target}")
        return

    require(not torch.cuda.is_available(), "Reference scoring must use CPU")
    torch.set_num_threads(2)
    window, job = task["window"], task["job"]
    packet_root_dir = IN_RUNS / task["packet_root"]
    model = IN_RUNS / task["case"] / "model"
    complete_path = model / "complete.json"
    receipt = read(complete_path)
    device = task.get("device", "NVIDIA GeForce RTX 3080")
    expected_billing = 0 if device == "NVIDIA GeForce RTX 3080" else None
    require(sha(complete_path) == task["receipt_sha256"] and all(receipt.get(k) == v for k, v in job.items())
            and receipt["runtime"]["gpu"] == device
            and receipt["rental_compute_usd"] == expected_billing and receipt["cap_mib"] == 8960
            and receipt["completed_adam_updates"] == job["steps"], f"Unexpected model receipt for {job['id']}")

    def load_arrays(path, file_hash):
        require(sha(path) == file_hash, f"Changed array file: {path}")
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive)

    packet = load_arrays(packet_root_dir / window["model_path"], job["input_file_sha256"])
    gt = load_arrays(packet_root_dir / window["reference_path"], window["reference_file_sha256"])
    images, poses, intrinsics = (packet[key] for key in ("images", "extrs", "intrs"))
    surface, mask = gt["pointclouds"], gt["valid_mask"]
    require(signature(dict(rgb=images, poses=poses, intrinsics=intrinsics)) == job["input_sha256"]
            and signature(dict(surface=surface, mask=mask)) == window["reference_sha256"]
            and mask.reshape(5, -1).sum(1).tolist() == window["valid_reference_points_per_view"],
            f"Decoded packet or reference support changed for {job['id']}")

    pred = load_arrays(model / "prediction.npz", receipt["predictions_sha256"])
    readouts = load_arrays(model / "readouts.npz", receipt["readouts_sha256"])
    require(signature(pred) == receipt["output_sha256"] and
            signature(readouts) == receipt["readouts_array_sha256"] and
            np.array_equal(pred["canonical"], readouts["canonical_native"]),
            f"Decoded prediction changed for {job['id']}")
    maps = dict(native=pred["canonical"], supplied=readouts["canonical_supplied"])
    if job["steps"]:
        factorial, _ = build_factorial(pred, intrinsics, job["raster"])
        maps["supplied_focal"] = factorial["TCOFocalOnly"]
    else:
        verify_frozen_supplied(pred, maps["supplied"], poses, intrinsics, job["raster"],
                               receipt["final_predicted_scale"])
    diagnostics = camera_diagnostics(pred["intrinsics"], intrinsics, pred["extrinsics"], poses)
    scores = {name: metric(points, images, surface, mask, job["seed"]) for name, points in maps.items()}
    resources = {key: receipt.get(key) for key in (
        "scene_seconds", "cold_seconds", "checkpoint_seconds", "peak_allocated", "peak_reserved",
        "supplied_scene_seconds", "supplied_peak_allocated", "supplied_peak_reserved", "cuda_free_before",
        "cuda_free_after", "cuda_device_total", "allocation_retries", "oom_count",
        "depth_backward", "camera_head_calls", "adam_state_counts",
    )}
    seal(target, dict(task=task, diagnostics=diagnostics, scores=scores, resources=resources))
    print(job["id"], "scored", flush=True)


def collect(record, queue):
    if queue == "recovery":
        groups = [(entry, "standard") for entry in record["originals"]]
        groups += [(entry, "recovery") for entry in record["recovery"]]
    else:
        groups = [(entry, "resolution") for entry in record["resolution"]]
        groups += [(entry, "lanczos_control") for entry in record["originals"]
                   if entry["cohort"] == "fresh" and entry["job"]["method"] == "FrozenVGGT"]
        for job in read(Path(__file__).resolve().parents[1] / "manifests/tco_fresh_focal_v1.json")["jobs"]:
            if job["method"] == "FrozenVGGT" and job["raster"] == [224, 294]:
                from run_tco_fresh_focal_3080 import INPUT_MANIFESTS, attempts

                manifest = INPUT_MANIFESTS["224x294"]
                window, = (row for row in read(manifest)["windows"] if row["id"] == job["slug"])
                groups.append((dict(cohort="fresh", job=job, window=window, attempts=attempts(job)),
                               "lanczos_control"))
    rows = []
    for entry, source in groups:
        original = source in ("standard", "lanczos_control")
        attempts, state = history(entry, original=original)
        all_attempts = []
        for row in attempts:
            directory = case_dir(entry, row["attempt"], original=original)
            start_path = directory / "start.json"
            all_attempts.append(dict(row, **progress(directory), start_quiet=read(start_path).get("quiet")
                                     if start_path.is_file() else None))
        job = entry["job"]
        result = dict(source=source, cohort=entry["cohort"], job=job, status=state, attempts=all_attempts)
        if source == "recovery":
            result["original_id"] = entry["original_id"]
        if state == "completed":
            last = attempts[-1]
            root = packet_root(entry)
            if original and job["raster"] == [224, 294]:
                root = root.parent / "224x294"
            result["score_task"] = dict(job=job, window=entry["window"], receipt_sha256=last["complete_sha256"],
                                        packet_root=root.relative_to(SCRATCH.parent).as_posix(),
                                        case=case_dir(entry, last["attempt"], original=original)
                                        .relative_to(SCRATCH.parent).as_posix())
        rows.append(result)
    return rows


def run_cpu(tasks, workers, audit, co_schedule):
    from run_tco_final_ln_local import DOCKER, docker_base, mount
    from run_tco_frontier_confirmation import host_lock

    OUT.mkdir(parents=True, exist_ok=True)
    name = "tco-camera-raster-score-" + uuid4().hex[:12]
    work = SCRATCH / "score_jobs" / name
    plan = work / "task.json"
    seal(plan, dict(tasks=tasks, audit=audit))
    command = docker_base(name)
    command[command.index("--label") + 1] = f"tco.study={STUDY}_raster_score"
    command[command.index("--cpus") + 1] = str(2 * workers)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        command[command.index(key + "=3")] = key + "=2"
    command[command.index("create"):command.index("create") + 1] = ["run", "--rm"]
    command += mount(plan, IN_TABLE.as_posix()) + mount(SCRATCH.parent, IN_RUNS.as_posix())
    command += mount(OUT, IN_SCORES.as_posix(), True) + mount(SOURCE, "/source")
    command += [IMAGE, "python", "-B", "-u", "scripts/score_tco_camera_reliability_raster.py",
                "--inside", "--workers", str(workers)]
    with (nullcontext() if co_schedule else host_lock()), (work / "stdout.log").open("xb") as log:
        if not co_schedule:
            observe_gpu_quiet()
        print(f"Scoring log: {work / 'stdout.log'}", flush=True)
        try:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180 + 720 * len(tasks))
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)


def report(rows, queue):
    baselines = {}
    for row in rows:
        task = row.pop("score_task", None)
        if task is None:
            continue
        path = OUT / task_path(task).name
        if not path.is_file():
            continue
        result = read(path)
        require(result["task"] == task, f"Stale score: {path}")
        row.update({key: value for key, value in result.items() if key != "task"})
        job = row["job"]
        if job["method"] == "FrozenVGGT" and row["source"] in ("standard", "lanczos_control"):
            baselines[row["cohort"], job["slug"], raster_key(job["raster"])] = row["scores"]

    groups = defaultdict(list)
    for row in rows:
        job = row["job"]
        groups[row["source"], row["cohort"], job["method"], raster_key(job["raster"])].append(row)
        if "scores" not in row:
            continue
        if job["steps"] == 0:
            reference = row["scores"]
        else:
            reference = baselines.get((row["cohort"], job["slug"], raster_key(job["raster"])))
        if reference is not None:
            row["gain_percent"] = {
                name: {f"vs_frozen_{ref}": {metric: 100 * (1 - score[metric] / ref_score[metric])
                                            for metric in METRICS}
                       for ref, ref_score in reference.items()}
                for name, score in row["scores"].items()
            }

    summary = []
    for (source, cohort, method, raster), group in sorted(groups.items()):
        scored = [row for row in group if "scores" in row]
        summary.append(dict(source=source, cohort=cohort, method=method, raster=raster,
                            statuses=dict(Counter(row["status"] for row in group)), scored=len(scored),
                            measurements=summarize_scored(scored) if scored else None))
    gathered = dict(study=STUDY, queue=queue, registry_sha256=sha(REGISTER), rows=rows, summary=summary,
                    rental_compute_usd=None if any(row["source"].startswith("a40_") for row in rows) else 0)
    if queue == "resolution":
        audit = OUT / "upstream_518_audit.json"
        gathered["upstream_518_audit"] = read(audit) if audit.is_file() else None
        gathered["paired_raster_camera_differences"] = paired_raster_differences(rows)
        from run_tco_camera_reliability_cached import PROOF, SUPPLEMENT

        if PROOF.is_file():
            proof = read(PROOF)
            supplement = read(SUPPLEMENT)
            require(proof["supplement_sha256"] == sha(SUPPLEMENT), "Cached checkpoint parity seal changed")
            gathered["checkpoint_storage"] = dict(parity=proof, cpu_load_benchmark=supplement["benchmark"],
                                                   per_storage=checkpoint_storage_summary(rows))
    else:
        gathered["coverage"] = recovery_coverage(rows)
        rental_path = PUBLIC / "recovery" / "rental.json"
        if rental_path.is_file() and any(row["source"].startswith("a40_") for row in rows):
            gathered["rental_receipt"] = read(rental_path)
            gathered["rental_compute_usd"] = gathered["rental_receipt"][
                "session_credit_decrease_usd_at_displayed_precision"]
        anchor = [row for row in rows if row["source"] == "a40_anchor" and "scores" in row]
        if anchor:
            cloud, = anchor
            local, = (row for row in rows if row["source"] == "standard" and row["job"]["id"] == cloud["original_id"]
                      and "scores" in row)
            gathered["a40_anchor_comparison"] = dict(
                id=cloud["original_id"],
                relative_error_percent_by_readout={
                    arm: {key: 100 * (cloud["scores"][arm][key] / local["scores"][arm][key] - 1)
                          for key in METRICS}
                    for arm in cloud["scores"]
                },
                warm_scene_seconds_a40=cloud["resources"]["scene_seconds"],
                warm_scene_seconds_rtx3080=local["resources"]["scene_seconds"],
                peak_allocated_mib_a40=cloud["resources"]["peak_allocated"] / 2**20,
                peak_allocated_mib_rtx3080=local["resources"]["peak_allocated"] / 2**20,
            )
    target = PUBLIC / queue / "results.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(f".{uuid4().hex}.tmp")
    seal(temp, gathered)
    temp.replace(target)
    write_table(rows, target.with_suffix(".csv"))
    write_markdown(gathered, target.with_name("RESULTS.md"))


def checkpoint_storage_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["source"] == "resolution" and "resources" in row:
            start = row["attempts"][-1].get("start_quiet") or {}
            groups[start.get("checkpoint_storage", "windows_bind")].append(row)
    return {
        storage: dict(scored=len(members),
                      median_checkpoint_seconds=median(row["resources"]["checkpoint_seconds"] for row in members),
                      median_cold_seconds=median(row["resources"]["cold_seconds"] for row in members),
                      median_scene_seconds=median(row["resources"]["scene_seconds"] for row in members),
                      median_occupied_seconds=median(row["attempts"][-1]["occupied_seconds"] for row in members))
        for storage, members in groups.items()
    }


def recovery_coverage(rows):
    groups = defaultdict(list)
    for row in rows:
        job = row["job"]
        if job["steps"] and row["source"] != "a40_anchor":
            groups[row["cohort"], job["method"]].append(row)
    output = []
    for (cohort, method), group in sorted(groups.items()):
        initial = [row for row in group if row["source"] == "standard"]
        retries = [row for row in group if row["source"] in ("recovery", "a40_recovery")]
        completed = [row for row in initial if row["status"] == "completed"]
        seen = {row["job"]["id"] for row in completed}
        for row in retries:
            if row["status"] == "completed":
                require(row["original_id"] not in seen,
                        f"Multiple scored attempts for an original timeout: {row['original_id']}")
                completed.append(row)
                seen.add(row["original_id"])
        scored = [row for row in completed if "scores" in row and "gain_percent" in row]
        recordings = defaultdict(list)
        for row in scored:
            recordings[row["job"]["recording"]].append(row)
        room_means = {}
        for arm in ("native", "supplied_focal", "supplied"):
            room_means[arm] = {
                name: {
                    "mean_error_mm": {metric: mean(row["scores"][arm][metric] for row in members)
                                      for metric in METRICS},
                    "mean_gain_vs_frozen_supplied_percent": {
                        metric: mean(row["gain_percent"][arm]["vs_frozen_supplied"][metric] for row in members)
                        for metric in METRICS},
                }
                for name, members in recordings.items()
            }
        macro_gain = {
            arm: {metric: mean(values["mean_gain_vs_frozen_supplied_percent"][metric]
                               for values in rooms.values()) for metric in METRICS}
            for arm, rooms in room_means.items() if rooms
        }
        by_stride = defaultdict(list)
        for row in scored:
            by_stride[row["job"]["stride_frames"]].append(row)
        strides = sorted({row["job"]["stride_frames"] for row in initial})
        short, long = strides[0], strides[-1]
        contacts = {stride: {row["job"]["recording"]: row for row in by_stride[stride]}
                    for stride in (short, long)}
        paired = sorted(contacts[short].keys() & contacts[long].keys())
        far_minus_near = {
            arm: {
                recording: {
                    metric: contacts[long][recording]["gain_percent"][arm]["vs_frozen_supplied"][metric]
                    - contacts[short][recording]["gain_percent"][arm]["vs_frozen_supplied"][metric]
                    for metric in METRICS
                }
                for recording in paired
            }
            for arm in ("native", "supplied_focal")
        }
        output.append(dict(
            cohort=cohort, method=method, planned=len(initial),
            primary_completed=sum(row["status"] == "completed" for row in initial),
            completed_after_supplement=len(completed),
            scored_after_supplement=sum("scores" in row for row in completed),
            paired_recordings=len(recordings),
            per_recording=room_means,
            recording_macro_gain_vs_frozen_supplied_percent=macro_gain,
            stride_means={
                stride: dict(paired_windows=len(members), mean_gain_vs_frozen_supplied_percent={
                    arm: {metric: mean(row["gain_percent"][arm]["vs_frozen_supplied"][metric] for row in members)
                          for metric in METRICS}
                    for arm in ("native", "supplied_focal")
                })
                for stride, members in sorted(by_stride.items())
            },
            wide_minus_short=dict(
                wide_stride=long, short_stride=short, paired_recordings=len(paired), per_recording_pp=far_minus_near,
                mean_pp={arm: {metric: mean(values[metric] for values in arms.values()) for metric in METRICS}
                         for arm, arms in far_minus_near.items() if arms},
            ),
            outcomes_by_hardware={
                source: dict(Counter(row["status"] for row in retries if row["source"] == source))
                for source in ("recovery", "a40_recovery")
            },
        ))
    return output


def write_markdown(result, path):
    def number(value, digits=2):
        return f"{value:.{digits}f}"

    queue = result["queue"]
    if queue == "resolution":
        lines = [
            "# Frozen VGGT camera predictions across five rasters", "",
            "Each bicubic raster uses the same 12 five-view windows from six 7-Scenes recordings. "
            "Resize dimensions follow the upstream crop-mode rounding rule and require no crop for these images. "
            "The historical Lanczos endpoints use the same reference support at their respective rasters.", "",
        ]
        audit = result.get("upstream_518_audit")
        if audit:
            lines += [f"The 392 × 518 RGB tensors matched the pinned upstream loader bit for bit across "
                      f"all {audit['views']} views.", ""]
        lines += [
            "| Resize | Raster (H × W) | Scored / planned | Predicted / supplied focal x, y | "
            "Median absolute log disagreement x, y | Predicted / supplied pixel aspect | "
            "Median pose rotation error | Warm scene | Peak allocated |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for group in result["summary"]:
            data = group["measurements"]
            name = "Bicubic" if group["source"] == "resolution" else "Lanczos"
            total = sum(group["statuses"].values())
            pre = f"| {name} | {group['raster'].replace('x', ' × ')} | {group['scored']}/{total}"
            if data is None:
                lines.append(pre + " | — | — | — | — | — | — |")
                continue
            focal = ", ".join(number(value, 3) for value in data["median_predicted_over_supplied_focal_xy"])
            log = ", ".join(number(value, 3) for value in data["median_abs_log_focal_disagreement_xy"])
            aspect = (f"{data['median_predicted_pixel_aspect']:.3f} / "
                      f"{data['median_supplied_pixel_aspect']:.3f}")
            lines.append(pre + f" | {focal} | {log} | {aspect} | {data['median_relative_rotation_deg']:.2f}° | "
                         f"{data['median_scene_seconds']:.2f} s | {data['median_peak_allocated_mib']:.0f} MiB |")
        lines += ["", "Camera ratios and aspect are medians across scored views. Pose discrepancy is the median "
                  "geodesic rotation error across the ten unordered camera pairs per window. The JSON includes "
                  "scale-normalized baseline shape errors and within-window raster and filter contrasts.", ""]
        lines += [
            "| Bicubic raster (H × W) | Native accuracy / completeness (mm) | "
            "Supplied accuracy / completeness (mm) | Mean paired reduction accuracy / completeness |",
            "| --- | ---: | ---: | ---: |",
        ]
        for group in result["summary"]:
            if group["source"] != "resolution" or group["measurements"] is None:
                continue
            outcomes = group["measurements"]["outcomes"]
            errors = [" / ".join(f"{outcomes[arm]['mean_error_mm'][key]:.2f}" for key in METRICS)
                      for arm in ("native", "supplied")]
            gains = " / ".join(f"{outcomes['supplied']['mean_gain_percent']['vs_frozen_native'][key]:+.2f}%"
                               for key in METRICS)
            lines.append(f"| {group['raster'].replace('x', ' × ')} | {errors[0]} | {errors[1]} | {gains} |")
        lines += ["", "The two readouts share frozen depth. Their paired reduction uses the native "
                  "readout as reference and identical valid pixel support within each raster.", ""]
        if path.with_name("camera_sweep.png").is_file():
            lines += ["![Focal ratios and rotation error for each matched window](camera_sweep.png)", ""]
        if result.get("checkpoint_storage", {}).get("parity", {}).get("identical"):
            storage = result["checkpoint_storage"]
            lines += [
                "The hash-verified Docker-local checkpoint produced byte-identical prediction arrays and "
                "readouts on the repeated 392 × 518 Chess/05 anchor. Cross-window cold times use the source "
                "reported for each physical attempt. The source medians below also reflect their respective "
                "window and host load mix.", "",
                "| Checkpoint storage | Scored jobs | Median model load | Median scene | Median occupied |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for key, stats in storage["per_storage"].items():
                lines.append(f"| {key.replace('_', ' ')} | {stats['scored']} "
                             f"| {stats['median_checkpoint_seconds']:.2f} s | {stats['median_scene_seconds']:.2f} s "
                             f"| {stats['median_occupied_seconds']:.2f} s |")
            lines.append("")
    else:
        lines = [
            "# Standard-raster TCO timeout recovery", "",
            "Each recovery attempt uses its original 392 × 518 RGB, camera packet, adaptation worker, "
            "seed and evaluator. The original 210-second outcomes remain the primary coverage endpoint.", "",
            "| Cohort | Method | Original completed | Completed after retries | Scored after retries |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for group in result["coverage"]:
            lines.append(f"| {group['cohort']} | {group['method']} | {group['primary_completed']}/{group['planned']} "
                         f"| {group['completed_after_supplement']}/{group['planned']} "
                         f"| {group['scored_after_supplement']}/{group['planned']} |")
        lines += [
            "", "Combined original and recovered predictions, giving each scored recording equal weight.", "",
            "| Cohort | Method | Paired recordings | Native gain accuracy / completeness | "
            "Supplied focal gain accuracy / completeness |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for group in result["coverage"]:
            gains = group["recording_macro_gain_vs_frozen_supplied_percent"]
            values = [(" / ".join(f"{gains[arm][key]:+.2f}%" for key in METRICS) if arm in gains else "—")
                      for arm in ("native", "supplied_focal")]
            lines.append(f"| {group['cohort']} | {group['method']} | {group['paired_recordings']} "
                         f"| {values[0]} | {values[1]} |")
        lines += [
            "", "Change in gain from the narrowest registered spacing to stride 80, paired within recordings.", "",
            "| Cohort | Method | Paired recordings | Native change accuracy / completeness (pp) | "
            "Supplied focal change accuracy / completeness (pp) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for group in result["coverage"]:
            spacing = group["wide_minus_short"]
            changes = [(" / ".join(f"{spacing['mean_pp'][arm][key]:+.2f}" for key in METRICS)
                        if arm in spacing["mean_pp"] else "—") for arm in ("native", "supplied_focal")]
            lines.append(f"| {group['cohort']} | {group['method']} | {spacing['paired_recordings']} "
                         f"| {changes[0]} | {changes[1]} |")
        lines += [
            "", "Accuracy and completeness gains are mean paired percent error reductions versus frozen VGGT "
            "with supplied cameras. Each camera readout uses the same depth within a prediction. "
            "Peak allocation and scene time describe the model attempt; occupied time includes the launcher "
            "and cleanup where available. Supplied-focal entries inherit native model timing; CPU focal "
            "reprojection and canonical geometry scoring run outside that time. Co-scheduling and hardware "
            "provenance appear per attempt in the JSON.", "",
            "| Attempt | Cohort | Method | Scored | Native gain accuracy / completeness | "
            "Supplied focal gain accuracy / completeness | Median warm scene | Median peak allocated |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for group in result["summary"]:
            if group["method"] == "FrozenVGGT":
                continue
            data = group["measurements"]
            pre = f"| {group['source']} | {group['cohort']} | {group['method']} | {group['scored']}"
            if data is None:
                lines.append(pre + " | — | — | — | — |")
                continue
            effects = []
            for arm in ("native", "supplied_focal"):
                gains = data["outcomes"][arm]["mean_gain_percent"]
                versus = gains["vs_frozen_supplied"] if gains else None
                effects.append(" / ".join(f"{versus[key]:+.2f}%" for key in METRICS) if versus else "—")
            lines.append(pre + f" | {effects[0]} | {effects[1]} | {data['median_scene_seconds']:.2f} s | "
                         f"{data['median_peak_allocated_mib']:.0f} MiB |")
        lines += ["", "The CSV includes both frozen references, millimetre errors, and metric-specific gains. "
                  "Incomplete attempts contribute coverage and resource evidence without geometry scores.", ""]
        anchor = result.get("a40_anchor_comparison")
        if anchor:
            changes = anchor["relative_error_percent_by_readout"]["native"]
            lines += [
                f"The matched Stairs/04 anchor took {anchor['warm_scene_seconds_a40']:.2f} s on the A40 and "
                f"{anchor['warm_scene_seconds_rtx3080']:.2f} s on the RTX 3080. A40 native error changed by "
                f"{changes['accuracy_mm']:+.2f}% for accuracy and {changes['completeness_mm']:+.2f}% for completeness.",
                "",
            ]
        if result.get("rental_receipt"):
            charge = result["rental_compute_usd"]
            lines += [f"The A40 session used ${charge:.2f} of displayed credit. The balance change is rounded "
                      "to cents. Reconstruction scoring ran on the local CPU. [Rental receipt](rental.json)", ""]
    lines += ["[Per-window CSV](results.csv) · [Machine-readable results and attempts](results.json)", ""]
    temp = path.with_suffix(f".{uuid4().hex}.md.tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(path)


def camera_summary(row):
    diagnostics = row["diagnostics"]
    ratio = diagnostics["focal_predicted_over_supplied_xy"]
    log = diagnostics["focal_log_disagreement_xy"]
    return dict(
        median_focal_ratio_x=median(pair[0] for pair in ratio),
        median_focal_ratio_y=median(pair[1] for pair in ratio),
        median_abs_log_focal_x=median(abs(pair[0]) for pair in log),
        median_abs_log_focal_y=median(abs(pair[1]) for pair in log),
        median_relative_rotation_deg=median(diagnostics["relative_rotation_error_deg"]),
        relative_baseline_shape_rmse=diagnostics["relative_baseline_shape_rmse"],
        median_predicted_pixel_aspect=median(diagnostics["predicted_pixel_aspect_fx_over_fy"]),
        median_supplied_pixel_aspect=median(diagnostics["supplied_pixel_aspect_fx_over_fy"]),
    )


def paired_raster_differences(rows):
    measures_by_raster = defaultdict(dict)
    for row in rows:
        if "diagnostics" in row:
            job = row["job"]
            measures_by_raster[row["source"], raster_key(job["raster"])][job["slug"]] = camera_summary(row)
    comparisons = [(source, raster, "resolution", "392x518" if source == "resolution" else raster)
                   for source, raster in sorted(measures_by_raster)
                   if (source, raster) != ("resolution", "392x518")]
    results = []
    for source, raster, ref_source, ref_raster in comparisons:
        measures = measures_by_raster[source, raster]
        reference = measures_by_raster[ref_source, ref_raster]
        windows = sorted(measures.keys() & reference.keys())
        deltas = {slug: {key: value - reference[slug][key] for key, value in measures[slug].items()
                         if value is not None and reference[slug][key] is not None} for slug in windows}
        results.append(dict(source=source, raster=raster, reference_source=ref_source, reference_raster=ref_raster,
                            paired_windows=len(windows), delta_by_window=deltas))
    return results


def write_table(rows, path):
    fields = [
        "source", "cohort", "raster", "recording", "slug", "stride_frames", "method", "status", "readout",
        "accuracy_mm", "completeness_mm", "accuracy_gain_vs_frozen_native_pct",
        "completeness_gain_vs_frozen_native_pct", "accuracy_gain_vs_frozen_supplied_pct",
        "completeness_gain_vs_frozen_supplied_pct", "scene_seconds", "occupied_seconds", "peak_allocated_mib",
        "peak_reserved_mib", "gpu", "timing_co_scheduled", "median_focal_ratio_x", "median_focal_ratio_y",
        "median_abs_log_focal_x", "median_abs_log_focal_y", "median_relative_rotation_deg",
        "relative_baseline_shape_rmse", "median_predicted_pixel_aspect", "median_supplied_pixel_aspect",
    ]
    temp = path.with_suffix(f".{uuid4().hex}.csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            job = row["job"]
            base = {key: row[key] for key in ("source", "cohort", "status")}
            base.update({key: job[key] for key in ("recording", "slug", "stride_frames", "method")})
            base["raster"] = raster_key(job["raster"])
            if row["attempts"]:
                last = row["attempts"][-1]
                start = last.get("start_quiet") or {}
                base.update(occupied_seconds=last.get("occupied_seconds"),
                            gpu=start.get("gpu_snapshot", "").split(",")[0] or row.get("device"),
                            timing_co_scheduled=start.get("timing_co_scheduled"))
            if "scores" not in row:
                writer.writerow(base)
                continue
            base.update(camera_summary(row))
            resources = row["resources"]
            for name, score in row["scores"].items():
                entry = dict(base, readout=name, **{key: score[key] for key in METRICS})
                prefix = "supplied_" if name == "supplied" else ""
                for key in ("scene_seconds", "peak_allocated", "peak_reserved"):
                    value = resources.get(prefix + key)
                    entry[key if key == "scene_seconds" else key + "_mib"] = (
                        value if key == "scene_seconds" or value is None else value / 2**20)
                for reference, gains in row.get("gain_percent", {}).get(name, {}).items():
                    for metric in METRICS:
                        entry[f"{metric.removesuffix('_mm')}_gain_{reference}_pct"] = gains[metric]
                writer.writerow(entry)
    temp.replace(path)


def summarize_scored(rows):
    outcomes = {}
    for arm in rows[0]["scores"]:
        paired = [row for row in rows if "gain_percent" in row]
        outcomes[arm] = dict(
            mean_error_mm={metric: mean(row["scores"][arm][metric] for row in rows) for metric in METRICS},
            mean_gain_percent={reference: {metric: mean(row["gain_percent"][arm][reference][metric] for row in paired)
                                           for metric in METRICS}
                               for reference in paired[0]["gain_percent"][arm]} if paired else None,
            more_than_5_percent_worse={
                reference: {metric: sum(row["gain_percent"][arm][reference][metric] < -5 for row in paired)
                            for metric in METRICS}
                for reference in paired[0]["gain_percent"][arm]} if paired else None,
        )
    diagnostics = [row["diagnostics"] for row in rows]
    ratio = [pair for row in diagnostics for pair in row["focal_predicted_over_supplied_xy"]]
    log = [pair for row in diagnostics for pair in row["focal_log_disagreement_xy"]]
    return dict(outcomes=outcomes, median_scene_seconds=median(row["resources"]["scene_seconds"] for row in rows),
                median_occupied_seconds=median(row["attempts"][-1]["occupied_seconds"] for row in rows),
                median_peak_allocated_mib=median(row["resources"]["peak_allocated"] for row in rows) / 2**20,
                median_peak_reserved_mib=median(row["resources"]["peak_reserved"] for row in rows) / 2**20,
                median_predicted_over_supplied_focal_xy=[median(pair[index] for pair in ratio) for index in (0, 1)],
                median_abs_log_focal_disagreement_xy=[median(abs(pair[index]) for pair in log) for index in (0, 1)],
                median_predicted_pixel_aspect=median(value for row in diagnostics
                                                    for value in row["predicted_pixel_aspect_fx_over_fy"]),
                median_supplied_pixel_aspect=median(value for row in diagnostics
                                                   for value in row["supplied_pixel_aspect_fx_over_fy"]),
                median_relative_rotation_deg=median(value for row in diagnostics
                                                    for value in row["relative_rotation_error_deg"]),
                median_relative_baseline_shape_rmse=median(row["relative_baseline_shape_rmse"] for row in diagnostics
                                                          if row["relative_baseline_shape_rmse"] is not None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", action="store_true")
    parser.add_argument("--queue", choices=("recovery", "resolution"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--co-schedule", action="store_true",
                        help="Permit a CPU-only scoring container during a GPU worker")
    args = parser.parse_args()
    if args.inside:
        plan = read(IN_TABLE)
        if plan["audit"]:
            upstream_check(plan["audit"])
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            list(pool.map(score_task, plan["tasks"]))
        return

    record = read(REGISTER)
    rows = collect(record, args.queue)
    audit = [dict(window=entry["window"], packet_root=packet_root(entry).relative_to(SCRATCH.parent).as_posix())
             for entry in record["resolution"]] if args.queue == "resolution" else []
    tasks = [row["score_task"] for row in rows if "score_task" in row
             and not (OUT / task_path(row["score_task"]).name).is_file()]
    if args.audit_only:
        run_cpu([], args.workers, audit, args.co_schedule)
        return
    tasks = tasks[:args.limit]
    if tasks or (audit and not (OUT / "upstream_518_audit.json").is_file()):
        run_cpu(tasks, args.workers, audit if not (OUT / "upstream_518_audit.json").is_file() else [],
                args.co_schedule)
    report(rows, args.queue)


if __name__ == "__main__":
    main()
