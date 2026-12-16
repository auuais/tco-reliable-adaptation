"""Evaluation-only bridge between FARO and mobile LiDAR on identical sparse pixels."""
import argparse
import hashlib
import io
import json
import subprocess
from time import sleep
from uuid import uuid4
from pathlib import Path
from urllib.error import HTTPError
import zipfile

import numpy as np
from PIL import Image

from prepare_tco_final_ln_arkit import frame_members
from prepare_tco_final_ln_data import dense_reference
from prepare_tco_frontier_fresh import archive
from verify_tco_independent_scan_geometry import (file_sha, load_depth, pinhole, project, to_camera,
                                                  trajectory, world_to_camera)


def worker_source_sha():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def build(args):
    model_sha = file_sha(args.model)
    faro_sha = file_sha(args.reference)
    receipt = dict(video=args.video, frames_ms=args.frames, model_sha256=model_sha,
                   faro_reference_sha256=faro_sha)
    try:
        with archive(args.video, "lowres_depth.zip") as (data, descriptor):
            receipt["archive"] = descriptor
            members = frame_members(data, args.video, "png")
            missing = [time for time in args.frames if time not in members]
            if missing:
                return dict(receipt, status="missing", missing_exact_timestamp_ms=missing)
            payloads = {members[time]: data.read(members[time]) for time in args.frames}
    except HTTPError as exc:
        if exc.code not in (404, 410):
            raise
        return dict(receipt, status="missing", http_status=exc.code)
    except zipfile.BadZipFile:
        raise ValueError(f"Invalid publisher mobile archive for video {args.video}") from None
    traj = args.native / "lowres_wide.traj"
    receipt["trajectory_sha256"] = file_sha(traj)
    receipt["mobile_member_sha256"] = {key: hashlib.sha256(value).hexdigest() for key, value in payloads.items()}
    raw = trajectory(traj)
    with np.load(args.model, allow_pickle=False) as packet, np.load(args.reference, allow_pickle=False) as truth:
        ks, es = packet["intrs"], packet["extrs"]
        faro, faro_mask = truth["pointclouds"], truth["valid_mask"]
    mobile = np.zeros_like(faro)
    mobile_mask = np.zeros_like(faro_mask)
    native_mobile_dir = args.native / "bridge_lowres_depth"
    native_mobile_dir.mkdir(parents=True, exist_ok=True)
    for i, time in enumerate(args.frames):
        member = members[time]
        payload = payloads[member]
        (native_mobile_dir / Path(member).name).write_bytes(payload)
        with Image.open(io.BytesIO(payload)) as png:
            depth = np.array(png)
        if depth.shape != (192, 256):
            raise ValueError(f"Unexpected original mobile depth raster for {member}")
        stem = f"{args.video}_{time // 1000}.{time % 1000:03d}"
        kd = pinhole(args.native / "lowres_wide_intrinsics" / f"{stem}.pincam", (192, 256))
        direct, _ = world_to_camera(raw, time)
        np.testing.assert_allclose(es[i], direct, atol=5e-7, rtol=0)
        c2w = np.linalg.inv(np.vstack((es[i].astype(np.float64), [0, 0, 0, 1])))
        height, width = faro_mask.shape[1:]
        sx, sy = width / 256, height / 192
        affine = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
        mobile_target_k = affine @ kd
        np.testing.assert_array_equal(ks[i], mobile_target_k.astype(ks.dtype))
        mobile[i], mobile_mask[i], _ = dense_reference(depth, kd, mobile_target_k,
                                                       (width, height), c2w, allow_empty=True)
    shared = faro_mask & mobile_mask
    receipt["valid_pixels_per_view"] = {
        key: mask.sum(axis=(1, 2)).tolist()
        for key, mask in (("faro", faro_mask), ("mobile", mobile_mask), ("shared", shared))
    }
    if not shared.any():
        return dict(receipt, status="missing", reason="no shared original mobile and Faro support")
    args.pair.parent.mkdir(parents=True, exist_ok=True)
    partial = args.pair.with_suffix(".partial")
    with partial.open("wb") as output:
        np.savez_compressed(output, faro_pointclouds=np.where(shared[..., None], faro, 0),
                            mobile_pointclouds=np.where(shared[..., None], mobile, 0), valid_mask=shared)
    partial.replace(args.pair)
    return dict(receipt, status="ready", pair_sha256=file_sha(args.pair))


def check_bridge_source(native, model, reference, pair_path, receipt):
    with np.load(model, allow_pickle=False) as source:
        ks, es = source["intrs"], source["extrs"]
    with np.load(reference, allow_pickle=False) as source:
        faro_mask, faro = source["valid_mask"], source["pointclouds"]
    with np.load(pair_path, allow_pickle=False) as source:
        shared = source["valid_mask"]
        mobile, matched_faro = source["mobile_pointclouds"], source["faro_pointclouds"]
    if (file_sha(pair_path) != receipt["pair_sha256"] or file_sha(model) != receipt["model_sha256"]
            or file_sha(reference) != receipt["faro_reference_sha256"]):
        raise ValueError("Bridge source input pin failed")
    np.testing.assert_array_equal(matched_faro[shared], faro[shared])
    np.testing.assert_array_equal(matched_faro[~shared], 0)
    np.testing.assert_array_equal(mobile[~shared], 0)
    if np.any(shared & ~faro_mask):
        raise ValueError("Bridge mask includes an invalid Faro reference pixel")
    np.testing.assert_array_equal(shared.sum(axis=(1, 2)), receipt["valid_pixels_per_view"]["shared"])
    frames = []
    for index, time in enumerate(receipt["frames_ms"]):
        video = receipt["video"]
        stem = f"{video}_{time // 1000}.{time % 1000:03d}"
        depth = native / "bridge_lowres_depth" / f"{stem}.png"
        pins = [digest for member, digest in receipt["mobile_member_sha256"].items()
                if Path(member).name == depth.name]
        if pins != [file_sha(depth)]:
            raise ValueError(f"Bridge mobile member hash does not match receipt for frame {stem}")
        z_native = load_depth(depth, (192, 256))
        native_k = pinhole(native / "lowres_wide_intrinsics" / f"{stem}.pincam", (192, 256))
        pixels = np.argwhere(shared[index])[:, ::-1]
        if not len(pixels):
            frames.append(dict(time_ms=time, shared_points=0))
            continue
        w2c = es[index].astype(np.float64)
        mobile_local = to_camera(mobile[index][shared[index]], w2c)
        faro_local = to_camera(matched_faro[index][shared[index]], w2c)
        native_uv = project(mobile_local, native_k)
        nearest = np.rint(native_uv).astype(int)
        if ((nearest < 0) | (nearest >= [256, 192])).any():
            raise ValueError("Scattered mobile sample projects outside original depth raster")
        native_z = z_native[nearest[:, 1], nearest[:, 0]] * .001
        native_error = np.max(np.abs(native_uv - nearest))
        model_error = np.max(np.abs(project(mobile_local, ks[index]) - pixels))
        axial_error = np.max(np.abs(mobile_local[:, 2] - native_z))
        if native_error > .002 or model_error > .502 or axial_error > 5e-6:
            raise ValueError("Mobile original-resolution sample inverse projection failed")
        frames.append(dict(time_ms=time, shared_points=len(pixels), max_native_reprojection_px=float(native_error),
                           max_model_reprojection_px=float(model_error), max_axial_error_m=float(axial_error),
                           median_sensor_axial_difference_mm=float(
                               1000 * np.median(np.abs(faro_local[:, 2] - mobile_local[:, 2])))))
    return dict(video=receipt["video"], pair_sha256=receipt["pair_sha256"], frames=frames)


def score(args):
    from score_tco_camera_reliability_policy_noise import measure, render, score_prediction
    from score_tco_coordinate import adapted_prediction, normalized_prediction
    from score_tco_precision_fresh_sites import available_scale, validate

    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    if receipt["status"] != "ready":
        return dict(bridge=receipt, scores=[])
    if file_sha(args.pair) != receipt["pair_sha256"] or file_sha(args.model) != receipt["model_sha256"]:
        raise ValueError("Bridge pair or model differs from the pinned receipt")
    spec = json.loads(args.predictions.read_text(encoding="utf-8"))
    frozen_path = Path(spec["frozen"]["path"])
    frozen_job = spec["frozen"]["task"]
    frozen, anchor = score_prediction(frozen_path, spec["frozen"]["receipt_sha256"])
    frozen_receipt = json.loads((frozen_path / "complete.json").read_text(encoding="utf-8"))
    if (frozen_job["role"] != "frozen" or frozen_job["input_file_sha256"] != receipt["model_sha256"]
            or any(frozen_receipt.get(key) != value for key, value in frozen_job.items())):
        raise ValueError("Frozen bridge anchor differs from the registered model or job")
    with np.load(args.model, allow_pickle=False) as source:
        packet = {name: source[name] for name in ("images", "extrs", "intrs")}
    scale, scale_unavailable = available_scale(packet, frozen)
    with np.load(args.pair, allow_pickle=False) as source:
        pair = {name: source[name] for name in ("faro_pointclouds", "mobile_pointclouds", "valid_mask")}
    rows, seen = [], set()
    for job in spec["primary"]:
        task = job["task"]
        arm, seed = job["arm"], job["seed"]
        if (arm not in ("stock", "stable") or seed not in (7, 17, 42) or (arm, seed) in seen
                or task["role"] != "primary" or task["duplicate"] is not False
                or task["arm"] != arm or task["seed"] != seed
                or task["input_file_sha256"] != receipt["model_sha256"]):
            raise ValueError(f"Expected unique registered primary fit: {(arm, seed)}")
        seen.add((arm, seed))
        adapted, prediction_sha = adapted_prediction(Path(job["path"]), job["receipt_sha256"], task)
        normalized, normalization = normalized_prediction(adapted, frozen)
        cloud = render(normalized, packet, "supplied") if normalized is not None and scale is not None else None
        scores = {}
        if cloud is not None:
            for target in ("faro", "mobile"):
                scores[target] = measure(cloud, dict(
                    pointclouds=pair[f"{target}_pointclouds"], valid_mask=pair["valid_mask"]))
            validate(scores, pair)
        rows.append(dict(arm=arm, seed=seed, job_id=task["id"], prediction_sha256=prediction_sha,
                         model_receipt_sha256=job["receipt_sha256"],
                         normalization=normalization, scores=scores))
    return dict(bridge=receipt, worker_source_sha256=worker_source_sha(), frozen_job_id=frozen_job["id"],
                frozen_receipt_sha256=spec["frozen"]["receipt_sha256"],
                frozen_prediction_sha256=anchor["prediction_sha256"],
                frozen_depth_to_rig_scale=scale, frozen_scale_unavailable=scale_unavailable, scores=rows)


def study(args):
    from run_tco_final_ln_local import mount
    from run_tco_precision_independent_scans import PREP, SCRATCH, STUDY, registration, runner
    from tco_final_ln_protocol import ROOT
    from verify_tco_independent_scan_geometry import verify_window

    runner.STUDY = STUDY
    plan, rows, jobs = registration()
    destination = ROOT / "results" / STUDY / "geometry_qa"
    lock = ROOT / plan["site_lock"]
    lock_blob = runner.git("rev-parse", f"origin/main:{lock.relative_to(ROOT).as_posix()}")
    if runner.git("hash-object", str(lock)) != lock_blob:
        raise ValueError("Current lock differs from the published source lock")
    if args.wait:
        required = [job for job in jobs if job["role"] in ("frozen", "primary")]
        final_timeout = max(plan["recovery_seconds"])
        previous = -1
        while True:
            finished = 0
            for job in required:
                if runner.admitted(SCRATCH, job):
                    finished += 1
                    continue
                attempts = runner.attempts(SCRATCH, job)
                terminal = attempts[-1] / "terminal.json" if attempts else None
                if terminal and terminal.is_file():
                    result = json.loads(terminal.read_text(encoding="utf-8"))
                    if (result.get("timeout_seconds") or 0) >= final_timeout:
                        finished += 1
            if finished == len(required):
                break
            if finished != previous:
                print(f"Waiting for primary and frozen fits: {finished}/{len(required)} terminal", flush=True)
                previous = finished
            sleep(60)
    replay_complete = False
    bridge_source_checks = []
    for slug, row in rows.items():
        private = PREP / "bridge" / slug
        pair, receipt_path = private / "pair.npz", private / "bridge.json"
        model, reference = (PREP / kind / f"{slug}.npz" for kind in ("model", "reference"))
        native = PREP / "native" / slug
        rank = f"{row['site_rank']:02d}"
        if args.source_check:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            check = check_bridge_source(native, model, reference, pair, receipt) if receipt["status"] == "ready" else receipt
            bridge_source_checks.append(dict(site=slug, **check))
            continue
        if args.stage:
            for path, pin in ((model, "input_file_sha256"), (reference, "reference_file_sha256")):
                if file_sha(path) != row[pin]:
                    raise ValueError(f"Prepared packet differs from receipt: {path}")
            source_receipt = destination.parent / "packet_receipts" / f"arkitscenes_{row['visit']}.json"
            source = json.loads(source_receipt.read_text(encoding="utf-8"))
            if file_sha(native / "lowres_wide.traj") != source["trajectory_sha256"]:
                raise ValueError(f"Native trajectory differs from receipt: {slug}")
            for asset in ("highres_depth", "wide_intrinsics", "lowres_wide_intrinsics"):
                for member, sha in source["source_members_sha256"][asset].items():
                    if file_sha(native / asset / Path(member).name) != sha:
                        raise ValueError(f"Native member differs from receipt: {member}")
            audit_path = destination / f"{rank}_native.json"
            if audit_path.is_file():
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                if (audit["model_sha256"] != row["input_file_sha256"]
                        or audit["reference_sha256"] != row["reference_file_sha256"]):
                    raise ValueError(f"Geometry audit used a different packet: {slug}")
            else:
                result = verify_window(native, model, reference, row["video"], row["frames"])
                write_json(audit_path, dict(site=slug, source_lock_sha256=file_sha(lock), **result))
            if args.geometry_only:
                print(slug, "geometry verified", flush=True)
                continue
            bridge = build(argparse.Namespace(model=model, reference=reference, pair=pair, native=native,
                                              video=row["video"], frames=row["frames"]))
            write_json(receipt_path, bridge)
            write_json(destination / f"{rank}_bridge_source.json", dict(site=slug, **bridge))
            print(slug, "geometry verified", bridge["status"], flush=True)
            continue
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        scored_path = destination / f"{rank}_bridge_scores.json"
        if receipt["status"] != "ready":
            write_json(scored_path, dict(bridge=receipt, scores=[], status="missing bridge source"))
            continue
        site_jobs = [job for job in jobs if job["slug"] == slug and job["role"] != "repeat"]
        provenance = json.loads((SCRATCH / "input_provenance.json").read_text(encoding="utf-8"))
        score_sources = {path: provenance["source_files"][path] for path in runner.SCORE_SOURCES}
        for path, sha in score_sources.items():
            if file_sha(ROOT / path) != sha:
                raise ValueError(f"Historical scorer source changed: {path}")
        spec = dict(primary=[])
        command = runner.docker_run("tco-scan-bridge-" + uuid4().hex, gpu=False)
        command += ["--rm"] + mount(private, "/private", writable=True) + mount(model, "/inputs/model.npz")
        for job in site_jobs:
            fit = runner.admitted(SCRATCH, job)
            if fit is None:
                continue
            mountpoint = f"/predictions/{job['id']}"
            command += mount(fit, mountpoint)
            pin = dict(path=mountpoint, receipt_sha256=file_sha(fit / "complete.json"))
            if job["role"] == "frozen":
                spec["frozen"] = dict(**pin, task=job)
            else:
                spec["primary"].append(dict(**pin, task=job, arm=job["arm"], seed=job["seed"]))
        if "frozen" not in spec:
            write_json(scored_path, dict(bridge=receipt, scores=[], status="missing frozen anchor"))
            continue
        write_json(private / "predictions.json", spec)
        if args.replay:
            old = json.loads(scored_path.read_text(encoding="utf-8"))
            candidates = [job for job in spec["primary"] if job["seed"] == 7]
            baseline = {(fit["arm"], fit["seed"]): fit for fit in old["scores"] if fit["scores"]}
            candidates = [job for job in candidates if (job["arm"], job["seed"]) in baseline]
            if len(candidates) != 2:
                continue
            spec["primary"] = candidates
            write_json(private / "replay_predictions.json", spec)
        prediction_name = "replay_predictions.json" if args.replay else "predictions.json"
        score_name = "replay_scores.json" if args.replay else "scores.json"
        command += [plan["image"], "python", "-B", "scripts/bridge_tco_independent_scan_geometry.py", "score",
                    "--model", "/inputs/model.npz", "--pair", "/private/pair.npz",
                    "--receipt", "/private/bridge.json", "--predictions", f"/private/{prediction_name}",
                    "--output", f"/private/{score_name}"]
        subprocess.run(command, check=True, timeout=900)
        private_score = private / score_name
        result = json.loads(private_score.read_text(encoding="utf-8"))
        if result["worker_source_sha256"] != worker_source_sha():
            raise ValueError("CPU bridge worker source differs from the launcher")
        result.update(cpu_image=plan["image"], raw_score_sha256=file_sha(private_score),
                      torch_scorer_sources=score_sources,
                      bridge_scorer_sha256=worker_source_sha())
        if args.replay:
            comparisons = []
            for replay in result["scores"]:
                key = replay["arm"], replay["seed"]
                original = baseline[key]
                if replay["prediction_sha256"] != original["prediction_sha256"]:
                    raise ValueError("Bridge replay used a different prediction")
                for sensor in ("faro", "mobile"):
                    before, after = original["scores"][sensor], replay["scores"][sensor]
                    differences = {metric: abs(before[metric] - after[metric])
                                   for metric in ("accuracy_mm", "completeness_mm")}
                    if before["valid_points"] != after["valid_points"] or max(differences.values()) > .0001:
                        raise ValueError("Bridge numerical replay outside 0.0001 mm tolerance")
                    comparisons.append(dict(arm=key[0], seed=key[1], sensor=sensor,
                                            valid_points=after["valid_points"],
                                            prediction_sha256=replay["prediction_sha256"],
                                            model_receipt_sha256=replay["model_receipt_sha256"],
                                            original_mm={name: before[name] for name in differences},
                                            replay_mm={name: after[name] for name in differences},
                                            absolute_error_mm=differences))
            write_json(destination / "bridge_numerical_check.json",
                       dict(site=slug, tolerance_mm=.0001, source_result_sha256=file_sha(scored_path),
                            replay_result_sha256=file_sha(private_score), evaluations=comparisons))
            replay_complete = True
            break
        write_json(scored_path, result)
        print(slug, "bridge scored", len(spec["primary"]), flush=True)
    if args.source_check:
        write_json(destination / "bridge_source_check.json", dict(sites=bridge_source_checks))
    elif args.stage:
        audited = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(destination.glob("*_native.json"))]
        pairs = [pair for site in audited for pair in site["directed_adjacent"]]
        coverage = [frame["valid_pixels"] for site in audited for frame in site["frames"]]
        all_eligible = sum(pair["comparable"] for pair in pairs)
        write_json(destination / "native_summary.json", dict(
            sites=len(audited), frames=len(coverage), directed_pairs=len(pairs),
            min_faro_model_pixels=min(coverage), max_faro_model_pixels=max(coverage),
            comparable_native_samples=all_eligible,
            behind_50mm=sum(pair["behind_50mm"] for pair in pairs),
            in_front_50mm=sum(pair["in_front_50mm"] for pair in pairs),
            pairs_with_eligible_samples=sum(pair["comparable"] > 0 for pair in pairs),
            pooled_median_of_pair_medians_mm=float(np.median([
                pair["median_abs_mm"] for pair in pairs if pair["median_abs_mm"] is not None
            ])) if all_eligible else None,
            max_model_reprojection_px=max((frame.get("max_model_reprojection_px", 0)
                                           for site in audited for frame in site["frames"]), default=None),
        ))
    elif args.replay:
        if not replay_complete:
            raise ValueError("No available seed-7 paired bridge scores for numerical replay")
    else:
        write_json(destination / "bridge_summary.json", summarize(destination, len(rows)))


def summarize(destination, site_count):
    endpoint = ("accuracy_mm", "completeness_mm")
    sensors = ("faro", "mobile")
    sites, paired_fits = [], 0
    for path in sorted(destination.glob("*_bridge_scores.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        available = {(fit["arm"], fit["seed"]): fit["scores"] for fit in row["scores"] if fit["scores"]}
        seeds = [seed for seed in (7, 17, 42) if all((arm, seed) in available for arm in ("stock", "stable"))]
        paired_fits += 2 * len(seeds)
        site = dict(video=row["bridge"]["video"], paired_seeds=seeds,
                    site_score_sha256=file_sha(path),
                    received_primary_fits=len(row["scores"]),
                    unavailable_primary_cells=[dict(arm=arm, seed=seed)
                                               for seed in (7, 17, 42) for arm in ("stock", "stable")
                                               if (arm, seed) not in available],
                    reference_support=row["bridge"].get("valid_pixels_per_view"),
                    unavailable=row.get("status"))
        if seeds:
            site["paired_seed_error_percent"] = [
                dict(seed=seed, **{sensor: {metric: float(100 * (
                    available["stable", seed][sensor][metric] / available["stock", seed][sensor][metric] - 1))
                    for metric in endpoint} for sensor in sensors}) for seed in seeds
            ]
            site["sensor_log_ratio"] = {
                sensor: {metric: float(np.mean([
                    np.log(available["stable", seed][sensor][metric] / available["stock", seed][sensor][metric])
                    for seed in seeds])) for metric in endpoint} for sensor in sensors
            }
        sites.append(site)
    included = [row for row in sites if row["paired_seeds"]]
    summary = {}
    for sensor in sensors:
        if included:
            summary[sensor] = {metric: float(100 * np.expm1(np.mean([
                site["sensor_log_ratio"][sensor][metric] for site in included]))) for metric in endpoint}
    return dict(registered_sites=site_count, matched_sites=len(included), required_primary_fits=6 * site_count,
                common_support_pixels=sum(sum(site["reference_support"]["shared"]) for site in included),
                mobile_support_pixels=sum(sum(site["reference_support"]["mobile"]) for site in included),
                faro_support_pixels=sum(sum(site["reference_support"]["faro"]) for site in included),
                all_three_seed_sites=sum(len(site["paired_seeds"]) == 3 for site in included),
                matched_primary_fits=paired_fits, stable_vs_stock_error_percent=summary, sites=sites)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--native", type=Path, required=True)
    build_parser.add_argument("--reference", type=Path, required=True)
    build_parser.add_argument("--video", type=int, required=True)
    build_parser.add_argument("--frames", type=int, nargs=5, required=True)
    score_parser = commands.add_parser("score")
    score_parser.add_argument("--predictions", type=Path, required=True)
    score_parser.add_argument("--output", type=Path, required=True)
    study_parser = commands.add_parser("study")
    study_parser.add_argument("--stage", action="store_true", help="verify geometry and stage bridge references")
    study_parser.add_argument("--geometry-only", action="store_true", help="skip mobile acquisition during staging")
    study_parser.add_argument("--replay", action="store_true", help="check numerical replay of the first available seed-7 pair")
    study_parser.add_argument("--source-check", action="store_true", help="independently close staged bridge coordinates")
    study_parser.add_argument("--wait", action="store_true", help="wait for primary/frozen fits or registered recovery exhaustion")
    for command in (build_parser, score_parser):
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--pair", type=Path, required=True)
        command.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        write_json(args.receipt, build(args))
    elif args.command == "score":
        write_json(args.output, score(args))
    else:
        if args.wait and (args.stage or args.geometry_only or args.replay or args.source_check):
            parser.error("--wait applies to initial bridge scoring")
        args.stage = args.stage or args.geometry_only
        study(args)


if __name__ == "__main__":
    main()
