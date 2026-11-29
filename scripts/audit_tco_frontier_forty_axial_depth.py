"""Explanatory same-pixel axial-depth check on two exposed forty-step pairs."""

import os
from pathlib import Path


def quiet_cpu():
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    if os.name == "nt":
        from ctypes import WinDLL, WinError, get_last_error, wintypes

        kernel = WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.SetPriorityClass.restype = wintypes.BOOL
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise WinError(get_last_error())


if __name__ == "__main__":
    quiet_cpu()

import numpy as np

from audit_tco_frontier_camera_priors import ARCHIVES, INVENTORY, PRIVATE, PUBLIC, first_file
from audit_tco_frontier_depth_roundtrip import exact_pose
from audit_tco_frontier_metric_depth import camera_depth
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha


CAMERA_AUDIT = PUBLIC / "camera_prior_audit/pilot_03.json"
TARGET = PUBLIC / "camera_prior_audit/axial_depth_seed17.json"
MAX_PER_VIEW = 2000
RNG_SEED = 20261130
ARMS = ("Full40", "PackedStorage40")
ROOMS = ("courtyard", "electro")
SEED = 17


def checked_path(path, digest):
    if path is None or sha(path) != digest:
        raise ValueError("The signed evidence file is absent or changed")
    return path


def load_prediction(arm, observation):
    cases = PRIVATE / "forty_step/cases" / observation["id"]
    receipt, = [p for p in cases.glob("attempt*/model/complete.json")
                if sha(p) == observation["model_receipt_sha256"]]
    details = read(receipt)
    if (details["arm"] != arm or details["seed"] != SEED or details["completed_adam_updates"] != 40 or
            details["rental_compute_usd"] != 0 or
            details["initial_scale"]["scale"] != observation["initial_depth_multiplier"] or
            details["final_predicted_scale"]["scale"] != observation["final_depth_multiplier"]):
        raise ValueError("Wrong sealed model or scale")
    model = checked_path(receipt.with_name("prediction.npz"), observation["prediction_sha256"])
    with np.load(model, allow_pickle=False) as packet:
        depth = packet["depth"]
    return depth, details


def reference_pixels(room):
    model_name = room["slug"] + ".npz"
    model = checked_path(first_file(p / "packets/model" / model_name for p in ARCHIVES),
                         room["model_file_sha256"])
    truth = checked_path(first_file(p / "packets/reference" / model_name for p in ARCHIVES),
                         room["reference_file_sha256"])
    with np.load(model, allow_pickle=False) as packet, np.load(truth, allow_pickle=False) as source:
        poses, intrinsics = exact_pose(packet["extrs"]), packet["intrs"]
        points, mask = source["pointclouds"], source["valid_mask"]
    if (mask.shape != (5, *room["raster"]) or points.shape != (*mask.shape, 3) or
            mask.dtype != np.bool_ or int(mask.sum()) != room["valid_points"]):
        raise ValueError("Reference population differs from the sealed source")
    sources = []
    for v, frame in enumerate(room["frames"]):
        eligible = np.flatnonzero(mask[v])
        sampled = np.sort(np.random.default_rng(RNG_SEED + v).choice(
            eligible, size=min(len(eligible), MAX_PER_VIEW), replace=False))
        if not len(sampled):
            raise ValueError("Reference frame has no valid samples")
        y, x = np.unravel_index(sampled, mask.shape[1:])
        depth, p95 = camera_depth(points[v, y, x], np.column_stack((x, y)), poses[v], intrinsics[v])
        if not np.isfinite(depth).all() or np.any(depth <= 0) or p95 > 1.5:
            raise ValueError(f"Invalid GT depth or reference pixel projection at frame {frame}")
        sources.append((y, x, depth, dict(
            frame=frame, registered_valid_pixels=len(eligible), sample_count=len(sampled),
            sample_indices_sha256=sample_digest(sampled), reference_reprojection_p95_px=p95)))
    return sources


def sample_digest(indices):
    import hashlib

    return hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()


def errors(predicted, truth):
    delta = predicted - truth
    ratio = predicted / truth
    return dict(samples=len(truth), mae_mm=1000 * float(np.mean(abs(delta))),
                signed_mean_mm=1000 * float(delta.mean()), mean_absolute_relative=float(np.mean(abs(ratio - 1))),
                median_predicted_to_truth_depth_ratio=float(np.median(ratio)))


def score(depth, raw_support, scales, raster, groups):
    if depth.shape != (1, 5, *raster, 1):
        raise ValueError("Saved DPT depth raster does not match the registered view order")
    views, values = [], []
    for v, (y, x, truth, support) in enumerate(raw_support):
        raw = depth[0, v, y, x, 0].astype(np.float64)
        if not np.isfinite(raw).all() or np.any(raw <= 0):
            raise ValueError("Positive finite network depths required for the log-scale diagnostics")
        log = np.log(raw / truth)
        oracle = float(np.exp(-np.median(log)))
        predictions = {label: raw * scale for label, scale in dict(scales, per_view_oracle=oracle).items()}
        views.append(dict(**support, per_view_oracle_scale=oracle,
                          scale_invariant_std_log_depth_error_pct=100 * float(log.std()),
                          errors={label: errors(value, truth) for label, value in predictions.items()}))
        values.append((truth, predictions))
    grouped = {}
    for group, frames in groups.items():
        members = [i for i, row in enumerate(views) if row["frame"] in frames]
        all_truth = np.concatenate([values[i][0] for i in members])
        grouped[group] = dict(frames=frames, samples=len(all_truth),
                              mean_view_scale_invariant_std_log_depth_error_pct=float(np.mean([
                                  views[i]["scale_invariant_std_log_depth_error_pct"] for i in members])),
                              errors={label: errors(np.concatenate([values[i][1][label] for i in members]), all_truth)
                                      for label in (*scales, "per_view_oracle")})
    return dict(views=views, groups=grouped)


def main():
    proposed = Path(__file__).resolve()
    files = (proposed, CAMERA_AUDIT, INVENTORY, ROOT / "scripts/audit_tco_frontier_metric_depth.py",
             ROOT / "scripts/audit_tco_frontier_depth_roundtrip.py")
    committed(*files)
    archive = read(INVENTORY)
    audit = read(CAMERA_AUDIT)
    result = {}
    for name in ROOMS:
        room, = [item for item in archive["rooms"] if item["room"] == name]
        cameras = audit["rooms"][name]
        observations = cameras["cases"][str(SEED)]
        support = reference_pixels(room)
        packs = {arm: load_prediction(arm, observations[arm]) for arm in ARMS}
        one, two = (packs[arm][1] for arm in ARMS)
        if (one["initial_scale"] != two["initial_scale"] or one["view_permutations"] != two["view_permutations"] or
                any(pack[1]["input_sha256"] != room["input_sha256"] or
                    pack[1]["reference_sha256"] != room["reference_sha256"] or
                    pack[1]["frames"] != room["frames"] for pack in packs.values())):
            raise ValueError("Matched scale, inputs, reference or rendering order differs")
        starting = one["initial_scale"]["scale"]
        frozen_depth = []
        for digest in cameras["frozen"]["source_files"]:
            p = checked_path(first_file(a / "sources" / (digest + ".npz") for a in ARCHIVES), digest)
            with np.load(p, allow_pickle=False) as source:
                frozen_depth.append(source["depth"])
        if not frozen_depth or any(not np.array_equal(x, frozen_depth[0]) for x in frozen_depth):
            raise ValueError("Archived frozen depths must be identical across frozen seeds")
        if abs(cameras["frozen"]["summary"]["depth_multiplier"] - starting) > 1e-5:
            raise ValueError("Frozen and actual starting scales disagree")
        groups = dict(all_views=room["frames"])
        if name == "courtyard":
            groups.update(first_three=[0, 5, 10], last_two=[15, 20])
        methods = dict(frozen=score(frozen_depth[0], support, dict(common_starting=starting), room["raster"], groups))
        for arm, (arrays, receipt) in packs.items():
            scales = dict(common_starting=starting, own_final=receipt["final_predicted_scale"]["scale"])
            methods[arm] = dict(id=receipt["id"], prediction_sha256=receipt["predictions_sha256"],
                                model_receipt_sha256=observations[arm]["model_receipt_sha256"], scales=scales,
                                **score(arrays, support, scales, room["raster"], groups))
        result[name] = dict(frames=room["frames"], sample_support=[item[-1] for item in support],
                            common_starting_scale=starting, model_packet_sha256=room["model_file_sha256"],
                            reference_sha256=room["reference_file_sha256"],
                            frozen_prediction_sha256=cameras["frozen"]["source_files"], methods=methods)
        print(name, "matched sampled depth pixels", sum(item[-1]["sample_count"] for item in support), flush=True)
    seal(TARGET, dict(
        provenance={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
        scope="Post hoc explanatory check on one matched reliable forty-update seed from two exposed scenes.",
        seed=SEED, rng_seed=RNG_SEED, cap_per_view=MAX_PER_VIEW,
        sample_definition="Use NumPy PCG64 with seed RNG_SEED plus zero-based view index to sample valid raster indices without replacement and sort them. Match the exact same sample across models.",
        reference_definition="Convert supplied-world reference points back to their axial depth with the exact inverse of the upstream unprojection. Predictions are the saved network axial depth at the same raster indices. No predicted poses, point alignment or ICP enter this readout.",
        oracle_definition="Per-view oracle chooses exp(median(log(reference/predicted))) on the scored subset. This is diagnostic fitting on GT. Standard deviation of log depth residuals is invariant to one multiplicative factor per view.",
        groups_definition="First three versus last two Courtyard views reflect the already inspected frame groups. Group errors pool the capped matched pixels and carry their actual sample counts.",
        rooms=result, rental_compute_usd=0))


if __name__ == "__main__":
    main()
