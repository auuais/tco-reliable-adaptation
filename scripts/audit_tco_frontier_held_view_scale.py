"""Fit depth multipliers on donor views and score complete held-out reference views."""

import argparse
from itertools import combinations
import os
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from audit_tco_frontier_camera_priors import ARCHIVES, INVENTORY, PRIVATE, PUBLIC, REGISTER, first_file
from audit_tco_frontier_depth_roundtrip import exact_pose
from audit_tco_frontier_forty_axial_depth import (
    ARMS, MAX_PER_VIEW, RNG_SEED, checked_path, errors, quiet_cpu, sample_digest,
)
from audit_tco_frontier_metric_depth import camera_depth
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha


OVERLAP = PUBLIC / "reference_camera/consistency.json"
ROOMS = ("courtyard", "electro", "chess/seq-03")
SEEDS = (17, 117, 1017)
VIEWS = tuple(range(5))
ORDER_SPLIT = (0, 1, 2)
IDENTITY = ("dataset", "room", "frames", "input_sha256", "reference_sha256")


def overlap_partition(record):
    edges = {tuple(sorted((pair["source"], pair["target"])))
             for pair in record["depth"]["pairs"] if pair["n"]}
    components = []
    remaining = set(VIEWS)
    while remaining:
        component = {min(remaining)}
        while True:
            adjacent = {v for edge in edges if component.intersection(edge) for v in edge}
            if adjacent <= component:
                break
            component.update(adjacent)
        components.append(sorted(component))
        remaining -= component
    return components


def support(room):
    slug = room["slug"] + ".npz"
    model = checked_path(first_file(p / "packets/model" / slug for p in ARCHIVES), room["model_file_sha256"])
    reference = checked_path(first_file(p / "packets/reference" / slug for p in ARCHIVES), room["reference_file_sha256"])
    with np.load(model, allow_pickle=False) as packet, np.load(reference, allow_pickle=False) as truth:
        ext, intrinsics = exact_pose(packet["extrs"]), packet["intrs"]
        points, mask = truth["pointclouds"], truth["valid_mask"]
    if (mask.shape != (5, *room["raster"]) or points.shape != (*mask.shape, 3) or
            mask.dtype != np.bool_ or int(mask.sum()) != room["valid_points"]):
        raise ValueError("The signed reference population does not match the released input")
    views = []
    for v, frame in enumerate(room["frames"]):
        valid = np.flatnonzero(mask[v])
        if not len(valid):
            raise ValueError("Every held-out view needs positive reference support")
        local = np.sort(np.random.default_rng(RNG_SEED + v).choice(
            len(valid), size=min(len(valid), MAX_PER_VIEW), replace=False))
        y, x = np.unravel_index(valid, mask.shape[1:])
        world = points[v, y, x]
        sampled, p95 = camera_depth(world[local], np.column_stack((x[local], y[local])), ext[v], intrinsics[v])
        axial = world.astype(np.float64) @ ext[v, 2, :3] + ext[v, 2, 3]
        if (np.any(axial <= 0) or not np.isfinite(axial).all() or p95 > 1.5 or
                not np.allclose(axial[local], sampled, rtol=0, atol=1e-10)):
            raise ValueError("Invalid reference axial depth, ray or fit support")
        views.append(dict(y=y, x=x, truth=axial, fit=local, frame=frame,
                          target_pixels=len(valid), donor_pixels=len(local),
                          donor_raster_indices_sha256=sample_digest(valid[local]),
                          target_raster_indices_sha256=sample_digest(valid), reference_reprojection_p95_px=p95,
                          reference_depth_m_q05_q50_q95=np.quantile(axial, [.05, .5, .95]).tolist()))
    return views


def frozen(room, inventory):
    rows = [r for r in inventory if r["arm"] == "ZERO" and r["room"] == room["room"] and
            r["status"] == "completed" and r["registry"].startswith("historical")]
    if len(rows) != 3 or any(r["steps"] != 0 or any(r[key] != room[key] for key in IDENTITY) for r in rows):
        raise ValueError("Frozen source window differs from the corresponding forty-step packet")
    digests = sorted({r["source_file_sha256"] for r in rows})
    depths = []
    for digest in digests:
        path = checked_path(first_file(p / "sources" / (digest + ".npz") for p in ARCHIVES), digest)
        with np.load(path, allow_pickle=False) as arrays:
            depths.append(arrays["depth"])
    if any(not np.array_equal(depths[0], other) for other in depths[1:]):
        raise ValueError("Archived frozen depth differed across its historical seeds")
    return depths[0], dict(prediction_files_sha256=digests, archived_seeds=sorted(r["seed"] for r in rows))


def adapted(job, row, room):
    identifier, arm, seed = (job[key] for key in ("id", "arm", "seed"))
    if row is None or row["status"] != "completed":
        return None, dict(id=identifier, status=row["status"] if row else "unreleased")
    if any(row[key] != job[key] for key in (*IDENTITY, "steps", "arm", "seed")) or any(
            job[key] != room[key] for key in (*IDENTITY, "raster")):
        raise ValueError("The prediction and reference window do not match")
    attempts = PRIVATE / "forty_step/cases" / identifier
    path, = [p for p in attempts.glob("attempt*/model/complete.json") if sha(p) == row["model_receipt_sha256"]]
    receipt = read(path)
    if (any(receipt[key] != job[key] for key in (*IDENTITY, "steps", "arm", "seed")) or
            receipt["predictions_sha256"] != row["predictions_sha256"] or
            receipt["completed_adam_updates"] != 40 or receipt["active_counts"] != [384] * 40 or
            receipt["input_file_sha256"] != room["model_file_sha256"] or
            receipt["reference_file_sha256"] != room["reference_file_sha256"] or receipt["rental_compute_usd"] != 0):
        raise ValueError(f"Incorrect model run identity {identifier}")
    prediction = checked_path(path.with_name("prediction.npz"), row["predictions_sha256"])
    with np.load(prediction, allow_pickle=False) as arrays:
        depth = arrays["depth"]
    return depth, dict(id=identifier, status="completed", arm=arm, seed=seed,
                       prediction_sha256=row["predictions_sha256"], model_receipt_sha256=row["model_receipt_sha256"],
                       starting_scale=receipt["initial_scale"]["scale"],
                       final_scale=receipt["final_predicted_scale"]["scale"], view_permutations=receipt["view_permutations"])


def fit_log_median(log_ratios, donor_indices, target):
    if target in donor_indices or len(set(donor_indices)) != len(donor_indices) or not donor_indices:
        raise ValueError("Calibration donor views must be nonempty, unique and disjoint from the target")
    fit = np.concatenate([log_ratios[i] for i in donor_indices])
    return float(np.exp(np.median(fit))), len(fit)


def score(depth, views, raster, frames, starting_scale=None, final_scale=None):
    if depth.shape != (1, 5, *raster, 1):
        raise ValueError("Prediction and target rasters disagree")
    truth = [row["truth"] for row in views]
    raw = [depth[0, v, row["y"], row["x"], 0].astype(np.float64) for v, row in enumerate(views)]
    if any(not np.isfinite(values).all() or np.any(values <= 0) for values in raw):
        raise ValueError("Positive finite predicted depth is required for log-ratio fits")
    logs = [np.log(truth[v][row["fit"]] / raw[v][row["fit"]]) for v, row in enumerate(views)]
    fold_cache = {}

    def evaluate(v, donors):
        key = (v, donors)
        if key not in fold_cache:
            scale, count = fit_log_median(logs, donors, v)
            fold_cache[key] = dict(held_out_frame=frames[v], donor_frames=[frames[i] for i in donors],
                                   donor_sample_count=count, scale=scale,
                                   errors=errors(raw[v] * scale, truth[v]))
        return fold_cache[key]

    global_folds = [evaluate(v, tuple(i for i in VIEWS if i != v)) for v in VIEWS]
    partitions = []
    for group in combinations(VIEWS, 3):
        folds = [evaluate(v, tuple(i for i in VIEWS if i != v and ((i in group) == (v in group))))
                 for v in VIEWS]
        partitions.append(dict(partition=[[frames[i] for i in VIEWS if i in group],
                                           [frames[i] for i in VIEWS if i not in group]],
                               original_order_split=group == ORDER_SPLIT, metrics=summarize(folds),
                               folds=folds))
    selected, = [case for case in partitions if case["original_order_split"]]
    alternatives = [case["metrics"]["equal_view_mae_mm"] for case in partitions if not case["original_order_split"]]
    primary_mae = selected["metrics"]["equal_view_mae_mm"]
    fixed_scale = {
        key: summarize([dict(errors=errors(raw[v] * value, truth[v])) for v in VIEWS])
        for key, value in (("common_starting", starting_scale), ("own_final", final_scale)) if value is not None
    }
    fit_distributions = [dict(frame=frames[v], log_reference_to_raw_depth_q05_q50_q95=np.quantile(
        logs[v], [.05, .50, .95]).tolist()) for v in VIEWS]
    return dict(global_other=dict(metrics=summarize(global_folds), folds=global_folds), order_split=selected,
                alternative_partitions=[case for case in partitions if not case["original_order_split"]],
                order_split_rank_1_best=1 + sum(value < primary_mae - 1e-9 for value in alternatives),
                alternative_mae_mm_min_median_max=[min(alternatives), float(np.median(alternatives)), max(alternatives)],
                fixed_scale_comparators=fixed_scale, donor_fit_distributions=fit_distributions)


def summarize(folds):
    rows = [fold["errors"] for fold in folds]
    weights = [row["samples"] for row in rows]
    return dict(equal_view_mae_mm=float(np.mean([row["mae_mm"] for row in rows])),
                equal_view_mean_absolute_relative=float(np.mean([row["mean_absolute_relative"] for row in rows])),
                pooled_all_valid_pixels_mae_mm=float(np.average([row["mae_mm"] for row in rows], weights=weights)),
                target_pixels_total=sum(weights))


def replay(pairs):
    public_scores = PUBLIC / "forty_step" / f"pairs_{pairs:02d}.json"
    public_report = PUBLIC / "forty_step" / f"reports_{pairs:02d}.json"
    imports = (Path(__file__).resolve(), INVENTORY, OVERLAP, REGISTER, public_scores, public_report,
               ROOT / "scripts/audit_tco_frontier_forty_axial_depth.py",
               ROOT / "scripts/audit_tco_frontier_depth_roundtrip.py",
               ROOT / "scripts/audit_tco_frontier_metric_depth.py")
    committed(*imports)
    archive, overlap, registry = (read(p) for p in (INVENTORY, OVERLAP, REGISTER))
    released, report = read(public_scores), read(public_report)
    if (released["registration_sha256"] != sha(REGISTER) or released["rental_compute_usd"] != 0 or
            report["gpu_rows_sha256"] != sha(public_scores) or report["scored_pairs"] != pairs or
            overlap["inventory_sha256"] != sha(INVENTORY)):
        raise ValueError("The reference overlap or paired horizon release has changed")
    jobs = {(job["room"], job["seed"], job["arm"]): job for job in registry["jobs"]}
    natives = {row["id"]: row for row in released["rows"] if row["readout"] == "native"}
    results = {}
    for name in ROOMS:
        room, = [r for r in archive["rooms"] if r["room"] == name]
        geometry = overlap["rooms"][name]
        if (geometry["frames"] != room["frames"] or geometry["model_packet_sha256"] != room["model_file_sha256"] or
                geometry["reference_packet_sha256"] != room["reference_file_sha256"]):
            raise ValueError("The grouping evidence uses a different window")
        components = overlap_partition(geometry)
        if name == "courtyard" and components != [[0, 1, 2], [3, 4]]:
            raise ValueError("The committed Courtyard reference-overlap split was not reproduced")
        views = support(room)
        base, proof = frozen(room, archive["rows"])
        adapted_results, frozen_scales = {}, []
        for seed in SEEDS:
            paired = {}
            for arm in ARMS:
                job = jobs[(name, seed, arm)]
                depth, receipt = adapted(job, natives.get(job["id"]), room)
                if depth is not None:
                    matched = next((prior for prior in paired.values() if prior["status"] == "completed"), None)
                    if matched and (matched["starting_scale"] != receipt["starting_scale"] or
                                    matched["view_permutations"] != receipt["view_permutations"]):
                        raise ValueError("The successful pair did not have the same starting scale or render schedule")
                    frozen_scales.append(receipt["starting_scale"])
                    receipt.update(score(depth, views, room["raster"], room["frames"],
                                         receipt["starting_scale"], receipt["final_scale"]))
                paired[arm] = receipt
            adapted_results[str(seed)] = paired
        if frozen_scales and max(frozen_scales) - min(frozen_scales) > 1e-5:
            raise ValueError("Starting multipliers in the common window disagree")
        selected_frames = [[room["frames"][i] for i in component] for component in components]
        results[name] = dict(model_packet_sha256=room["model_file_sha256"],
                             reference_sha256=room["reference_file_sha256"], split_from_reference_overlap=name == "courtyard",
                             reference_overlap_components_frame_ids=selected_frames,
                             support=[{k: v for k, v in view.items() if k not in ("y", "x", "truth", "fit")} for view in views],
                             frozen=dict(**proof, **score(base, views, room["raster"], room["frames"],
                                                          frozen_scales[0] if frozen_scales else None)),
                             adapted=adapted_results)
        print(name, "sealed complete arms by seed",
              [(s, sum(r["status"] == "completed" for r in arms.values())) for s, arms in adapted_results.items()], flush=True)
    return dict(provenance={p.relative_to(ROOT).as_posix(): sha(p) for p in imports}, release_pairs=pairs,
                fit_sample_cap_per_donor=MAX_PER_VIEW, sample_seed=RNG_SEED, rooms=results,
                question="Can reference-fitted depth scale transfer to a completely held-out view within a pre-existing overlap group?",
                design="Each fold excludes the entire held-out view from the log-median fit. Capped equal-size deterministic samples from the other eligible views fit an oracle scale. Score every eligible target pixel. The main mean weights the five target views equally. Repeat across all ten size-three/two partitions. Frozen is a single output repeated identically across three historical seeds.",
                interpretation="The Courtyard grouping follows the committed reference-depth overlap components. The analogous first-three/last-two split is a negative control on Electro and Chess. This post hoc diagnostic uses reference depths for calibration, within exposed model inputs. It does not demonstrate a deployment method, new-location generalization, or statistical significance. In a separate leave-one-view-out fold, a view may serve as another fold's donor.",
                rental_compute_usd=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, choices=range(1, 16), required=True, metavar="N")
    args = parser.parse_args()
    quiet_cpu()
    result = replay(args.pairs)
    seal(PUBLIC / "camera_prior_audit" / f"held_view_scale_{args.pairs:02d}.json", result)


if __name__ == "__main__":
    main()
