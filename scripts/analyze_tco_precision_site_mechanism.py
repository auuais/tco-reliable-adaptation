"""Compare sealed paired fit trajectories and scale-centered Faro axial residuals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


STUDY = "tco_precision_independent_scans_v1"
ROOT = Path(__file__).resolve().parents[1]
STEPS = ("step_1", "step_3", "step_10")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, context):
    if not condition:
        raise ValueError(context)


def checked_arrays(path, digest):
    require(sha(path) == digest, f"Archive hash mismatch for {path}")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def load_fit(runs, identifier, pins, provenance):
    score_path = runs / "scores" / f"{identifier}.json"
    score = load_json(score_path)
    spec = score["spec"]
    job = spec["job"]
    require(job["id"] == identifier, identifier)
    require(spec["manifest_sha256"] == provenance["manifest_sha256"] and
            spec["image"] == provenance["image"], identifier)
    candidates = [path for path in (runs / "fits" / identifier).glob("attempt_*/model/complete.json")
                  if sha(path) == spec["model_receipt_sha256"]]
    require(len(candidates) == 1, identifier)
    path, = candidates
    receipt = load_json(path)
    require(all(receipt[k] == v for k, v in job.items()), identifier)
    terminal = load_json(path.parents[1] / "terminal.json")
    require(terminal["status"] == "completed" and
            terminal["receipt_sha256"] == spec["model_receipt_sha256"], identifier)
    for key in ("input_sha256", "input_file_sha256"):
        require(receipt[key] == pins[key], identifier)
    pred = checked_arrays(path.with_name("prediction.npz"), score["prediction_sha256"])
    require(score["prediction_sha256"] == receipt["predictions_sha256"], identifier)
    gradients, pose = {}, {}
    if receipt["steps"]:
        require(receipt["completed_adam_updates"] == 10, identifier)
        gradients = checked_arrays(path.with_name("lora_gradients.npz"),
                                   receipt["lora_gradients_sha256"])
        require(set(gradients) == set(STEPS), identifier)
        for step, vector in gradients.items():
            metadata = receipt["lora_gradient_steps"][step]
            require(vector.shape == (metadata["count"],) and vector.dtype == np.float32 and
                    np.isfinite(vector).all() and
                    hashlib.sha256(vector.tobytes()).hexdigest() == metadata["sha256"], identifier)
        pose = checked_arrays(path.with_name("pose_boundaries.npz"),
                              receipt["pose_boundaries_sha256"])
    return dict(score=score, receipt=receipt, depth=pred["depth"][0, ..., 0],
                gradients=gradients, pose=pose,
                provenance=dict(receipt_sha256=sha(path), score_sha256=sha(score_path),
                                prediction_sha256=score["prediction_sha256"],
                                attempt=path.parents[1].name))


def vector_metrics(stock, stable):
    a, b = stock.astype(np.float64), stable.astype(np.float64)
    joint = (a != 0) & (b != 0)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    return dict(cosine=float(np.clip(np.dot(a, b) / (norm_a * norm_b), -1, 1)),
                relative_l2=float(np.linalg.norm(b-a) / norm_a),
                sign_mismatch_joint_nonzero=float(np.mean(np.signbit(a[joint]) != np.signbit(b[joint]))),
                joint_nonzero=int(joint.sum()))


def axial_geometry(stock, stable, frozen, truth, mask):
    depths = [fit["depth"] for fit in (stock, stable, frozen)]
    shared = mask & np.isfinite(truth) & (truth > 0)
    for depth in depths:
        shared &= np.isfinite(depth) & (depth > 0)
    residual = [np.log(depth[shared].astype(np.float64) / truth[shared]) for depth in depths]
    # Logs split multiplicative scale into a constant and a spatially varying component.
    centers = [float(np.median(item)) for item in residual]
    centered = [item - center for item, center in zip(residual, centers)]
    views = []
    offset = 0
    for index, support in enumerate(shared.sum(axis=(1, 2))):
        support = int(support)
        require(support > 0, f"Empty Faro view {index} in {stock['receipt']['slug']}")
        view = [item[offset:offset+support] for item in centered]
        local = [float(np.mean(np.abs(item-np.median(item)))) for item in view]
        views.append(dict(view=index, pixels=support, stock_abs_log_error=local[0],
                          stable_abs_log_error=local[1], frozen_abs_log_error=local[2],
                          stable_minus_stock=local[1]-local[0]))
        offset += support
    pooled = [float(np.mean(np.abs(item))) for item in centered]
    return dict(pixels=int(shared.sum()), stock_median_log_scale=centers[0],
                stable_median_log_scale=centers[1], frozen_median_log_scale=centers[2],
                stock_centered_abs_log_error=pooled[0], stable_centered_abs_log_error=pooled[1],
                frozen_centered_abs_log_error=pooled[2],
                stable_minus_stock_centered_abs_log_error=pooled[1]-pooled[0],
                stable_vs_stock_centered_log_depth_rms=float(np.sqrt(np.mean((centered[1]-centered[0])**2))),
                stable_minus_stock_per_view_centered_abs_log_error=float(np.mean(
                    [view["stable_minus_stock"] for view in views])), views=views)


def paired(stock, stable, frozen, truth, mask):
    a, b = stock["receipt"], stable["receipt"]
    for key in ("slug", "seed", "frames", "input_sha256", "lora_initial_sha256",
                "lora_gradient_order", "view_schedule_sha256", "view_permutations"):
        require(a[key] == b[key], f"{a['id']}/{b['id']} mismatch {key}")
    for fit in (stock, stable):
        require(fit["score"]["frozen_prediction_sha256"] == frozen["score"]["prediction_sha256"],
                fit["receipt"]["id"])
    scores = {}
    for readout, score in stock["score"]["scores"].items():
        alternative = stable["score"]["scores"][readout]
        scores[readout] = {**{f"delta_{key}": alternative[key] - score[key] for key in
                              ("accuracy_mm", "completeness_mm", "align_scale", "valid_points")},
                          "stock_accuracy_mm": score["accuracy_mm"],
                          "stable_accuracy_mm": alternative["accuracy_mm"],
                          "accuracy_change_pct": 100 * (alternative["accuracy_mm"] /
                                                        score["accuracy_mm"] - 1),
                          "stock_align_scale": score["align_scale"],
                          "stable_align_scale": alternative["align_scale"]}
    pose = {}
    for key, value in stock["pose"].items():
        pose[key] = float(np.max(np.abs(value.astype(np.float64) - stable["pose"][key])))
    gradients = {step: vector_metrics(stock["gradients"][step], stable["gradients"][step]) for step in STEPS}
    for step in STEPS:
        gradients[step].update(stock_preclip=a["lora_gradient_steps"][step]["preclip_norm"],
                               stable_preclip=b["lora_gradient_steps"][step]["preclip_norm"])
    losses = [{key: after[key]-value for key, value in before.items()} for before, after in
              zip(a["losses"], b["losses"], strict=True)]
    return dict(site=a["slug"], seed=a["seed"], scores=scores, gradients=gradients,
                axial=axial_geometry(stock, stable, frozen, truth, mask),
                pose_max_abs_delta=pose, stock_step1_pose=a["pose_loss_calls"][0],
                stable_step1_pose=b["pose_loss_calls"][0], loss_deltas=losses)


def flat(row):
    result = {"site": row["site"], "seed": row["seed"]}
    for name, metrics in row["scores"].items():
        result.update({f"{name}_{metric}": value for metric, value in metrics.items()})
    for step, metrics in row["gradients"].items():
        result.update({f"{step}_{metric}": value for metric, value in metrics.items()})
    result.update({key: value for key, value in row["axial"].items() if key != "views"})
    result.update({f"max_delta_{key}": value for key, value in row["pose_max_abs_delta"].items()})
    for step, values in enumerate(row["loss_deltas"], 1):
        result.update({f"loss_delta_{key}_step_{step}": value for key, value in values.items()})
    return result


def accuracy(row, readout="full_supplied_normalized"):
    return row["scores"][readout]["accuracy_change_pct"]


def local_error(row):
    return 100 * row["axial"]["stable_minus_stock_per_view_centered_abs_log_error"]


def summarize(rows, repeats, bridge_path):
    bridge = load_json(bridge_path)
    site_scores = {item["site"]: item["stable_vs_stock_error_percent"] for item in bridge["sites"]}
    sites = []
    within_accuracy, within_error = [], []
    gradient_repeats = [item[key] for item in repeats.values()
                        for key in ("stock_repeat_minus_primary", "stable_repeat_minus_primary")]
    for site in sorted(repeats):
        matches = [row for row in rows if row["site"] == site]
        repeat = repeats[site]
        paired_accuracy = [accuracy(row) for row in matches]
        local = [local_error(row) for row in matches]
        pooled = float(100 * np.expm1(np.mean(np.log1p(np.asarray(paired_accuracy) / 100))))
        require(np.isclose(pooled, site_scores[site]["dense_faro"]["accuracy_mm"], atol=1e-9),
                f"Dense Faro bridge endpoint mismatch for {site}")
        within_accuracy.extend(paired_accuracy - np.mean(paired_accuracy))
        within_error.extend(local - np.mean(local))
        sites.append(dict(
            site=site, accuracy_change_pct=pooled,
            accuracy_seed_7_pct=paired_accuracy[0], accuracy_seed_17_pct=paired_accuracy[1],
            accuracy_seed_42_pct=paired_accuracy[2], accuracy_repeat_7_pct=accuracy(repeat["pair"]),
            local_log_error_change_pp=float(np.mean(local)),
            local_log_error_seed_7_pp=local[0], local_log_error_seed_17_pp=local[1],
            local_log_error_seed_42_pp=local[2], local_log_error_repeat_7_pp=local_error(repeat["pair"]),
            mean_step_1_cosine=float(np.mean([row["gradients"]["step_1"]["cosine"] for row in matches])),
            sparse_faro_accuracy_change_pct=site_scores[site]["sparse_faro"]["accuracy_mm"],
            sparse_mobile_accuracy_change_pct=site_scores[site]["sparse_mobile"]["accuracy_mm"]))
    correlations = {}
    for endpoint in ("accuracy_change_pct", "sparse_faro_accuracy_change_pct", "sparse_mobile_accuracy_change_pct"):
        for remove in (None, "arkit__467306__47333923"):
            keep = [site for site in sites if site["site"] != remove]
            correlations[f"{endpoint}_excluding_{remove or 'none'}"] = float(np.corrcoef(
                [site["local_log_error_change_pp"] for site in keep],
                [site[endpoint] for site in keep])[0, 1])
    gradients = {}
    for step in STEPS:
        gradients[step] = {}
        for key, sample in (("between_arms", rows), ("within_arm_repeats", gradient_repeats)):
            gradients[step][key] = [float(x) for x in np.percentile(
                [row["gradients"][step]["cosine"] for row in sample], [0, 25, 50, 75, 100])]
    summary = dict(
        bridge_sha256=sha(bridge_path),
        local_error_accuracy_pearson=correlations,
        within_site_seed_pearson=float(np.corrcoef(within_error, within_accuracy)[0, 1]),
        first_step_cosine_accuracy_pearson=float(np.corrcoef(
            [site["mean_step_1_cosine"] for site in sites],
            [site["accuracy_change_pct"] for site in sites])[0, 1]),
        local_error_accuracy_matching_sign=sum(bool(np.sign(local_error(row)) == np.sign(accuracy(row)))
                                               for row in rows),
        seed_7_repeat_matching_accuracy_sign=sum(bool(np.sign(site["accuracy_seed_7_pct"]) ==
                                                      np.sign(site["accuracy_repeat_7_pct"])) for site in sites),
        site_accuracy_all_seeds_same_sign=sum(len({np.sign(site[f"accuracy_seed_{seed}_pct"])
                                                   for seed in (7, 17, 42)}) == 1 for site in sites),
        cosine_min_q1_median_q3_max=gradients,
        median_absolute_accuracy_change_pct={
            key: median([abs(accuracy(row)) for row in sample]) for key, sample in (
                ("between_arms_seed_7", [row for row in rows if row["seed"] == 7]),
                ("within_arm_repeat_seed_7", gradient_repeats))},
        median_absolute_local_log_error_change_pp={
            key: median([abs(local_error(row)) for row in sample]) for key, sample in (
                ("between_arms_seed_7", [row for row in rows if row["seed"] == 7]),
                ("within_arm_repeat_seed_7", gradient_repeats))},
        group_summary={label: dict(
            sites=len(group),
            median_local_log_error_change_pp=median([site["local_log_error_change_pp"] for site in group]),
            median_mean_step_1_cosine=median([site["mean_step_1_cosine"] for site in group]))
            for label, group in (
                ("accuracy_gain", [site for site in sites if site["accuracy_change_pct"] < 0]),
                ("accuracy_loss", [site for site in sites if site["accuracy_change_pct"] > 0]))})
    return sites, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("E:/ResearchData/TCO"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/tco_precision_site_diagnostics_v1")
    args = parser.parse_args()
    runs = args.data / "runs" / STUDY
    prep = args.data / "preparation" / STUDY
    provenance = load_json(runs / "input_provenance.json")
    rows, repeats, links = [], {}, {}
    for site, pins in sorted(provenance["sites"].items()):
        model = checked_arrays(prep / "model" / f"{site}.npz", pins["input_file_sha256"])
        reference = checked_arrays(prep / "reference" / f"{site}.npz", pins["reference_file_sha256"])
        points = reference["pointclouds"].astype(np.float64)
        extr = model["extrs"].astype(np.float64)
        truth = np.einsum("vhwc,vc->vhw", points, extr[:, 2, :3]) + extr[:, 2, 3, None, None]
        mask = reference["valid_mask"]

        def fit(suffix):
            identifier = f"{site}_{suffix}"
            data = load_fit(runs, identifier, pins, provenance)
            links[identifier] = data["provenance"]
            return data

        frozen = fit("frozen")
        for seed in (7, 17, 42):
            stock = fit(f"{seed}_original_stock")
            stable = fit(f"{seed}_original_stable")
            rows.append(paired(stock, stable, frozen, truth, mask))
            if seed == 7:
                stock_repeat = fit("7_original_stock_repeat")
                stable_repeat = fit("7_original_stable_repeat")
                repeats[site] = dict(
                    pair=paired(stock_repeat, stable_repeat, frozen, truth, mask),
                    stock_repeat_minus_primary=paired(stock, stock_repeat, frozen, truth, mask),
                    stable_repeat_minus_primary=paired(stable, stable_repeat, frozen, truth, mask))
        print(f"Verified and reduced {site}", flush=True)
    require(len(rows) == 36 and len(repeats) == 12, "Incomplete site/seed grid")
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "mechanism_pairs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(flat(rows[0])))
        writer.writeheader()
        writer.writerows(flat(row) for row in rows)
    sites, summary = summarize(
        rows, repeats, ROOT / "results" / STUDY / "geometry_qa/bridge_comparison.json")
    with (args.output / "mechanism_sites.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(sites[0]))
        writer.writeheader()
        writer.writerows(sites)
    payload = dict(study=STUDY, launch_commit=provenance["launch_commit"],
                   input_provenance_sha256=sha(runs / "input_provenance.json"),
                   fits=links, pairs=rows, repeats=repeats, sites=sites, summary=summary)
    (args.output / "mechanism_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (args.output / "mechanism.json").write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
