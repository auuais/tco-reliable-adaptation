"""Compare sealed endpoint depth-agreement scores with aligned geometry outcomes."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from analyze_tco_precision_site_mechanism import load_json, require, sha
from evaluate_tco_precision_site_gate import COHORTS, METRICS, READOUT, SEEDS, labels
from tco_one_percent_geometry import scene_scale
from tco_step8_depth_agreement import evaluate_step8

ROOT = Path(__file__).resolve().parents[1]


def verified(path, expected):
    require(sha(path) == expected, f"Archive hash mismatch: {path}")
    return path


def endpoint(runs, row, want_steps):
    identifier = row["job"]["id"]
    attempts = [a for a in row["attempts"] if a["status"] == "completed"]
    require(len(attempts) == 1, f"Ambiguous completion for {identifier}")
    attempt, = attempts
    folder = runs / "fits" / identifier / attempt["attempt"]
    terminal = load_json(verified(folder / "terminal.json", attempt["terminal_sha256"]))
    receipt = load_json(verified(folder / "model/complete.json", row["model_receipt_sha256"]))
    score = load_json(verified(runs / "scores" / f"{identifier}.json", row["score_sha256"]))
    require(terminal["status"] == "completed" and terminal["receipt_sha256"] == row["model_receipt_sha256"]
            and receipt["completed_adam_updates"] == want_steps and row["job"]["steps"] == want_steps
            and all(receipt[k] == v for k, v in row["job"].items())
            and score["spec"]["job"] == row["job"]
            and score["spec"]["model_receipt_sha256"] == row["model_receipt_sha256"]
            and all(score["scores"][READOUT][key] == value
                    for key, value in row["scores"][READOUT].items()), f"Changed endpoint {identifier}")
    digest = receipt["predictions_sha256"]
    require(digest == row["model"]["predictions_sha256"] == score["prediction_sha256"], identifier)
    with np.load(verified(folder / "model/prediction.npz", digest), allow_pickle=False) as packet:
        prediction = {k: packet[k] for k in ("depth", "extrinsics")}
    return prediction, score, digest


def metric_depth(current, frozen, scale, normalization):
    a, b = current.astype(np.float64), frozen.astype(np.float64)
    require(a.shape == b.shape, "Endpoint shapes changed")
    valid = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
    require(valid.any(), "No paired finite positive depth")
    ratio = float(np.median(a[valid] / b[valid]))
    require(ratio == normalization["median_adapted_to_frozen_ratio"]
            and scale == normalization["frozen_depth_to_rig_scale"]
            and int(valid.sum()) == normalization["positive_finite_paired_pixels"],
            "Endpoint normalization did not reproduce")
    # The official scorer narrows after ratio normalization, then multiplies
    # the FP32 metric gauge from the frozen prediction.
    return (a / ratio).astype(frozen.dtype) * np.float32(scale)


def pair(runs, archive, site, seed, prior, intr, frozen, frozen_digest, scale):
    results = {}
    for arm in ("stock", "stable"):
        source = archive[f"{site}_{seed}_original_{arm}"]
        prediction, score, digest = endpoint(runs, source, want_steps=10)
        require(score["frozen_prediction_sha256"] == frozen_digest, f"Changed frozen source {site}")
        require(source["job"]["input_file_sha256"] == archive[f"{site}_frozen"]["job"]["input_file_sha256"],
                f"Changed camera packet {site}")
        depth = metric_depth(prediction["depth"], frozen["depth"], scale, score["normalization"])
        results[arm] = dict(agreement=evaluate_step8(depth, prior, intr),
                            geometry={m: score["scores"][READOUT][f"{m}_mm"] for m in METRICS},
                            prediction_sha256=digest, score_sha256=source["score_sha256"])
    a, b = results["stock"], results["stable"]
    graphs = [[edge["views"] for edge in arm["agreement"]["pairs"] if edge["score"] is not None]
              for arm in (a, b)]
    raw = [arm["agreement"]["score"] for arm in (a, b)]
    valid = all(value is not None and math.isfinite(value) and value > 0 for value in raw)
    delta = math.log(raw[1] / raw[0]) if valid else None
    geometry = {metric: math.log(b["geometry"][metric] / a["geometry"][metric]) for metric in METRICS}
    return dict(site=site, seed=seed, same_supported_graph=graphs[0] == graphs[1],
                agreement_log_change=delta, geometry_log_changes=geometry,
                choose_stable=decision(delta), labels=labels(**geometry), **results)


def decision(delta):
    return None if delta is None or delta == 0 else delta < 0


def average(rows, strict_graph=False):
    deltas = [row["agreement_log_change"] for row in rows]
    comparable = all(value is not None for value in deltas)
    comparable &= not strict_graph or all(row["same_supported_graph"] for row in rows)
    return mean(deltas) if comparable else None


def summarize(rows):
    values = [row["agreement_log_change"] for row in rows if row["agreement_log_change"] is not None]
    comparisons = {}
    targets = {
        "accuracy_improves": lambda row: decision(row["geometry_log_changes"]["accuracy"]),
        "completeness_improves": lambda row: decision(row["geometry_log_changes"]["completeness"]),
        "both_improve": lambda row: row["labels"]["both_improve"],
        "joint_benefit": lambda row: row["labels"]["joint_benefit"],
    }
    for name, target in targets.items():
        counts = Counter((row["choose_stable"], target(row)) for row in rows)
        tp, tn, fp, fn = (counts[key] for key in ((True, True), (False, False), (True, False), (False, True)))
        comparisons[name] = dict(tp=tp, tn=tn, fp=fp, fn=fn,
                                 abstain=len(rows) - tp - tn - fp - fn)
    return dict(rows=len(rows), supported=len(values),
                mean_agreement_log_change=mean(values) if values else None,
                median_agreement_log_change=median(values) if values else None,
                comparisons=comparisons)


def analyze(data_root, study):
    fits = ROOT / "results" / study / "fits.json"
    archive = load_json(fits)["runs"]
    runs = data_root / "runs" / study
    sites = sorted({row["site"] for row in archive.values()
                    if row["role"] == "frozen" and row["job"]["dataset"] == "arkitscenes"})
    require(len(sites) == {"tco_precision_fresh_sites_v1": 6, "tco_precision_independent_scans_v1": 12}[study],
            f"Unexpected site roster in {study}")
    pairs, summaries = [], []
    for site in sites:
        entry = archive[f"{site}_frozen"]
        frozen, frozen_score, digest = endpoint(runs, entry, want_steps=0)
        path = data_root / "preparation" / study / "model" / f"{site}.npz"
        with np.load(verified(path, entry["job"]["input_file_sha256"]), allow_pickle=False) as packet:
            prior, intr = packet["extrs"], packet["intrs"]
        # These are supplied W2C extrinsics, as used directly by the scoring
        # renderer and frozen VGGT's baseline gauge.
        scale, _ = scene_scale(torch.from_numpy(prior).reshape(5, -1, 4).float(),
                               torch.from_numpy(frozen["extrinsics"]).reshape(5, -1, 4).float())
        require(scale is not None and float(scale) == frozen_score["normalization"]["frozen_depth_to_rig_scale"],
                f"Frozen metric gauge did not reproduce: {site}")
        rows = [pair(runs, archive, site, seed, prior, intr, frozen, digest, float(scale)) for seed in SEEDS]
        pairs.extend(rows)
        delta = average(rows)
        matched = average(rows, strict_graph=True)
        geometry = {metric: mean(row["geometry_log_changes"][metric] for row in rows) for metric in METRICS}
        summaries.append(dict(site=site, agreement_log_change=delta, choose_stable=decision(delta),
                              matched_graph_agreement_log_change=matched,
                              matching_graph_seeds=sum(row["same_supported_graph"] for row in rows),
                              geometry_log_changes=geometry, labels=labels(**geometry),
                              input_file_sha256=entry["job"]["input_file_sha256"],
                              frozen_prediction_sha256=digest, frozen_depth_to_rig_scale=float(scale)))
    matched = [dict(row, agreement_log_change=row["matched_graph_agreement_log_change"],
                    choose_stable=decision(row["matched_graph_agreement_log_change"])) for row in summaries]
    return dict(fits_sha256=sha(fits), site_summary=summarize(summaries), seed_summary=summarize(pairs),
                seed_summary_by_seed={seed: summarize([row for row in pairs if row["seed"] == seed])
                                      for seed in SEEDS},
                matching_graph_pairs=sum(row["same_supported_graph"] for row in pairs),
                matched_graph_site_summary=summarize(matched), sites=summaries, pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not torch.cuda.is_available(), "Hide GPU devices for endpoint replay")
    torch.set_num_threads(1)
    cohorts = {cohort: analyze(args.data_root, study) for cohort, study in COHORTS.items()}
    result = dict(scope="Retrospective TCO10 endpoint comparison after both fits",
                  aggregation="Mean of three paired log ratios per site, then equal-site mean and median",
                  action="Choose stable when its continuous score is strictly lower; abstain on ties or unsupported",
                  graph="Replay each arm unchanged. Report graph mismatches and an all-seeds matching-graph sensitivity.",
                  primary_readout=READOUT, score_source_sha256=sha(ROOT / "scripts/tco_step8_depth_agreement.py"),
                  script_sha256=sha(Path(__file__)), torch=torch.__version__, numpy=np.__version__, cohorts=cohorts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    flat = [dict(cohort=cohort, site=row["site"], scope=scope, seed=row.get("seed"),
                 agreement_log_change=row["agreement_log_change"], choose_stable=row["choose_stable"],
                 matching_graph_seeds=row.get("matching_graph_seeds", row.get("same_supported_graph")),
                 **{f"{metric}_log_change": delta for metric, delta in row["geometry_log_changes"].items()},
                 **row["labels"]) for cohort, data in cohorts.items()
            for scope, rows in (("site", data["sites"]), ("seed", data["pairs"])) for row in rows]
    with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


if __name__ == "__main__":
    main()
