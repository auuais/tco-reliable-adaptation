"""Decompose the squared centered Faro axial residual change of saved predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze_tco_precision_site_mechanism import (
    ROOT, STUDY, checked_arrays, load_fit, load_json, require, sha,
)


def decompose(stock, fixed, frozen, truth, mask):
    shared = mask & np.isfinite(truth) & (truth > 0)
    for depth in (stock, fixed, frozen):
        shared &= np.isfinite(depth) & (depth > 0)
    views = []
    for index, valid in enumerate(shared):
        require(valid.any(), f"Empty shared Faro view {index}")
        reference = truth[index][valid]
        e, f = [np.log(depth[index][valid].astype(np.float64)/reference) for depth in (stock, fixed)]
        e -= np.median(e)
        f -= np.median(f)
        u = f-e
        a = float(np.mean(2*e*u))
        b = float(np.mean(u*u))
        observed = float(np.mean(f*f)-np.mean(e*e))
        require(b >= 0 and np.isclose(a+b, observed, atol=1e-16, rtol=1e-12),
                f"Squared residual identity failed for view {index}")
        views.append(dict(A=a, B=b, D=observed, pixels=int(valid.sum()),
                          pixels_improved=float(np.mean(np.abs(f) < np.abs(e))),
                          stock_mse=float(np.mean(e*e)), fixed_mse=float(np.mean(f*f))))
    return views


def summarize(views):
    result = {key: float(np.mean([view[key] for view in views]))
              for key in ("A", "B", "D", "pixels_improved", "stock_mse", "fixed_mse")}
    a, b, d = (result[key] for key in ("A", "B", "D"))
    oracle = float(np.clip(-a/(2*b), 0, 1)) if b > 0 else 0.0
    result.update(oracle_scalar=oracle, oracle_D=a*oracle+b*oracle**2,
                  mse_change_pct=100 * d / result["stock_mse"],
                  category="helpful" if d < 0 else "wrong_direction" if a >= 0 else "overshoot")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("E:/ResearchData/TCO"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/tco_precision_site_diagnostics_v1")
    args = parser.parse_args()
    runs = args.data / "runs" / STUDY
    prep = args.data / "preparation" / STUDY
    provenance = load_json(runs / "input_provenance.json")
    pairs, sites, sources = [], [], {}
    for site, pins in sorted(provenance["sites"].items()):
        model = checked_arrays(prep / "model" / f"{site}.npz", pins["input_file_sha256"])
        reference = checked_arrays(prep / "reference" / f"{site}.npz", pins["reference_file_sha256"])
        extr = model["extrs"].astype(np.float64)
        truth = np.einsum("vhwc,vc->vhw", reference["pointclouds"].astype(np.float64),
                          extr[:, 2, :3]) + extr[:, 2, 3, None, None]

        def fit(suffix):
            identifier = f"{site}_{suffix}"
            data = load_fit(runs, identifier, pins, provenance)
            sources[identifier] = data["provenance"]
            return data

        frozen = fit("frozen")
        by_seed = []
        for seed in (7, 17, 42):
            stock, fixed = [fit(f"{seed}_original_{arm}") for arm in ("stock", "stable")]
            for key in ("lora_initial_sha256", "view_schedule_sha256"):
                require(stock["receipt"][key] == fixed["receipt"][key], f"Unmatched {key}: {site}/{seed}")
            for arm in (stock, fixed):
                require(arm["score"]["frozen_prediction_sha256"] == frozen["score"]["prediction_sha256"],
                        f"Unmatched frozen fit: {site}/{seed}")
            views = decompose(stock["depth"], fixed["depth"], frozen["depth"], truth, reference["valid_mask"])
            sa, fa = [arm["score"]["scores"]["full_supplied_normalized"]["accuracy_mm"]
                      for arm in (stock, fixed)]
            by_seed.append(dict(site=site, seed=seed, accuracy_change_pct=100*(fa/sa-1),
                                **summarize(views), views=views))
        all_views = [view for row in by_seed for view in row["views"]]
        accuracy = 100 * np.expm1(np.mean(np.log1p([row["accuracy_change_pct"]/100 for row in by_seed])))
        sites.append(dict(site=site, accuracy_change_pct=float(accuracy), **summarize(all_views),
                          seed_categories="/".join(row["category"] for row in by_seed),
                          seed_D_sign_switch=len({np.sign(row["D"]) for row in by_seed}) > 1,
                          seed_A_sign_switch=len({np.sign(row["A"]) for row in by_seed}) > 1))
        pairs.extend(by_seed)
        print(f"Verified and decomposed {site}", flush=True)

    require(len(sites) == 12 and len(pairs) == 36, "Incomplete primary grid")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "depth_update_decomposition.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(sites[0]))
        writer.writeheader()
        writer.writerows(sites)
    group_counts = {
        group: {category: sum(site["category"] == category for site in sites
                              if (site["accuracy_change_pct"] < 0) == gained)
                for category in ("wrong_direction", "overshoot", "helpful")}
        for group, gained in (("accuracy_gain", True), ("accuracy_loss", False))}
    result = dict(study=STUDY, input_provenance_sha256=sha(runs / "input_provenance.json"),
                  sources=sources, sites=sites, pairs=pairs, site_counts_by_accuracy=group_counts)
    (args.output / "depth_update_decomposition.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
