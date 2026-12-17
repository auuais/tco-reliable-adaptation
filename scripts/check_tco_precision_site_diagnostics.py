"""Independently replay the published precision decisions and their accuracy ceiling."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
from math import expm1, isclose, log, log1p
from pathlib import Path
from statistics import correlation, mean


ROOT = Path(__file__).resolve().parents[1] / "results"
FARO = ROOT / "tco_precision_independent_scans_v1"
DEV = ROOT / "tco_precision_fresh_sites_v1"
OUT = ROOT / "tco_precision_site_diagnostics_v1"
PRIMARY = "full_supplied_normalized"
METRICS = ("accuracy", "completeness")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(value, message):
    if not value:
        raise ValueError(message)


def close(left, right):
    require(isclose(left, right, abs_tol=1e-8, rel_tol=1e-8), f"{left} differs from {right}")


def pct(value):
    return 100 * expm1(value)


def rank_auc(scores, positives):
    comparisons = [(i, j) for i in positives for j in scores if j not in positives]
    return mean((scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j]) for i, j in comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write oracle_limits.json from the source data.")
    args = parser.parse_args()
    lock = load(OUT / "gate_frozen.json")
    for source, name in ((OUT / "prefit_features.json", "feature_sha256"),
                         (DEV / "paired_scores.csv", "development_endpoint_sha256")):
        require(sha256(source.read_bytes()).hexdigest() == lock[name], f"Changed lock input {source}")
    arm_effects = {}
    with (FARO / "paired_scores.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["readout"] == PRIMARY:
                key = row["site"], int(row["seed"])
                require(key not in arm_effects, f"Duplicate pair {key}")
                arm_effects[key] = [log(float(row[f"stable_{m}_mm"]) / float(row[f"stock_{m}_mm"]))
                                    for m in METRICS]
    sites = sorted(lock["predictions"])
    require(len(sites) == 12 and set(arm_effects) == {(s, k) for s in sites for k in (7, 17, 42)},
            "Incomplete assessment cohort")
    require(len({s.split("__")[1] for s in sites + lock["development_sites"]}) == 18,
            "Physical site overlap")
    site_effects = {s: list(map(mean, zip(*(arm_effects[s, k] for k in (7, 17, 42))))) for s in sites}
    labels = {s for s, (a, c) in site_effects.items() if a < 0 and c <= log1p(.05)}
    scores = {s: lock["predictions"][s]["score"] for s in sites}
    assessment = load(OUT / "gate_summary.json")["assessment"]
    observed_auc = rank_auc(scores, labels)
    close(observed_auc, assessment["labels"]["joint_benefit"]["exact_auc"]["auc"])
    permuted = [rank_auc(scores, set(subset)) for subset in combinations(sites, len(labels))]
    close(mean(value >= observed_auc for value in permuted),
          assessment["labels"]["joint_benefit"]["exact_auc"]["p_one_sided"])

    def policy(effects, use_fix):
        return {metric: pct(mean(values[i] if use_fix[key] else 0 for key, values in effects.items()))
                for i, metric in enumerate(METRICS)}

    choices = {
        "gate": {s: lock["predictions"][s]["fix"] for s in sites},
        "always_fix": dict.fromkeys(sites, True),
        "joint_benefit_oracle": {s: s in labels for s in sites},
        "accuracy_only_oracle": {s: site_effects[s][0] < 0 for s in sites},
    }
    for name, use_fix in choices.items():
        for metric, effect in policy(site_effects, use_fix).items():
            close(effect, assessment["policies"][name][metric]["vs_always_stock"]["change_pct"])
    seed_oracle = {key: values[0] < 0 for key, values in arm_effects.items()}
    ceiling = dict(units="percent change in geometric mean error versus always stock TCO10",
                   sites=12, matched_seed_pairs=36, sitewise=policy(site_effects, choices["accuracy_only_oracle"]),
                   site_and_seed=policy(arm_effects, seed_oracle),
                   interpretation="Uses scan outcomes after fitting both arms. Each oracle minimizes accuracy "
                                  "error over the two archived endpoints for the stated choice unit.")

    mechanism = load(OUT / "mechanism.json")
    recorded = load(FARO / "fits.json")["runs"]
    require(set(recorded) == set(mechanism["fits"]), "Mechanism fit roster differs")
    for key, lineage in mechanism["fits"].items():
        require(lineage["receipt_sha256"] == recorded[key]["model_receipt_sha256"]
                and lineage["score_sha256"] == recorded[key]["score_sha256"], f"Changed source fit {key}")
    by_pair = {(p["site"], p["seed"]): p for p in mechanism["pairs"]}
    require(len(mechanism["pairs"]) == 36 and set(by_pair) == set(arm_effects), "Incomplete mechanism pairs")
    local_change = {}
    for key, pair in by_pair.items():
        close(pct(arm_effects[key][0]), pair["scores"][PRIMARY]["accuracy_change_pct"])
        views = pair["axial"]["views"]
        require([v["view"] for v in views] == list(range(5)), f"Incomplete views {key}")
        local_change[key] = mean(v["stable_abs_log_error"] - v["stock_abs_log_error"] for v in views)
    summary = load(OUT / "mechanism_summary.json")
    close(sum((delta > 0) == (arm_effects[k][0] > 0) for k, delta in local_change.items()),
          summary["local_error_accuracy_matching_sign"])
    axial = [mean(local_change[s, k] for k in (7, 17, 42)) for s in sites]
    close(correlation(axial, [pct(site_effects[s][0]) for s in sites]),
          summary["local_error_accuracy_pearson"]["accuracy_change_pct_excluding_none"])
    decomposition = load(OUT / "depth_update_decomposition.json")
    require({(p["site"], p["seed"]) for p in decomposition["pairs"]} == set(arm_effects)
            and len(decomposition["pairs"]) == 36, "Incomplete decomposition")
    by_site = {s: [] for s in sites}
    for row in decomposition["pairs"]:
        views = row["views"]
        require(len(views) == 5, "Expected five squared-depth comparisons")
        for view in views:
            require(view["B"] >= 0 and isclose(view["A"] + view["B"], view["fixed_mse"] - view["stock_mse"],
                                                abs_tol=1e-16, rel_tol=1e-12), "Depth identity failed")
        by_site[row["site"]].extend(views)
    require(len(decomposition["sites"]) == len(sites)
            and {r["site"] for r in decomposition["sites"]} == set(sites), "Incomplete site decomposition")
    for row in decomposition["sites"]:
        group = by_site[row["site"]]
        a, b = (mean(view[k] for view in group) for k in ("A", "B"))
        for key, value in (("A", a), ("B", b), ("D", a + b)):
            close(row[key], value)
        category = "helpful"
        if a + b >= 0:
            category = "wrong_direction" if a >= 0 else "overshoot"
        require(row["category"] == category, "Invalid squared-depth classification")
    agreement = load(OUT / "endpoint_agreement.json")
    for script, key in (("replay_tco_precision_endpoint_agreement.py", "script_sha256"),
                        ("tco_step8_depth_agreement.py", "score_source_sha256")):
        require(sha256((ROOT.parent / "scripts" / script).read_bytes()).hexdigest() == agreement[key],
                f"Changed agreement script {script}")
    panel = agreement["cohorts"]["assessment"]
    require(set((row["site"], row["seed"]) for row in panel["pairs"]) == set(arm_effects),
            "Missing endpoint agreement pair")
    for entry in panel["sites"]:
        site = entry["site"]
        for i, metric in enumerate(METRICS):
            close(entry["geometry_log_changes"][metric], site_effects[site][i])
        matches = [row for row in panel["pairs"] if row["site"] == site]
        logs = []
        for row in matches:
            stock, stable = (row[arm]["agreement"] for arm in ("stock", "stable"))
            supported = [[edge["views"] for edge in arm["pairs"] if edge["score"] is not None]
                         for arm in (stock, stable)]
            require(row["same_supported_graph"] == (supported[0] == supported[1]), "Pair graph changed")
            if all(arm["score"] is not None for arm in (stock, stable)):
                logs.append(log(stable["score"] / stock["score"]))
        if len(logs) == 3:
            change = mean(logs)
            close(change, entry["agreement_log_change"])
            expected = None if change == 0 else change < 0
            require(entry["choose_stable"] is expected, "Invalid choice at the endpoint")
        else:
            require(entry["choose_stable"] is None, "Unsupported view graph should abstain")
    observed = panel["site_summary"]["comparisons"]["joint_benefit"]
    decisions = [(row["site"] in labels, row["choose_stable"]) for row in panel["sites"]]
    for key, truth, use in (("tp", True, True), ("fp", False, True),
                            ("tn", False, False), ("fn", True, False)):
        require(sum(t == truth and u is use for t, u in decisions) == observed[key],
                "Endpoint classification differs from scan outcomes")
    require(sum(u is None for _, u in decisions) == observed["abstain"], "Endpoint abstention count differs")
    if args.write:
        (OUT / "oracle_limits.json").write_bytes((json.dumps(ceiling, indent=2) + "\n").encode())
    else:
        published = load(OUT / "oracle_limits.json")
        for unit in ("sitewise", "site_and_seed"):
            for metric in METRICS:
                close(ceiling[unit][metric], published[unit][metric])
    print(f"Verified {len(recorded)} fits, {len(by_pair)} pairs, predictions and accuracy ceilings.")


if __name__ == "__main__":
    main()
