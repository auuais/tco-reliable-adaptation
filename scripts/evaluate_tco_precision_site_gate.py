"""Replay a single-feature precision-fix gate using site-paired outcomes."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
COHORTS = {
    "development": "tco_precision_fresh_sites_v1",
    "assessment": "tco_precision_independent_scans_v1",
}
READOUT = "full_supplied_normalized"
SEEDS = (7, 17, 42)
METRICS = ("accuracy", "completeness")
LABELS = ("accuracy_improves", "joint_benefit", "both_improve", "useful")
MARGIN = math.log1p(.05)
FEATURE = "rotation_tangent_relative_l2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value):
    return 100 * math.expm1(value)


def valid_score(row, feature):
    if row.get("rotation_tangent_valid") is False:
        return None
    value = row.get(feature)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def select(score, cutoff):
    return score is not None and score > cutoff


def labels(accuracy, completeness):
    return {
        "accuracy_improves": accuracy < 0,
        "joint_benefit": accuracy < 0 and completeness <= MARGIN,
        "both_improve": accuracy < 0 and completeness < 0,
        "useful": accuracy <= math.log(.95) and completeness <= MARGIN,
    }


def pair_metrics(scores):
    return {
        metric: mean(math.log(fix[metric] / stock[metric]) for stock, fix in scores)
        for metric in METRICS
    }


def load_sites(cohort, feature_rows, feature):
    folder = ROOT / "results" / COHORTS[cohort]
    with (folder / "paired_scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row["readout"] == READOUT and row["domain"] == "arkitscenes"
        ]
    lookup = {(row["site"], int(row["seed"])): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError(f"Duplicate endpoint rows in {cohort}")
    slugs = sorted({site for site, _ in lookup})
    if set(slugs) != set(feature_rows) or len(slugs) != {"development": 6, "assessment": 12}[cohort]:
        raise ValueError(f"Feature and endpoint site rosters differ in {cohort}")
    repeats = {
        (row["site"], row["seed"], row["arm"]): row["scores"][READOUT]
        for row in read(folder / "fits.json")["runs"].values()
        if row["role"] == "repeat" and row["scores"][READOUT]
    }
    sites = []
    for slug in slugs:
        score = valid_score(feature_rows[slug], feature)
        pairs = [
            tuple({metric: float(lookup[slug, seed][f"{arm}_{metric}_mm"]) for metric in METRICS}
                  for arm in ("stock", "stable"))
            for seed in SEEDS
        ]
        if any(not math.isfinite(value) or value <= 0 for pair in pairs
               for arm in pair for value in arm.values()):
            raise ValueError(f"Invalid endpoint for {slug}")
        substitution = {}
        for replace_stock, replace_fix in product((False, True), repeat=2):
            variant = []
            for arm, replace, original in zip(("stock", "stable"),
                                              (replace_stock, replace_fix), pairs[0]):
                if not replace:
                    variant.append(original)
                elif (slug, SEEDS[0], arm) in repeats:
                    variant.append({metric: repeats[slug, SEEDS[0], arm][metric + "_mm"]
                                    for metric in METRICS})
            if len(variant) == 2:
                substitution[f"{int(replace_stock)}{int(replace_fix)}"] = pair_metrics([variant, *pairs[1:]])
        delta = pair_metrics(pairs)
        sites.append(dict(site=slug, site_id=feature_rows[slug].get("site_id", slug),
                          score=score, delta=delta, labels=labels(**delta),
                          pairs=pairs, substitution=substitution))
    return sites


def confusion(predictions, truth):
    counts = Counter(zip(predictions, truth, strict=True))
    tp, tn, fp, fn = (counts[key] for key in ((True, True), (False, False), (True, False), (False, True)))
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return dict(tp=tp, tn=tn, false_alarms=fp, missed_benefits=fn,
                sensitivity=sensitivity, specificity=specificity,
                false_alarm_rate=1 - specificity if specificity is not None else None,
                precision=tp / (tp + fp) if tp + fp else None,
                accuracy=(tp + tn) / len(truth),
                balanced_accuracy=(sensitivity + specificity) / 2
                if sensitivity is not None and specificity is not None else None)


def cut(sites):
    values = sorted({row["score"] for row in sites if row["score"] is not None})
    truth = [row["labels"]["joint_benefit"] for row in sites]
    candidates = [-math.inf, *(a / 2 + b / 2 for a, b in zip(values, values[1:])), math.inf]

    def priority(cutoff):
        predictions = [select(row["score"], cutoff) for row in sites]
        stats = confusion(predictions, truth)
        objective = stats["balanced_accuracy"]
        if objective is None:
            objective = stats["accuracy"]
        return round(objective, 12), -sum(predictions), cutoff

    return max(candidates, key=priority)


def show_cut(cutoff):
    return {math.inf: "never_fix", -math.inf: "always_fix"}.get(cutoff, cutoff)


def exact_auc(scores, truth):
    positives = sum(truth)
    if positives in (0, len(truth)):
        return None
    weight = [sum((score > other) - (score < other) for other in scores) for score in scores]
    observed = sum(w for w, yes in zip(weight, truth) if yes)
    permutations = Counter(sum(group) for group in combinations(weight, positives))
    return dict(auc=.5 + observed / (2 * positives * (len(truth) - positives)),
                p_one_sided=sum(n for value, n in permutations.items() if value >= observed)
                / math.comb(len(truth), positives))


def percentile(values, probability):
    low = int(probability * (len(values) - 1))
    fraction = probability * (len(values) - 1) - low
    return values[low] * (1 - fraction) + values[min(low + 1, len(values) - 1)] * fraction


def policy(sites, actions):
    rng = random.Random(4856)
    output = dict(fix_sites=sum(actions), sites=len(sites))
    for metric in METRICS:
        deltas = [site["delta"][metric] for site in sites]
        stock = [mean(math.log(pair[0][metric]) for pair in row["pairs"]) for row in sites]
        selected = [delta if use else 0 for use, delta in zip(actions, deltas)]
        differences = {
            "vs_always_stock": selected,
            "vs_always_fix": [value - delta for value, delta in zip(selected, deltas)],
        }
        output[metric] = {"geometric_mean_mm": math.exp(mean(stock) + mean(selected))}
        for baseline, values in differences.items():
            reps = sorted(pct(mean(rng.choices(values, k=len(values)))) for _ in range(10000))
            leave_one_out = [pct(mean(values[:i] + values[i + 1:])) for i in range(len(values))]
            output[metric][baseline] = dict(change_pct=pct(mean(values)),
                                            bootstrap_95_pct=[percentile(reps, .025), percentile(reps, .975)],
                                            leave_one_site_out_range_pct=[min(leave_one_out), max(leave_one_out)])
    return output


def repeat_sensitivity(sites, actions):
    output = dict(sites_with_both_repeats=sum("11" in row["substitution"] for row in sites),
                  sites_with_repeat=sum(len(row["substitution"]) > 1 for row in sites))
    output["possible_label_flips"] = {
        label: [row["site"] for row in sites
                if any(labels(**delta)[label] != row["labels"][label]
                       for delta in row["substitution"].values())]
        for label in LABELS
    }
    output["gate_confusion_count_ranges"] = {}
    for label in LABELS:
        ranges = {}
        for name, selected, positive in (
            ("tp", True, True), ("tn", False, False),
            ("false_alarms", True, False), ("missed_benefits", False, True),
        ):
            possibilities = [
                [use == selected and labels(**delta)[label] == positive
                 for delta in row["substitution"].values()]
                for row, use in zip(sites, actions)
            ]
            ranges[name] = [sum(all(values) for values in possibilities),
                            sum(any(values) for values in possibilities)]
        output["gate_confusion_count_ranges"][label] = ranges
    for metric in METRICS:
        output[metric] = {}
        for baseline, coefficient in (("vs_always_stock", 0), ("vs_always_fix", 1)):
            ranges = [
                sorted((use - coefficient) * delta[metric] for delta in row["substitution"].values())
                for row, use in zip(sites, actions)
            ]
            output[metric][baseline + "_observed_range_pct"] = [
                pct(mean(row[i] for row in ranges)) for i in (0, -1)
            ]
    return output


def evaluate(sites, actions):
    truth = {label: [row["labels"][label] for row in sites] for label in LABELS}
    valid = [i for i, row in enumerate(sites) if row["score"] is not None]
    scores = [sites[i]["score"] for i in valid]
    return dict(
        feature_score_ties={str(value): count for value, count in Counter(scores).items() if count > 1},
        accuracy_error_ties=sum(row["delta"]["accuracy"] == 0 for row in sites),
        completeness_error_ties=sum(row["delta"]["completeness"] == 0 for row in sites),
        labels={label: dict(count=sum(values), gate_confusion=confusion(actions, values),
                            exact_auc=exact_auc(scores, [values[i] for i in valid]),
                            exact_auc_sites=len(valid)) for label, values in truth.items()},
        policies={
            "gate": policy(sites, actions),
            "always_stock": policy(sites, [False] * len(sites)),
            "always_fix": policy(sites, [True] * len(sites)),
            "joint_benefit_oracle": policy(sites, truth["joint_benefit"]),
            "accuracy_only_oracle": policy(sites, truth["accuracy_improves"]),
        },
        repeat_sensitivity=repeat_sensitivity(sites, actions),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature", default=FEATURE)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--require-frozen", action="store_true",
                        help="Verify the existing development lock before opening assessment outcomes.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "tco_precision_site_diagnostics_v1")
    args = parser.parse_args()
    payload = read(args.features)
    features = payload if isinstance(payload, list) else payload["rows"]
    args.output.mkdir(parents=True, exist_ok=True)

    def inputs(cohort):
        feature_rows = {}
        alias = {"development": "fresh", "assessment": "independent"}[cohort]
        for row in features:
            if row["cohort"] not in (alias, cohort, COHORTS[cohort]):
                continue
            if row["slug"] in feature_rows:
                raise ValueError(f"Duplicate prefit site {row['slug']}")
            feature_rows[row["slug"]] = row
        return feature_rows

    def write(filename, obj):
        (args.output / filename).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")

    development = load_sites("development", inputs("development"), args.feature)
    cutoff = cut(development)
    assessment_inputs = inputs("assessment")
    predictions = {}
    for slug, row in sorted(assessment_inputs.items()):
        score = valid_score(row, args.feature)
        predictions[slug] = dict(score=score, fix=select(score, cutoff))
    features_digest = sha256(args.features.read_bytes()).hexdigest()
    frozen = dict(feature=args.feature, feature_sha256=features_digest, direction="higher",
                  cutoff=show_cut(cutoff), development_sites=[row["site"] for row in development],
                  predictions=predictions, invalid_score_action="stock",
                  development_endpoint_sha256=sha256(
                      (ROOT / "results" / COHORTS["development"] / "paired_scores.csv").read_bytes()
                  ).hexdigest(),
                  threshold_training="Development-only balanced accuracy for joint benefit, ties favor "
                  "fewer selections then higher cutoff. If labels have one class, use raw accuracy.")
    if not args.freeze_only or args.require_frozen:
        if read(args.output / "gate_frozen.json") != frozen:
            raise ValueError("Development cutoff or prefit artifact differs from the frozen record")
    else:
        write("gate_frozen.json", frozen)
    if args.freeze_only:
        return
    assessment = load_sites("assessment", assessment_inputs, args.feature)
    all_sites = development + assessment
    if len({row["site_id"] for row in all_sites}) != len(all_sites):
        raise ValueError("Physical site IDs must be unique across cohorts")
    result = dict(frozen=frozen, readout=READOUT, seeds=SEEDS,
                  interpretation="Retrospective external replay. Existing cohort outcomes had already been reviewed. "
                  "Oracles use observed outcomes and cannot be deployed. Percentile intervals resample entire sites "
                  "and condition on the specified decisions. Repeat ranges use available seed-7 arm substitutions.")
    output_rows = []
    for cohort, sites in (("development", development), ("assessment", assessment)):
        actions = ([predictions[row["site"]]["fix"] for row in sites] if cohort == "assessment"
                   else [select(row["score"], cutoff) for row in sites])
        result[cohort] = evaluate(sites, actions)
        loo = []
        majority = []
        for i, row in enumerate(sites):
            train = sites[:i] + sites[i + 1:]
            loo.append(select(row["score"], cut(train)))
            majority.append(sum(site["labels"]["joint_benefit"] for site in train) > len(train) / 2)
        truth = [row["labels"]["joint_benefit"] for row in sites]
        result[cohort]["secondary_internal_leave_one_site_out"] = dict(
            gate_confusion=confusion(loo, truth), majority_confusion=confusion(majority, truth),
            gate_policy=policy(sites, loo), majority_policy=policy(sites, majority),
        )
        for site, action, held_out, label_only in zip(sites, actions, loo, majority):
            output_rows.append(dict(cohort=cohort, site=site["site"], score=site["score"],
                                    fix=action, internal_loo_fix=held_out, internal_loo_majority_fix=label_only,
                                    **{metric + "_change_pct": pct(site["delta"][metric]) for metric in METRICS},
                                    **site["labels"]))
    write("gate_summary.json", result)
    with (args.output / "gate_sites.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output_rows[0])
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
