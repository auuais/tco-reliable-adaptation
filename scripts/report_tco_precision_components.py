"""Collect and replay the four-site camera precision factorial evidence."""

import argparse
from collections import Counter
import csv
from itertools import product
import math
from pathlib import Path
from statistics import fmean

import report_tco_precision_fresh_sites as base
from report_tco_precision_fresh_sites import ROOT, digest, match, pct, read, require, write

STUDY = "tco_precision_components_v1"
PUBLIC = ROOT / "results" / STUDY
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
PRIOR = ROOT / "results" / "tco_precision_independent_scans_v1"
SCRATCH = Path("E:/ResearchData/TCO/runs") / STUDY
SITES = ("arkit__467306__47333923", "arkit__466849__47331651", "arkit__469021__45663149", "arkit__470811__47331988")
SEEDS = (7, 17, 42)
CONTROLS = ("stock", "stable")
HYBRIDS = ("target_only", "pose_only")
ARMS = (*CONTROLS, *HYBRIDS)
READOUTS = ("full_supplied_normalized", "native")
METRICS = base.METRICS
COMPONENT_FIELDS = ("component_boundaries_sha256", "component_boundaries", "pose_boundary_layout",
                    "lora_gradient_steps", "camera_gradient_scope", "camera_gradient_replay_wall_seconds",
                    "adam_displacement_capture_wall_seconds", "gradient_capture_wall_seconds")
EXPECTED = {(site, seed, arm) for site in SITES for arm in ARMS
            for seed in (SEEDS if arm in HYBRIDS else (7,))}


def collect(scratch):
    source = read(scratch / "input_provenance.json")
    registration = digest(MANIFEST)
    require(source["manifest_sha256"] == registration, "Preflight registration differs")
    runs = {}
    for directory in sorted((scratch / "fits").iterdir()):
        identifier = directory.name
        attempts = base.attempt_ledger(directory, registration)
        completed = [attempt for attempt in attempts if attempt["status"] == "completed"]
        require(len(completed) == 1, f"Expected one completed fit at {identifier}")
        fit = directory / completed[0]["attempt"]
        job = read(fit / "job.json")
        receipt = fit / "model" / "complete.json"
        model = read(receipt)
        require(all(model.get(field) == value for field, value in job.items()), f"Model/job mismatch at {identifier}")
        score_file = scratch / "scores" / f"{identifier}.json"
        raw = read(score_file)
        score_attempts = base.attempt_ledger(scratch / "scoring" / identifier, registration, score=True)
        accepted = [a for a in score_attempts if a["status"] == "completed"]
        require(len(accepted) == 1, f"Expected one accepted full score at {identifier}")
        archived_score = scratch / "scoring" / identifier / accepted[0]["attempt"] / "score.json"
        score_hash = digest(archived_score)
        require(score_hash == accepted[0]["receipt_sha256"] and read(archived_score) == raw,
                f"Archived and published score differ at {identifier}")
        spec = raw["spec"]
        require(spec == read(scratch / "scoring" / identifier / accepted[0]["attempt"] / "spec.json")
                and spec["job"] == job and spec["manifest_sha256"] == registration,
                f"Score specification mismatch at {identifier}")
        for asset, hash_key in (("component_boundaries.npz", "component_boundaries_sha256"),
                               ("pose_boundaries.npz", "pose_boundaries_sha256"),
                               ("lora_gradients.npz", "lora_gradients_sha256"),
                               ("prediction.npz", "predictions_sha256"), ("readouts.npz", "readouts_sha256")):
            require(digest(fit / "model" / asset) == model[hash_key], f"Saved model output differs at {identifier}/{asset}")
        fields = {key: model[key] for key in (*base.MODEL_FIELDS, *COMPONENT_FIELDS) if key in model}
        fields["first_pose_dtypes"] = model["pose_loss_calls"][0]
        runs[identifier] = dict(
            site=job["slug"], seed=job["seed"], arm=job["arm"], role=job["role"], job=job,
            attempts=attempts, score_attempts=score_attempts, model=fields, model_receipt_sha256=digest(receipt),
            score_sha256=score_hash, scores=raw["scores"], normalization=raw["normalization"],
            score_provenance=dict(spec={key: value for key, value in spec.items() if key not in ("job", "row")},
                                  row=spec["row"], prediction_sha256=raw["prediction_sha256"],
                                  frozen_prediction_sha256=raw["frozen_prediction_sha256"]),
        )
    return dict(study=STUDY, registration_sha256=registration, input_provenance=source, runs=runs)


def index(runs, role=None):
    result = {}
    for run in runs.values():
        if run["site"] in SITES and (role is None or run["role"] == role):
            key = (run["site"], run["seed"], run["arm"])
            require(key not in result, f"Duplicate fit {key}")
            result[key] = run
    return result


def prior_records():
    prior = read(PRIOR / "fits.json")
    historic = index(prior["runs"], "primary")
    verified = set()
    with (PRIOR / "paired_scores.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            site, seed, readout = row["site"], int(row["seed"]), row["readout"]
            if site not in SITES or readout not in READOUTS:
                continue
            for arm in CONTROLS:
                score = historic[site, seed, arm]["scores"][readout]
                for metric in METRICS:
                    require(math.isclose(score[metric], float(row[f"{arm}_{metric}"]), rel_tol=1e-10),
                            f"Historical JSON and CSV scores differ at {site}/{seed}/{arm}/{readout}/{metric}")
            verified.add((site, seed, readout))
    require(verified == set(product(SITES, SEEDS, READOUTS)), "Historical CSV controls are incomplete")
    return prior, historic, index(prior["runs"], "repeat"), index(prior["runs"], "frozen")


def validate(evidence, prior, historic, frozen, roster):
    require(evidence["study"] == STUDY and evidence["registration_sha256"] == digest(MANIFEST), "Registration differs")
    plan = read(MANIFEST)
    source = evidence["input_provenance"]
    require(all(digest(ROOT / path) == expected for path, expected in plan["archive_files"].items()),
            "Historical provenance differs from registration")
    require(source["manifest_sha256"] == evidence["registration_sha256"]
            and source["image"] == prior["model_image"] and source["checkpoint_sha256"] == prior["checkpoint_sha256"]
            and source["upstream"] == prior["upstream"] and source["rental_compute_usd"] == 0,
            "Runtime differs from archived fits")
    runs = index(evidence["runs"])
    require(set(runs) == EXPECTED and len(evidence["runs"]) == len(EXPECTED), "Current fit roster differs")
    for key, run in runs.items():
        site, seed, arm = key
        reference = historic[site, seed, "stock"]
        baseline = frozen[site, 7, "frozen"]
        row = roster[site]
        model = run["model"]
        require(run["role"] == ("repeat" if arm in CONTROLS else "primary"), f"Unexpected fit role at {key}")
        base.validate_job(run["job"]["id"], run, run["job"], row, plan)
        for field in ("input_sha256", "lora_initial_sha256", "view_schedule_sha256", "rank", "alpha",
                      "lora_lr", "completed_adam_updates", "cap_mib", "rental_compute_usd", "raster_shape"):
            require(model[field] == reference["model"][field], f"Model mismatch for {field} at {key}")
        require(all(model["model_input_array_sha256"][field] == reference["model"]["model_input_array_sha256"][field]
                    for field in base.INPUT_ARRAYS), f"Input arrays differ at {key}")
        require(0 < model["peak_allocated"] <= model["peak_reserved"] <= model["cap_mib"] * 2**20
                and model["lora_initial_sha256"] != model["lora_final_sha256"] and model["scene_seconds"] > 0,
                f"Model memory, update or timing differs at {key}")
        require(all(model["runtime"][field] == reference["model"]["runtime"][field] for field in ("gpu", "torch", "cuda")),
                f"Hardware or software differs at {key}")
        pose = model["first_pose_dtypes"]
        stock_consumer = arm in ("stock", "target_only")
        require(pose["live_pose_encoding"] == "bfloat16" and pose["autocast_in_pose"]["enabled"] == stock_consumer
                and pose["pose_arithmetic"]["gt_poses"] == ("bfloat16" if stock_consumer else "float32"),
                f"Pose consumer differs at {key}")
        stored_dtype = "float32" if arm == "stable" else "bfloat16"
        require(pose["stored_target_dtype"] == stored_dtype, f"Stored target dtype differs at {key}")
        boundary = model["component_boundaries"]
        require(boundary["stored_target"]["live_dtype"] == stored_dtype
                and boundary["first_adam_displacement"]["shape"] == [model["lora_gradient_steps"]["step_1"]["count"]],
                f"Boundary metadata differs at {key}")
        for ledger, sha in ((run["attempts"], run["model_receipt_sha256"]),
                            (run["score_attempts"], run["score_sha256"])):
            require(all(a["attempt"] == f"attempt_{i:03d}" for i, a in enumerate(ledger, 1))
                    and [a["receipt_sha256"] for a in ledger if a["status"] == "completed"] == [sha],
                    f"Attempt ledger differs at {key}")
        require(all(a["launch_commit"] == source["launch_commit"] and a["source_files"]
                    and all(source["source_files"].get(path) == sha for path, sha in a["source_files"].items())
                    for a in run["attempts"] if a["start_sha256"]), f"Launch pin differs at {key}")
        provenance = run["score_provenance"]
        spec = provenance["spec"]
        old_spec = reference["score_provenance"]
        require(provenance["row"] == row and provenance["prediction_sha256"] == model["predictions_sha256"]
                and provenance["frozen_prediction_sha256"] == baseline["model"]["predictions_sha256"]
                and spec["model_receipt_sha256"] == run["model_receipt_sha256"]
                and spec["frozen_receipt_sha256"] == baseline["model_receipt_sha256"]
                and spec["baseline_sha256"] == baseline["score_sha256"]
                and spec["manifest_sha256"] == evidence["registration_sha256"]
                and spec["score_source_files"] == prior["score_source_files"]
                and all(source["source_files"].get(path) == sha for path, sha in spec["score_source_files"].items())
                and all(spec[field] == old_spec[field] for field in ("image", "scorer_sha256", "metric_sha256")),
                f"Scorer provenance differs at {key}")
        norm = run["normalization"]
        require(norm["frozen_depth_to_rig_scale"] == baseline["normalization"]["frozen_depth_to_rig_scale"]
                and math.isfinite(norm["median_adapted_to_frozen_ratio"]) and norm["median_adapted_to_frozen_ratio"] > 0,
                f"Depth normalization differs at {key}")
        for readout in READOUTS:
            score = run["scores"][readout]
            base.valid_score(score)
            require(score["valid_points"] == sum(row["reference_pixels_per_frame"]), f"Reference support differs at {key}")
    return runs


def contrast(values):
    by_site = {site: base.average([values[site, seed] for seed in SEEDS]) for site in SITES}
    center = base.average(list(by_site.values()))
    return dict(pooled_pct=pct(center), pooled_log=center, by_site_pct={s: pct(v) for s, v in by_site.items()},
                by_pair=[dict(site=site, seed=seed, change_pct=pct(values[site, seed]))
                         for site in SITES for seed in SEEDS],
                leave_one_site_out_pct={s: pct(base.average([v for t, v in by_site.items() if t != s])) for s in SITES},
                descriptive_95_interval=base.confidence({"arkitscenes": list(by_site.values())}, center, False))


def sensitivity(candidate, baseline, substitute, arm):
    rows = []
    for choices in product((False, True), repeat=len(SITES)):
        switched = [site for site, selected in zip(SITES, choices, strict=True) if selected]
        values = [candidate[site, seed, arm][i] - (substitute if seed == 7 and site in switched else baseline)[site, seed][i]
                  for site in SITES for seed in SEEDS for i in range(len(METRICS))]
        rows.append(dict(substituted_sites=switched, change_pct=pct(tuple(fmean(values[i::len(METRICS)])
                                                                         for i in range(len(METRICS))))))
    bounds = [(min(xs), max(xs)) for xs in zip(*(r["change_pct"] for r in rows), strict=True)]
    n = len(SITES) * len(SEEDS)
    for i, (lo, hi) in enumerate(bounds):
        start = math.log1p(rows[0]["change_pct"][i] / 100)
        shifts = [(baseline[site, 7][i] - substitute[site, 7][i]) / n for site in SITES]
        analytic = pct([start + sum(min(0, value) for value in shifts), start + sum(max(0, value) for value in shifts)])
        require(all(math.isclose(a, b, abs_tol=1e-10) for a, b in zip((lo, hi), analytic, strict=True)),
                "Enumerated extrema differ from analytical seed-7 substitution bounds")
    return dict(cases=rows, bounds_pct=bounds,
                all_accuracy_improves=all(r["change_pct"][0] < 0 for r in rows))


def readout(runs, historic, repeats, name):
    def logs(run):
        return tuple(math.log(run["scores"][name][metric]) for metric in METRICS)

    observed = {key: logs(run) for key, run in runs.items()}
    old = {key: logs(run) for key, run in historic.items()}
    prior_repeat = {key: logs(run) for key, run in repeats.items()}
    levels = old | {key: value for key, value in observed.items() if key[2] in HYBRIDS}
    pairs = list(product(SITES, SEEDS))
    comparisons, controls = {}, {}
    for arm in ARMS:
        comparisons[arm] = {}
        for control in CONTROLS:
            if arm == control:
                continue
            def view(data):
                return {(s, seed): data[s, seed, control] for s, seed in pairs if (s, seed, control) in data}

            baseline = view(old)
            values = {(s, seed): tuple(a - b for a, b in zip(levels[s, seed, arm], baseline[s, seed], strict=True))
                      for s, seed in pairs}
            comparisons[arm][control] = dict(
                **contrast(values), current_seed7=sensitivity(levels, baseline, view(observed), arm),
                prior_seed7_repeat=sensitivity(levels, baseline, view(prior_repeat), arm),
            )
    for control in CONTROLS:
        controls[control] = {}
        for label, data in (("current", observed), ("prior_repeat", prior_repeat)):
            controls[control][label] = {
                site: pct(tuple(a - b for a, b in zip(data[site, 7, control], old[site, 7, control], strict=True)))
                for site in SITES
            }
    effects = dict(target=(-0.5, 0.5, 0.5, -0.5), pose=(-0.5, 0.5, -0.5, 0.5),
                   interaction=(1, 1, -1, -1))
    def factorial_values(data, weights):
        return {(site, seed): tuple(math.fsum(w * data[site, seed, arm][i] for w, arm in zip(weights, ARMS, strict=True))
                                     for i in range(len(METRICS))) for site, seed in pairs}

    factorial = {}
    for effect, weights in effects.items():
        result = contrast(factorial_values(levels, weights))
        for label, data in (("current", observed), ("prior_repeat", prior_repeat)):
            cases = []
            control_keys = [(site, 7, arm) for site in SITES for arm in CONTROLS]
            for active in product((False, True), repeat=len(control_keys)):
                swaps = [key for key, enabled in zip(control_keys, active, strict=True) if enabled]
                replaced = levels | {key: data[key] for key in swaps}
                values = factorial_values(replaced, weights)
                cases.append(pct(base.average(list(values.values()))))
            result[f"{label}_seed7_joint_substitution"] = dict(
                cases=len(cases), bounds_pct=[(min(xs), max(xs)) for xs in zip(*cases, strict=True)])
        factorial[effect] = result
    return dict(comparisons=comparisons, repeat_control_drift_pct=controls, factorial=factorial,
                absolute_geometric_mean_mm={arm: [math.exp(fmean(levels[s, seed, arm][i] for s, seed in pairs))
                                                 for i in range(len(METRICS))] for arm in ARMS})


def execution(runs):
    by_arm = {}
    details = []
    for key, run in sorted(runs.items()):
        site, seed, arm = key
        model = run["model"]
        details.append(dict(site=site, seed=seed, arm=arm, scene_seconds=model["scene_seconds"],
                            peak_allocated_bytes=model["peak_allocated"], peak_reserved_bytes=model["peak_reserved"],
                            allocator_retries=model["allocation_retries"], oom_count=model["oom_count"],
                            first_attempt_started_at_utc=run["attempts"][0]["started_at_utc"],
                            camera_gradient_replay_seconds=model["camera_gradient_replay_wall_seconds"],
                            first_adam_displacement_capture_seconds=model["adam_displacement_capture_wall_seconds"],
                            total_gradient_capture_seconds=model["gradient_capture_wall_seconds"],
                            occupied_fit_seconds=sum(a["occupied_seconds"] for a in run["attempts"]),
                            occupied_score_seconds=sum(a["occupied_seconds"] for a in run["score_attempts"]),
                            fit_statuses=[a["status"] for a in run["attempts"]],
                            score_statuses=[a["status"] for a in run["score_attempts"]]))
    for arm in ARMS:
        rows = [r for r in details if r["arm"] == arm]
        by_arm[arm] = dict(fits=len(rows), mean_scene_seconds=fmean(r["scene_seconds"] for r in rows),
                           occupied_fit_seconds=sum(r["occupied_fit_seconds"] for r in rows),
                           occupied_score_seconds=sum(r["occupied_score_seconds"] for r in rows),
                           max_peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),
                           max_peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in rows),
                           fit_statuses=Counter(s for r in rows for s in r["fit_statuses"]),
                           score_statuses=Counter(s for r in rows for s in r["score_statuses"]))
    return dict(by_arm=by_arm, by_fit=details, runpod_usd=0)


def diagnosis(primary, arm):
    comparison = primary["comparisons"][arm]["stock"]
    sites = comparison["by_site_pct"]
    seed_acc = {r["seed"]: r["change_pct"][0] for r in comparison["by_pair"] if r["site"] == SITES[2]}
    stable_loss = primary["comparisons"]["stable"]["stock"]["by_site_pct"][SITES[1]][0]
    return dict(retains_467306_accuracy_win=sites[SITES[0]][0] < 0,
                recovers_466849_accuracy=sites[SITES[1]][0] < 0,
                reduces_466849_full_fix_accuracy_regression=sites[SITES[1]][0] < stable_loss,
                seed_469021_accuracy_pct=seed_acc,
                seed_469021_reversal=min(seed_acc.values()) < 0 < max(seed_acc.values()),
                completeness_470811_pct=sites[SITES[3]][1])


def summarize(evidence):
    prior, historic, repeats, frozen = prior_records()
    packets = read(PRIOR / "fresh_packets.json")
    roster = {row["slug"]: row for row in packets["rooms"] if row["slug"] in SITES}
    runs = validate(evidence, prior, historic, frozen, roster)
    results = {name: readout(runs, historic, repeats, name) for name in READOUTS}
    primary = results[READOUTS[0]]
    decision = {}
    for arm in HYBRIDS:
        effect = primary["comparisons"][arm]["stock"]
        accuracy, completeness = effect["pooled_pct"]
        decision[arm] = dict(passes=accuracy < 0 and completeness <= 5 and effect["current_seed7"]["all_accuracy_improves"],
                             accuracy_pct=accuracy, completeness_pct=completeness,
                             practical_target_met=accuracy <= -5 and completeness <= 5,
                             worst_current_stock_substitution_completeness_pct=effect["current_seed7"]["bounds_pct"][1][1],
                             all_current_stock_substitutions_improve_accuracy=effect["current_seed7"]["all_accuracy_improves"],
                             diagnostics=diagnosis(primary, arm))
    eligible = [arm for arm in HYBRIDS if decision[arm]["passes"]]
    selected = min(eligible, key=lambda arm: (decision[arm]["accuracy_pct"], decision[arm]["completeness_pct"])) if eligible else None
    return dict(study=STUDY, site_order=SITES, seed_order=SEEDS, metric_order=METRICS, primary_readout=READOUTS[0],
                readouts=results, decision=dict(arms=decision, selected=selected), execution=execution(runs),
                provenance=dict(registration_sha256=digest(MANIFEST), historical_fits_sha256=digest(PRIOR / "fits.json"),
                                historical_packets_sha256=digest(PRIOR / "fresh_packets.json")))


def export_pairs(summary, file):
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(("readout", "candidate", "control", "site", "seed", "accuracy_change_pct", "completeness_change_pct"))
    for readout_name, result in summary["readouts"].items():
        for arm, comparisons in result["comparisons"].items():
            for control, contrast_result in comparisons.items():
                for row in contrast_result["by_pair"]:
                    writer.writerow((readout_name, arm, control, row["site"], row["seed"], *row["change_pct"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "check"))
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    args = parser.parse_args()
    paths = {key: args.public / name for key, name in dict(fits="fits.json", summary="geometry_summary.json",
                                                          csv="paired_scores.csv").items()}
    evidence = collect(args.scratch) if args.action == "collect" else read(paths["fits"])
    summary = summarize(evidence)
    if args.action == "collect":
        write(paths["fits"], evidence)
        write(paths["summary"], summary)
        with paths["csv"].open("w", newline="", encoding="utf-8") as file:
            export_pairs(summary, file)
    else:
        from io import StringIO
        match(read(paths["summary"]), json_roundtrip(summary), "factorial readout")
        expected = StringIO()
        export_pairs(summary, expected)
        expected.seek(0)
        with paths["csv"].open(newline="", encoding="utf-8") as file:
            check_pairs(csv.reader(expected), csv.reader(file))
    print(f"Verified {len(evidence['runs'])} fits. Selected arm: {summary['decision']['selected']}")


def check_pairs(expected, actual):
    require(next(expected) == next(actual, None), "Paired CSV header differs")
    for line, (left, right) in enumerate(zip(expected, actual, strict=True), start=2):
        require(len(left) == len(right) and left[:-len(METRICS)] == right[:-len(METRICS)],
                f"Paired CSV row identity differs at line {line}")
        require(all(math.isclose(float(a), float(b), rel_tol=2e-12, abs_tol=2e-12)
                    for a, b in zip(left[-len(METRICS):], right[-len(METRICS):], strict=True)),
                f"Paired CSV numeric value differs at line {line}")


def json_roundtrip(value):
    import json
    return json.loads(json.dumps(value, allow_nan=False))


if __name__ == "__main__":
    main()
