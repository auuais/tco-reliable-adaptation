"""Release or replay the paired reconstruction comparison using standard-library Python."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import fmean, median


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_coordinate_invariance_v1"
PUBLIC = ROOT / "results" / STUDY
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
PLAN = ROOT / "docs/TCO_COORDINATE_INVARIANCE.md"
PRIOR = ROOT / "results/tco_cross_view_depth_policy_v1"
METRICS = ("accuracy_mm", "completeness_mm")
READOUTS = ("native", "full_supplied_normalized")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def design(manifest):
    for site, seed, origin, arm in product(manifest["model_sites"], manifest["seeds"],
                                            ("original", "plus1"), ("stock", "stable")):
        base = f"{site}_{seed}_{origin}_{arm}"
        yield base, (site, seed, origin, arm, False)
        if seed == 7 and origin == "original":
            yield base + "_repeat", (site, seed, origin, arm, True)


def metric_pair(value):
    result = [float(value[k]) for k in METRICS]
    require(all(math.isfinite(x) and x > 0 for x in result), "Invalid distance error")
    return result


def score_row(path):
    raw = read(path)
    values = raw["scores"]
    return {key: None if v is None else {metric: v[metric] for metric in (*METRICS, "valid_points", "align_scale")}
            for key, v in values.items()}, raw["spec"]


def collect(scratch, manifest, interim=False):
    roster = {r["slug"]: r for r in read(ROOT / manifest["source_packets"])["rooms"]}
    release = dict(study=STUDY, input_provenance=read(scratch / "input_provenance.json"),
                   plan_sha256=digest(PLAN), registration_sha256=digest(MANIFEST),
                   frozen={}, runs={}, metric_order=METRICS)
    for site in manifest["model_sites"]:
        frozen_path = scratch / "scores" / f"{site}_frozen.json"
        frozen, spec = score_row(frozen_path)
        source = PRIOR / "cells" / f"{site}.json"
        require(digest(source) == spec["published_frozen_score_sha256"], f"Frozen archive {site}")
        release["frozen"][site] = dict(score_file_sha256=digest(frozen_path), scores=frozen,
                                       original_cell_sha256=digest(source))
    for name, (site, seed, origin, arm, repeat) in design(manifest):
        row = dict(site=site, seed=seed, origin=origin, arm=arm, repeat=repeat, attempts=[])
        release["runs"][name] = row
        for attempt in sorted((scratch / "fits" / name).glob("attempt_*")):
            if interim and not (attempt / "terminal.json").is_file():
                continue
            term = read(attempt / "terminal.json")
            scores_path = scratch / "scores" / f"{name}.json"
            if interim and term["status"] == "completed" and not scores_path.is_file():
                continue
            start = read(attempt / "start.json") if (attempt / "start.json").is_file() else {}
            require(start.get("manifest_sha256", release["registration_sha256"]) == release["registration_sha256"], name)
            step_rows = []
            log = attempt / "docker.log"
            if log.is_file():
                step_rows = re.findall(r"^\s*(\d+)\s*\|", log.read_text(encoding="utf-8", errors="replace"), re.M)
                require(digest(log) == term["log_sha256"], name + " log digest")
            row["attempts"].append(dict(attempt=attempt.name, status=term["status"],
                occupied_seconds=term.get("occupied_seconds"), timeout_seconds=start.get("timeout_seconds"),
                last_printed_step=max(map(int, step_rows), default=None), started_at_utc=start.get("started_at_utc"),
                last_confirmed_adam=term.get("adam_progress"),
                earlier_deadline_crossings=[read(p) for p in sorted(attempt.glob("elapsed_*s.json"))],
                finished_at_utc=term["finished_at_utc"], model_source_sha256=start.get("source_sha256"),
                source_files=start.get("source_files"), retry_reason=start.get("retry_reason"),
                log_sha256=term.get("log_sha256"), terminal_sha256=digest(attempt / "terminal.json")))
            if term["status"] != "completed":
                continue
            require("scores" not in row, f"Duplicate accepted execution {name}")
            model_path = attempt / "model/complete.json"
            model = read(model_path)
            scores, spec = score_row(scores_path)
            require(digest(model_path) == term["receipt_sha256"] == spec["model_receipt_sha256"], name)
            require(digest(attempt / "job.json") == start["job_sha256"], name)
            require(spec["job"] == read(attempt / "job.json"), name)
            require(all(model[k] == v for k, v in spec["job"].items()), name)
            require(spec["baseline_sha256"] == release["frozen"][site]["score_file_sha256"], name)
            require(model["input_sha256"] == roster[site]["input_sha256"] and
                    spec["row"]["reference_file_sha256"] == roster[site]["reference_file_sha256"], name)
            model_fields = ("predictions_sha256", "lora_initial_sha256", "lora_final_sha256", "view_schedule_sha256",
                            "completed_adam_updates", "lora_gradients_sha256", "lora_gradient_steps", "pose_boundaries_sha256",
                            "model_input_array_sha256", "fp64_relative_pose_max_translation_difference_m",
                            "scene_seconds", "peak_allocated", "peak_reserved", "cap_mib", "allocation_retries",
                            "oom_count", "runtime", "rental_compute_usd", "rank", "alpha", "lora_lr")
            row.update(scores=scores, scores_sha256=digest(scores_path), receipt_sha256=digest(model_path),
                       normalization=read(scores_path)["normalization"],
                       scorer_sha256=spec["scorer_sha256"], metric_sha256=spec["metric_sha256"],
                       first_losses=model["losses"][0], final_losses=model["losses"][-1],
                       first_pose_dtypes=model["pose_loss_calls"][0], **{k: model[k] for k in model_fields})
        require(interim or row["attempts"], f"No attempted fit for {name}")
    return release


def percent(log_values):
    return [round(100 * math.expm1(fmean(dimension)), 6) for dimension in zip(*log_values, strict=True)]


def log_change(candidate, reference):
    return [math.log(c / r) for c, r in zip(metric_pair(candidate), metric_pair(reference), strict=True)]


def comparison(cases):
    require(bool(cases), "No matched cases")
    deltas = [case[2] for case in cases]
    site_logs = {}
    for site in dict.fromkeys(case[0] for case in cases):
        selected = [delta for slug, _, delta in cases if slug == site]
        site_logs[site] = [fmean(column) for column in zip(*selected, strict=True)]
    return dict(
        matched=len(cases), site_geomean_pct={s: percent([v]) for s, v in site_logs.items()},
        equal_site_geomean_pct=percent(list(site_logs.values())),
        both_better=sum(max(d) < 0 for d in deltas), either_above_5pct=sum(max(d) > math.log(1.05) for d in deltas),
        median_absolute_change_factor_pct=[round(100 * math.expm1(median(abs(x) for x in dimension)), 6)
                                          for dimension in zip(*deltas, strict=True)],
        largest_error_increase_pct=[round(100 * math.expm1(max(dimension)), 6)
                                    for dimension in zip(*deltas, strict=True)],
        by_case=[dict(site=site, seed=seed, pct=percent([delta])) for site, seed, delta in cases],
    )


def repeat_sensitivity(lookup, sites, seeds, readout):
    """Range of the registered effect when either seed-7 execution represents each arm."""
    limits = []
    for site in sites:
        fixed = []
        for seed in seeds:
            stable = lookup.get((site, seed, "original", "stable", False))
            stock = lookup.get((site, seed, "original", "stock", False))
            if not stable or not stock or not stable["scores"][readout] or not stock["scores"][readout]:
                return None
            if seed != 7:
                fixed.append(log_change(stable["scores"][readout], stock["scores"][readout]))
        alternatives = []
        for stable_repeat, stock_repeat in product((False, True), repeat=2):
            stable = lookup.get((site, 7, "original", "stable", stable_repeat))
            stock = lookup.get((site, 7, "original", "stock", stock_repeat))
            if not stable or not stock or not stable["scores"][readout] or not stock["scores"][readout]:
                return None
            change = log_change(stable["scores"][readout], stock["scores"][readout])
            alternatives.append([fmean(x) for x in zip(*fixed, change, strict=True)])
        limits.append([[f(x) for x in zip(*alternatives, strict=True)] for f in (min, max)])
    return dict(possible_seed7_selections=4 ** len(sites),
                minimum_geomean_pct=percent([bound[0] for bound in limits]),
                maximum_geomean_pct=percent([bound[1] for bound in limits]))


def analyze(release, manifest):
    require(release["registration_sha256"] == digest(MANIFEST) and release["plan_sha256"] == digest(PLAN),
            "Registration differs")
    require(digest(ROOT / manifest["source_packets"]) == manifest["source_packets_sha256"], "Roster differs")
    runs = release["runs"]
    sites, seeds = manifest["model_sites"], manifest["seeds"]
    lookup = {}
    require(set(runs) == {identifier for identifier, _ in design(manifest)}, "Fit identities differ")
    for identifier, key in design(manifest):
        row = runs[identifier]
        require(tuple(row[n] for n in ("site", "seed", "origin", "arm", "repeat")) == key, identifier)
        require(sum(a["status"] == "completed" for a in row["attempts"]) == int("scores" in row), identifier)
        if "scores" not in row:
            continue
        require(set(READOUTS).issubset(row["scores"]), identifier)
        require(row["lora_initial_sha256"] != row["lora_final_sha256"] and row["completed_adam_updates"] == 10,
                identifier)
        require(row["rental_compute_usd"] == 0 and row["runtime"]["gpu"] == manifest["gpu"] and
                row["cap_mib"] == 8960 and row["peak_allocated"] <= row["peak_reserved"] <= 8960 * 2**20,
                identifier)
        require(row["runtime"]["torch"] == "2.7.1+cu128" and row["runtime"]["cuda"] == "12.8", identifier)
        is_stock = key[3] == "stock"
        pose = row["first_pose_dtypes"]
        require(pose["live_pose_encoding"] == "bfloat16" and pose["autocast_in_pose"]["enabled"] == is_stock and
                pose["pose_arithmetic"]["gt_poses"] == ("bfloat16" if is_stock else "float32"), identifier)
        require(row["rank"] == 4 and row["alpha"] == 16 and row["lora_lr"] == 0.0003, identifier)
        require(row["fp64_relative_pose_max_translation_difference_m"] <= 1e-10, identifier)
        require(row["scores"]["native"] is not None, identifier)
        for value in row["scores"].values():
            if value is not None:
                metric_pair(value)
        lookup[key] = row
    for site in sites:
        entry = release["frozen"][site]
        source = PRIOR / "cells" / f"{site}.json"
        require(digest(source) == entry["original_cell_sha256"], site)
        prior_scores = read(source)["candidates"]
        for frozen_name, candidate in (("native", "FrozenNative"), ("full_supplied_normalized", "FrozenSupplied")):
            # Frozen scores use the same original cameras and have a unit depth normalisation.
            v = entry["scores"].get(frozen_name, entry["scores"].get("full_supplied", None))
            require(v is not None and v["valid_points"] == prior_scores[candidate]["valid_points"] and
                    max(abs(v[k] - prior_scores[candidate][k]) for k in METRICS) <= 1e-4, site)
        for seed in seeds:
            group = [row for (s, sd, _, _, _), row in lookup.items() if s == site and sd == seed]
            for field in ("lora_initial_sha256", "view_schedule_sha256"):
                require(len({r[field] for r in group}) <= 1, f"Unmatched {field} for {site}, seed {seed}")
        all_site = [r for (s, *_), r in lookup.items() if s == site]
        for field in ("rgb", "intrinsics", "original_w2c"):
            require(len({r["model_input_array_sha256"][field] for r in all_site}) <= 1, f"{site} {field}")
        for frame in ("original", "plus1"):
            same_frame = [r for r in all_site if r["origin"] == frame]
            for field in ("transformed_w2c_fp64", "model_w2c", "relative_c2w_fp64"):
                require(len({r["model_input_array_sha256"][field] for r in same_frame}) <= 1, f"{site} {field}")
    attempts = [a for r in runs.values() for a in r["attempts"]]
    summary = dict(metric_order=list(METRICS), registered=len(runs), completed=len(lookup),
                   first_attempt_by_status=dict(Counter(r["attempts"][0]["status"] for r in runs.values()
                                                        if r["attempts"])),
                   attempts_by_status=dict(Counter(a["status"] for a in attempts)), results={})
    for readout in READOUTS:
        def assemble(candidate, ref, selected_seeds=seeds):
            pairs = []
            for site, seed in product(sites, selected_seeds):
                left = lookup.get((site, seed, *candidate))
                right = lookup.get((site, seed, *ref)) if ref is not None else release["frozen"][site]
                if left is not None and right is not None and left["scores"][readout] is not None:
                    b = right["scores"].get(readout)
                    if b is None:
                        continue
                    require(left["scores"][readout]["valid_points"] == b["valid_points"], "Reference support changed")
                    pairs.append((site, seed, log_change(left["scores"][readout], b)))
            return comparison(pairs) if pairs else None
        checks = {}
        for origin in ("original", "plus1"):
            checks[f"stable_vs_stock_{origin}"] = assemble((origin, "stable", False), (origin, "stock", False))
        for arm in ("stock", "stable"):
            checks[f"shift_vs_original_{arm}"] = assemble(("plus1", arm, False), ("original", arm, False))
            checks[f"repeat_vs_primary_{arm}"] = assemble(
                ("original", arm, True), ("original", arm, False), [7])
            checks[f"{arm}_vs_frozen_original"] = assemble(("original", arm, False), None)
        checks["stable_vs_stock_independent_repeats_seed7"] = assemble(
            ("original", "stable", True), ("original", "stock", True), [7])
        checks["seed7_repeat_substitution_range"] = repeat_sensitivity(lookup, sites, seeds, readout)
        nominal = checks["stable_vs_stock_original"]
        if nominal and nominal["matched"] == len(sites) * len(seeds):
            logs = {site: [log_change(lookup[site, seed, "original", "stable", False]["scores"][readout],
                                      lookup[site, seed, "original", "stock", False]["scores"][readout])
                           for seed in seeds] for site in sites}
            nominal["leave_one_site_out_geomean_pct"] = {
                site: percent([v for other, group in logs.items() if other != site for v in group])
                for site in sites}
        summary["results"][readout] = checks
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "check"))
    parser.add_argument("--scratch", type=Path, default=Path("E:/ResearchData/TCO/runs") / STUDY)
    args = parser.parse_args()
    manifest = read(MANIFEST)
    evidence, summary = PUBLIC / "fits.json", PUBLIC / "geometry_summary.json"
    if args.action == "collect":
        release = collect(args.scratch, manifest)
        scores = analyze(release, manifest)
        write(evidence, release)
        write(summary, scores)
    else:
        scores = analyze(read(evidence), manifest)
        require(scores == read(summary), "Released geometry comparisons differ")
    print(f"{scores['completed']} scored fits of {scores['registered']} registered")


if __name__ == "__main__":
    main()
