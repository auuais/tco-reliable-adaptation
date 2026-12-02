"""Summarize matched six-dataset outcomes and site-level coverage."""

import argparse
from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np

from run_tco_six120 import dataset_selectors, read_shard, read_study
from tco_final_ln_protocol import read, seal, sha
from tco_six120_protocol import METHODS, NUMBER_OF_DATASETS, PUBLIC, REGISTER, TUM, WINDOWS_PER_DATASET, require, shard_path


BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261202
CONTRASTS = (("PackedStorage10", "Full10"), ("AdaptiveStep8", "Full10"), ("AdaptiveStep8", "PackedStorage10"))
GEOMETRY = tuple(f"{camera}_{field}" for camera in ("supplied", "native")
                 for field in ("accuracy_mm", "completeness_mm"))
RESOURCE = ("supplied_scene_seconds", "supplied_cold_seconds", "scene_seconds", "cold_seconds",
            "supplied_peak_allocated", "supplied_peak_reserved", "peak_allocated", "peak_reserved", "occupied_seconds")
ATTEMPT = "attempt_occupied_seconds"


def measurements(row):
    values = {ATTEMPT: row["occupied_seconds"]} if row.get("occupied_seconds") else {}
    if row["status"] != "completed":
        return values
    values.update({key: row[key] for key in RESOURCE if key != "supplied_cold_seconds"})
    values["supplied_cold_seconds"] = row["cold_seconds"] - row["scene_seconds"] + row["supplied_scene_seconds"]
    if row.get("score_status") == "scored":
        values.update({f"{camera}_{field}": value for camera, observations in row["geometry"].items()
                       for field, value in observations.items() if f"{camera}_{field}" in GEOMETRY})
    return values


def index_windows(rows, dataset):
    windows = defaultdict(dict)
    for row in rows:
        slug = row["slug"]
        require(row["deployment"] not in windows[slug], f"Method repeated at window {slug}")
        windows[slug][row["deployment"]] = row
    require(len(windows) == WINDOWS_PER_DATASET and all(set(block) == set(METHODS) for block in windows.values()),
            "Deployment table differs from one complete scheduled block per registered window")
    first = [next(iter(block.values())) for block in windows.values()]
    require(dataset == TUM or len({str(row["site_group"]) for row in first}) == WINDOWS_PER_DATASET,
            f"Physical site repeats outside TUM: {dataset}")
    return windows


def pairs(sites, candidate, control, endpoint, common):
    candidates, controls, clusters = [], [], []
    for block in sites.values():
        values = {method: measurements(row) for method, row in block.items()}
        needed = METHODS if common else (candidate, control)
        if all(values[method].get(endpoint, 0) > 0 for method in needed):
            candidates.append(values[candidate][endpoint])
            controls.append(values[control][endpoint])
            row = block[candidate]
            clusters.append((str(row["site_group"]), row.get("recording", row["slug"])))
    return np.asarray(candidates), np.asarray(controls), clusters


def clustered(logs, clusters):
    sites = defaultdict(lambda: defaultdict(list))
    for value, (site, recording) in zip(logs, clusters, strict=True):
        sites[site][recording].append(value)
    return np.array([mean(mean(values) for values in recordings.values()) for recordings in sites.values()])


def ratio(groups, *, include_absolute):
    if not groups or any(not len(candidate) for candidate, _, _ in groups):
        return None
    draws = np.random.default_rng(BOOTSTRAP_SEED)
    log_ratios = [clustered(np.log(candidate) - np.log(control), clusters) for candidate, control, clusters in groups]
    site_bootstrap = [logs[draws.integers(len(logs), size=(BOOTSTRAP_DRAWS, len(logs)))].mean(1)
                      for logs in log_ratios]
    interval = np.exp(np.quantile(np.mean(site_bootstrap, axis=0), (.025, .95, .975))).tolist()
    out = dict(pairs=sum(len(candidate) for candidate, _, _ in groups), dataset_count=len(groups),
               physical_site_clusters=sum(map(len, log_ratios)),
               recording_clusters=sum(len(set(clusters)) for _, _, clusters in groups),
               ratio=float(np.exp(mean(logs.mean() for logs in log_ratios))),
               ci95=[interval[0], interval[2]], upper95_one_sided=interval[1])
    if include_absolute:
        (candidate, control, _), = groups
        out.update(candidate_median=float(np.median(candidate)), control_median=float(np.median(control)))
    return out


def observations(rows):
    result = {}
    for method in METHODS:
        scheduled = [row for row in rows if row["deployment"] == method]
        delivered = [row for row in scheduled if row["status"] == "completed"]
        scored = [row for row in delivered if row.get("score_status") == "scored"]
        timings = [row["occupied_seconds"] for row in scheduled if row.get("occupied_seconds") is not None]
        result[method] = dict(scheduled=len(scheduled), model_outcomes=dict(Counter(row["status"] for row in scheduled)),
                              score_outcomes=dict(Counter(row["score_status"] for row in scheduled)),
                              delivered=len(delivered), scored=len(scored), occupied_attempts=len(timings),
                              summed_occupied_seconds=sum(timings),
                              allocation_retries=sum(row["allocation_retries"] or 0 for row in delivered),
                              allocation_retry_runs=sum(bool(row["allocation_retries"]) for row in delivered),
                              allocator_oom_count_successes=sum(row["oom_count"] or 0 for row in delivered),
                              received_by_position={str(pos): sum(row["within_block_position"] == pos for row in delivered)
                                                    for pos in (1, 2, 3)})
        if method == "AdaptiveStep8":
            stop = [row for row in delivered if row["decision"]["stop_at_8"]]
            gate = [row["gate_timings"]["total_seconds"] for row in delivered]
            result[method].update(stopped_at_8=len(stop), ran_10=len(delivered) - len(stop),
                                  gate_unobserved=len(scheduled) - len(delivered),
                                  gate_reasons=dict(Counter(row["decision"]["reason"] for row in delivered)),
                                  median_gate_seconds=median(gate) if gate else None)
    return result


def delivery(sites, candidate, control):
    counts = Counter((block[candidate]["status"] == "completed", block[control]["status"] == "completed")
                     for block in sites.values())
    return dict(both=counts[True, True], candidate_only=counts[True, False], control_only=counts[False, True],
                neither=counts[False, False], planned_windows=len(sites))


def effects(datasets, *, equal_dataset):
    summary = {}
    for candidate, control in CONTRASTS:
        ratio_sets = {}
        for mode in ("pairwise", "all_three"):
            endpoints = {}
            for endpoint in (*GEOMETRY, *RESOURCE, ATTEMPT):
                groups = [pairs(sites, candidate, control, endpoint, common=mode == "all_three") for sites in datasets]
                endpoints[endpoint] = ratio(groups, include_absolute=not equal_dataset)
            ratio_sets[mode] = endpoints
        outcomes = [delivery(sites, candidate, control) for sites in datasets]
        summary[f"{candidate} vs {control}"] = dict(
            matched_delivery={key: sum(cohort[key] for cohort in outcomes) for key in outcomes[0]}, **ratio_sets)
    return summary


def summarize(partial):
    study = read_study()
    selectors = dataset_selectors(study)
    sites_by_dataset, datasets = [], {}
    incomplete = [] if len(selectors) == NUMBER_OF_DATASETS else ["One dataset pending user selection"]
    for dataset in selectors:
        file = PUBLIC / dataset / "rows.json"
        if not file.is_file():
            incomplete.append(dataset)
            continue
        shard = read_shard(dataset)
        output = read(file)
        require(output["study_sha256"] == sha(REGISTER) and output["dataset_manifest_sha256"] == sha(shard_path(dataset))
                and output["predictions_sha256"] == sha(file.with_name("predictions.json")),
                f"Output record is not linked to frozen predictions: {dataset}")
        sites = index_windows(output["rows"], dataset)
        sites_by_dataset.append(sites)
        first = [next(iter(block.values())) for block in sites.values()]
        counts = [count for row in first for count in row["valid_reference_points_per_view"]]
        fractions = [count / (row["raster"][0] * row["raster"][1]) for row in first
                     for count in row["valid_reference_points_per_view"]]
        grouped = defaultdict(Counter)
        for row in first:
            grouped[str(row["site_group"])][row.get("recording", row["slug"])] += 1
        datasets[dataset] = dict(site_count=len(grouped), window_count=len(sites),
                                 source_support_protocol=shard["gt_protocol"], windows_by_site_and_recording=grouped,
                                 scores_sha256=sha(file), rasters=[list(shape) for shape in sorted({tuple(row["raster"]) for row in first})],
                                 valid_per_view=dict(min_points=min(counts), median_points=median(counts),
                                                     max_points=max(counts), min_fraction=min(fractions),
                                                     median_fraction=median(fractions), max_fraction=max(fractions)),
                                 methods=observations(output["rows"]), comparisons=effects([sites], equal_dataset=False))
    require(partial or not incomplete, f"Datasets are unfinished: {', '.join(incomplete)}")
    intake = REGISTER.with_suffix("") / "arkitscenes_intake_amendment.json"
    exclusions = read(intake) if intake.is_file() else None
    return dict(study_sha256=sha(REGISTER), tum_amendment_sha256=study.get("tum_amendment_sha256"),
                arkitscenes_intake_amendment=exclusions, planned_datasets=NUMBER_OF_DATASETS, planned_window_count=120,
                planned_deployments=360, unavailable_datasets=incomplete, datasets=datasets,
                cross_dataset_comparisons=effects(sites_by_dataset, equal_dataset=True) if not incomplete else None)


def effect_cell(record, unit, include_absolute):
    if record is None:
        return "—"
    lo, hi = (100 * (bound - 1) for bound in record["ci95"])
    label = f'{100 * (record["ratio"] - 1):+.2f}% [{lo:+.2f}, {hi:+.2f}] (n={record["pairs"]})'
    if include_absolute:
        divisor = 2**20 if unit == "MiB" else 1
        label += f'; {record["control_median"] / divisor:.2f} → {record["candidate_median"] / divisor:.2f} {unit}'
    return label


def table_rows(comparisons, include_absolute):
    labels = {"supplied_accuracy_mm": ("Supplied accuracy", "mm"), "supplied_completeness_mm": ("Supplied completeness", "mm"),
              "native_accuracy_mm": ("Native accuracy", "mm"), "native_completeness_mm": ("Native completeness", "mm"),
              "supplied_scene_seconds": ("Warm supplied", "s"), "supplied_cold_seconds": ("Cold supplied", "s"),
              "scene_seconds": ("Warm native", "s"), "cold_seconds": ("Cold native", "s"),
              "supplied_peak_allocated": ("Peak allocated supplied", "MiB"),
              "supplied_peak_reserved": ("Peak reserved supplied", "MiB"), "peak_allocated": ("Peak allocated native", "MiB"),
              "peak_reserved": ("Peak reserved native", "MiB"), "occupied_seconds": ("Occupied, delivered", "s"),
              ATTEMPT: ("Occupied, all observed attempts", "s")}
    yield "| Endpoint | " + " | ".join(comparisons) + " |"
    yield "|---|---:|---:|---:|"
    for endpoint, (label, unit) in labels.items():
        cells = [effect_cell(comparison["pairwise"][endpoint], unit, include_absolute) for comparison in comparisons.values()]
        yield f"| {label} | " + " | ".join(cells) + " |"


def markdown(data):
    lines = ["# Six-dataset five-view TCO comparison", "",
             "The plan fixes 120 five-view windows across six datasets and three serial RTX 3080 deployments per window. "
             "Five datasets use 20 separate physical locations each. TUM RGB-D contributes 20 disjoint windows from shared "
             "environments. The study uses an 8.75 GiB allocator cap and one 210-second occupied opportunity per deployment, "
             "including a 30-second teardown reserve. Rental compute cost is $0.", "",
             "Accuracy and completeness are directed mean nearest-neighbor errors on each dataset's registered support, "
             "after the Phase 1 similarity fit and 0.1 m rigid ICP. Supplied-camera readouts use each method's final depth "
             "scale. Lower errors, time and memory are better. Paired effects are percent changes from geometric means of "
             "within-window ratios. TUM windows are averaged within recording and recordings within physical site. "
             "Brackets show descriptive 95% intervals from resampling physical sites with their recordings and windows intact. "
             "Dataset tables also give the "
             "control and candidate medians on the reported matched subset.", "",
             "Warm starts from a CPU-resident checkpoint and ends at exported geometry. Cold includes checkpoint load. "
             "Occupied includes Docker setup, model and diagnostic export and teardown. The adaptive timings include its live "
             "gate. Endpoints requiring predictions are conditional on delivery and scoring. All allocated cases appear in "
             "the coverage counts. All-three intersections and one-sided bounds are in `summary.json`.", ""]
    if data["arkitscenes_intake_amendment"]:
        amendment = data["arkitscenes_intake_amendment"]
        lines.extend(["## ARKitScenes intake amendment", "",
                      f'Blinded RGB intake review started before the first original model attempt ended. That attempt used '
                      f'{amendment["original_attempt_occupied_seconds"]:.1f} seconds and was archived separately. The '
                      'revised windows use the same 20 original sites. The original attempt lies outside the 360 '
                      'scheduled deployments and no original geometry was scored.', ""])
    if data["unavailable_datasets"]:
        lines.extend(["## Pending datasets", "", ", ".join(data["unavailable_datasets"]), ""])
    else:
        lines += ["## Equal-dataset paired estimates", "", *table_rows(data["cross_dataset_comparisons"], False), ""]
    for dataset, stats in data["datasets"].items():
        lines += [f"## {dataset}", "", stats["source_support_protocol"], "",
                  f'{stats["window_count"]} windows across {stats["site_count"]} physical site groups.', "",
                  f'Valid reference fraction per view ranges from {stats["valid_per_view"]["min_fraction"]:.1%} to '
                  f'{stats["valid_per_view"]["max_fraction"]:.1%}, with a median of '
                  f'{stats["valid_per_view"]["median_fraction"]:.1%}.', "",
                  "| Method | Scheduled | Delivered | Scored | Timeout | OOM | Method error | Infrastructure | Late | "
                  "Occupied min, observed attempts | Adaptive stopped at 8 / gate observed |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        if dataset == TUM:
            for site, recordings in stats["windows_by_site_and_recording"].items():
                details = ", ".join(f"{recording} ({count} windows)" for recording, count in recordings.items())
                lines.insert(-2, f"- {site} contains {details}.")
            lines.insert(-2, "")
        for method, counts in stats["methods"].items():
            o = counts["model_outcomes"]
            stop = f'{counts["stopped_at_8"]} / {counts["delivered"]}' if method == "AdaptiveStep8" else "—"
            values = [counts["scheduled"], counts["delivered"], counts["scored"],
                      *(o.get(key, 0) for key in ("timeout", "oom", "method_error", "infrastructure_error", "late")),
                      f'{counts["summed_occupied_seconds"] / 60:.1f}', stop]
            lines.append(f"| {method} | " + " | ".join(map(str, values)) + " |")
        lines += ["", *table_rows(stats["comparisons"], True), ""]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Show available datasets on stdout without sealing a final report")
    args = parser.parse_args()
    results = summarize(args.partial)
    narrative = markdown(results)
    if args.partial:
        print(narrative)
        return
    seal(PUBLIC / "summary.json", results)
    report = PUBLIC / "report.md"
    if report.is_file():
        require(report.read_text(encoding="utf-8") == narrative, "Sealed report differs")
    else:
        report.write_text(narrative, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
