"""Report matched PackedStorage40 versus NativeTCO40 on the frozen six120 roster."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from tco_final_ln_protocol import read, seal, sha


STUDY = "tco_six120_forty_v1"
ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("argoverse2", "arkitscenes", "kitti", "scenenn", "sun3d", "tum_rgbd")
NATIVE, PACKED = METHODS = ("NativeTCO40", "PackedStorage40")
GEOMETRY = tuple(f"{camera}_{metric}_mm" for camera in ("supplied", "native")
                 for metric in ("accuracy", "completeness"))
LABELS = dict(zip(GEOMETRY, ("Supplied accuracy", "Supplied completeness", "Native accuracy", "Native completeness")))
LABELS.update(supplied_scene_seconds="Warm supplied", scene_seconds="Warm native",
              supplied_peak_allocated="Peak allocated supplied", supplied_peak_reserved="Peak reserved supplied",
              peak_allocated="Peak allocated native", peak_reserved="Peak reserved native",
              occupied_seconds="Occupied, completed pairs")
RESOURCE = tuple(key for key in LABELS if key not in GEOMETRY)
BOOTSTRAP_SEED = 20261202
BOOTSTRAP_DRAWS = 10_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(schedule, dataset, rows, *, ordinals, seed):
    plan = {(window["slug"], method): (window, position) for window, order in schedule
            for position, method in enumerate(order, 1)}
    blocks = defaultdict(dict)
    observed = []
    for row in rows:
        slug, method = key = row["slug"], row["deployment"]
        require(key in plan and method not in blocks[slug], f"Foreign or duplicate attempt {dataset}/{key}")
        window, position = plan[key]
        require(row["dataset"] == dataset and row["within_block_position"] == position
                and row["window_ordinal"] == ordinals[slug] and row["seed"] == seed,
                f"Wrong attempt position or dataset {dataset}/{key}")
        for field in ("site_group", "recording", "input_sha256", "reference_sha256", "input_file_sha256",
                      "reference_file_sha256", "frames", "raster", "valid_reference_points_per_view"):
            require(window.get(field) == row.get(field), f"Wrong {field} for {dataset}/{key}")
        if row["status"] == "completed":
            require(row["completed_adam_updates"] == row["readout_update"] == 40,
                    f"Wrong optimizer horizon {dataset}/{key}")
        require(row["status"] == "completed" or row.get("score_status") != "scored", f"Invalid score {dataset}/{key}")
        blocks[slug][method] = row
        observed.append(key)
    observed_keys = set(observed)
    require(observed == [key for key in plan if key in observed_keys], f"Rows reordered for {dataset}")
    for slug, block in blocks.items():
        if all(block.get(method, {}).get("status") == "completed" for method in METHODS):
            require(block[NATIVE]["view_permutations"] == block[PACKED]["view_permutations"],
                    f"Optimizer permutations differ {dataset}/{slug}")
    return blocks


def pair(block, state):
    return all(block.get(method, {}).get(state) == {"status": "completed", "score_status": "scored"}[state]
               for method in METHODS)


def account(schedule, blocks):
    records = {}
    for method in METHODS:
        rows = [blocks.get(window["slug"], {}).get(method) for window, order in schedule if method in order]
        actual = [row for row in rows if row is not None and row["status"] not in ("pending", "running", "not_started")]
        occupied = [row["occupied_seconds"] for row in actual if row.get("occupied_seconds") is not None]
        require(all(np.isfinite(value) and value >= 0 for value in occupied), "Invalid occupied seconds")
        records[method] = dict(scheduled=len(rows), pending=len(rows) - len(actual),
                               model_outcomes=dict(Counter(row["status"] for row in actual)),
                               score_outcomes=dict(Counter(row.get("score_status", "pending") for row in actual)),
                               observed_occupied_attempts=len(occupied), summed_occupied_seconds=sum(occupied),
                               failed_attempt_occupied_seconds=sum(row.get("occupied_seconds") or 0 for row in actual
                                                                   if row["status"] != "completed"))
    return records


def total_attempts(datasets):
    totals = {}
    for method in METHODS:
        attempts = [group[f"{phase}_attempts"][method] for group in datasets.values() for phase in ("first", "retry")]
        quantity_keys = ("scheduled", "pending", "observed_occupied_attempts", "summed_occupied_seconds",
                         "failed_attempt_occupied_seconds")
        totals[method] = {key: sum(record[key] for record in attempts) for key in quantity_keys}
        for key in ("model_outcomes", "score_outcomes"):
            counts = Counter()
            for record in attempts:
                counts.update(record[key])
            totals[method][key] = dict(counts)
    return totals


def window_counts(schedule, blocks):
    completed = Counter(tuple(method for method in METHODS if blocks.get(window["slug"], {}).get(method, {})
                              .get("status") == "completed") for window, _ in schedule)
    return dict(windows=len(schedule), both_completed=completed[METHODS], native_only=completed[(NATIVE,)],
                packed_only=completed[(PACKED,)], neither_completed=completed[()],
                both_scored=sum(pair(blocks.get(window["slug"], {}), "score_status") for window, _ in schedule))


def values(blocks, endpoint):
    records = []
    for slug, block in sorted(blocks.items()):
        if endpoint in GEOMETRY:
            if not pair(block, "score_status"):
                continue
            camera, metric = endpoint.split("_", 1)
            native, packed = (block[method]["geometry"][camera][metric] for method in METHODS)
        else:
            if not pair(block, "status"):
                continue
            native, packed = (block[method][endpoint] for method in METHODS)
        require(all(np.isfinite(value) and value > 0 for value in (native, packed)), f"Invalid {endpoint} at {slug}")
        row = block[NATIVE]
        records.append((slug, str(row["site_group"]), row.get("recording") or slug, native, packed))
    return records


def site_values(records, transform):
    sites = defaultdict(lambda: defaultdict(list))
    for _, site, recording, native, packed in records:
        sites[site][recording].append(transform(native, packed))
    return np.array([mean(mean(group) for group in recordings.values()) for recordings in sites.values()])


def effect(groups, *, detailed, geometry):
    if any(not group for group in groups):
        return None
    logs = [site_values(group, lambda a, b: np.log(b) - np.log(a)) for group in groups]
    change = lambda log: 100 * np.expm1(log)
    result = dict(pairs=sum(map(len, groups)), physical_sites=sum(map(len, logs)), datasets=len(groups),
                  recordings=sum(len({(site, rec) for _, site, rec, _, _ in group}) for group in groups),
                  paired_geometric_percent=float(change(mean(log.mean() for log in logs))),
                  ci95_percent=None, upper95_percent=None)
    if all(len(log) >= 2 for log in logs):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        replicates = [log[rng.integers(len(log), size=(BOOTSTRAP_DRAWS, len(log)))].mean(axis=1) for log in logs]
        lower, upper_one_sided, upper = change(np.quantile(np.mean(replicates, axis=0), (.025, .95, .975)))
        result.update(ci95_percent=[float(lower), float(upper)], upper95_percent=float(upper_one_sided))
    if geometry:
        upper = result["upper95_percent"]
        result.update(upper95_at_or_below_five_percent=upper <= 5 if upper is not None else None,
                      windows_over_five_percent=sum(packed / native > 1.05 for group in groups
                                                    for _, _, _, native, packed in group),
                      native_mean=mean(site_values(group, lambda a, b: a).mean() for group in groups),
                      packed_mean=mean(site_values(group, lambda a, b: b).mean() for group in groups))
    if detailed:
        group, = groups
        result.update(native_median=median(row[3] for row in group), packed_median=median(row[4] for row in group))
        if geometry:
            def outlier(row):
                slug, _, _, native, packed = row
                return dict(window=slug, native_mm=native, packed_mm=packed, delta_mm=packed - native,
                            paired_percent=100 * (packed / native - 1))
            result.update(largest_packed_regression=outlier(max(group, key=lambda row: row[4] / row[3])),
                          largest_packed_improvement=outlier(min(group, key=lambda row: row[4] / row[3])))
    return result


def read_rows(path, study_sha, dataset, pass_name, scoped):
    predictions_file = path.with_name("predictions.json")
    if not predictions_file.is_file():
        require(not path.is_file(), f"Missing prediction seal for {dataset}/{pass_name}")
        return [], None
    predictions = read(predictions_file)
    require(predictions["study_sha256"] == study_sha and predictions["dataset"] == dataset
            and predictions["dataset_manifest_sha256"] == sha(scoped),
            f"Wrong prediction seal for {dataset}/{pass_name}")
    record = predictions
    if path.is_file():
        record = read(path)
        require(record["study_sha256"] == study_sha and record["dataset"] == dataset
                and record["dataset_manifest_sha256"] == predictions["dataset_manifest_sha256"]
                and record["predictions_sha256"] == sha(predictions_file), f"Wrong score seal for {dataset}/{pass_name}")
        for scored, predicted in zip(record["rows"], predictions["rows"], strict=True):
            require(all(scored[key] == value for key, value in predicted.items()),
                    f"Score release changed prediction row {predicted['id']}")
    for row in record["rows"]:
        require(row["pass_name"] == pass_name and row["id"] ==
                f"six120forty_{dataset}_{row['slug']}_{row['deployment']}_{pass_name}",
                f"Wrong attempt identity {row['id']}")
    return record["rows"], sha(path) if path.is_file() else None


def cohort_values(blocks):
    measures = {endpoint: values(blocks, endpoint) for endpoint in (*GEOMETRY, *RESOURCE)}
    no_retries = {slug: block for slug, block in blocks.items() if pair(block, "status")
                  and all(block[method].get("allocation_retries") == 0 for method in METHODS)}
    for endpoint in ("supplied_scene_seconds", "scene_seconds"):
        measures[f"{endpoint}_zero_retries"] = values(no_retries, endpoint)
    return measures


def calculate(groups, *, detailed):
    return {endpoint: effect([group[endpoint] for group in groups], detailed=detailed, geometry=endpoint in GEOMETRY)
            for endpoint in groups[0]}


def load_study(manifest_path, results, *, partial):
    manifest = read(manifest_path)
    study_sha = sha(manifest_path)
    require(set(manifest["groups"]) == set(DATASETS), "Expected all six registered datasets")
    eligibility_path = results / "retry" / "eligibility.json"
    eligibility = read(eligibility_path) if eligibility_path.is_file() else None
    if eligibility is not None:
        require(eligibility["study_sha256"] == study_sha and set(eligibility["groups"]) == set(DATASETS),
                "Wrong retry eligibility seal")
    datasets = {}
    for dataset in DATASETS:
        group = manifest["groups"][dataset]
        schedule = group["schedule"]
        require(len(schedule) == len({window["slug"] for window, _ in schedule}) == 20
                and all(len(order) == 2 and set(order) == set(METHODS) for _, order in schedule),
                f"Wrong first schedule for {dataset}")
        require(dataset == "tum_rgbd" or len({str(window["site_group"]) for window, _ in schedule}) == 20,
                f"Repeated site outside TUM RGB-D: {dataset}")
        original = group["original_shard"]
        original_path = Path(original["path"])
        require(sha(original_path) == original["sha256"] and
                [window for window, _ in schedule] == [window for window, _ in read(original_path)["schedule"]],
                f"Frozen six120 windows differ for {dataset}")
        ordinals = {window["slug"]: ordinal for ordinal, (window, _) in enumerate(schedule, 1)}
        first_rows, first_sha = read_rows(results / dataset / "rows.json", study_sha, dataset, "first",
                                         manifest_path.with_suffix("") / "first" / f"{dataset}.json")
        first = index(schedule, dataset, first_rows, ordinals=ordinals, seed=manifest["seed"])
        timeouts = {window["slug"]: [method for method in order if first.get(window["slug"], {}).get(method, {})
                                    .get("status") == "timeout"] for window, order in schedule}
        timeouts = {slug: methods for slug, methods in timeouts.items() if methods}
        retry_schedule = []
        if eligibility is not None:
            pin = eligibility["groups"][dataset]
            require(first_sha is not None and pin["first_rows"]["sha256"] == first_sha
                    and {slug: set(arms) for slug, arms in pin["timeout_arms"].items()}
                    == {slug: set(arms) for slug, arms in timeouts.items()}, f"Wrong retry roster for {dataset}")
            retry_schedule = [(window, list(reversed(order))) for window, order in schedule if window["slug"] in timeouts]
        retry_rows, retry_sha = read_rows(results / "retry" / dataset / "rows.json", study_sha, dataset, "retry",
                                         manifest_path.with_suffix("") / "retry" / f"{dataset}.json")
        retry = index(retry_schedule, dataset, retry_rows, ordinals=ordinals, seed=manifest["seed"])
        final = {slug: block for slug, block in first.items() if pair(block, "status")}
        accepted_retries = [slug for slug, block in retry.items() if slug not in final and pair(block, "status")]
        final.update({slug: retry[slug] for slug in accepted_retries})
        datasets[dataset] = dict(group=group, first=first, retry=retry, final=final, retry_schedule=retry_schedule,
                                 accepted_retries=accepted_retries, first_sha=first_sha, retry_sha=retry_sha)
        if not partial:
            require(first_sha and len(first_rows) == len(schedule) * 2 and eligibility is not None,
                    f"First-pass score or retry roster pending for {dataset}")
            require(not retry_schedule or (retry_sha and len(retry_rows) == len(retry_schedule) * 2),
                    f"Retry score pending for {dataset}")
            for rows in (first_rows, retry_rows):
                require(all(row.get("score_status") in ("scored", "score_error", "prediction_missing") for row in rows),
                        f"Unfinished scoring for {dataset}")
    return manifest, datasets, dict(study_sha256=study_sha,
                                    retry_eligibility_sha256=sha(eligibility_path) if eligibility else None)


def summarize(manifest_path, results, *, partial=False):
    manifest, datasets, pins = load_study(manifest_path, results, partial=partial)
    public = {}
    cohorts = defaultdict(list)
    for dataset, data in datasets.items():
        group = data["group"]
        schedule = group["schedule"]
        first, retry, final = (data[key] for key in ("first", "retry", "final"))
        support = [count / np.prod(window["raster"]) for window, _ in schedule
                   for count in window["valid_reference_points_per_view"]]
        clusters = defaultdict(Counter)
        for window, _ in schedule:
            clusters[str(window["site_group"])][window.get("recording") or window["slug"]] += 1
        results_by_cohort = {}
        for name, blocks in (("first", first), ("earliest_complete_same_pass", final)):
            endpoints = cohort_values(blocks)
            cohorts[name].append(endpoints)
            results_by_cohort[name] = calculate([endpoints], detailed=True)
        public[dataset] = dict(source_support_protocol=group["gt_protocol"],
                               site_and_recording_roster={site: dict(counts) for site, counts in clusters.items()},
                               valid_reference_fraction=dict(min=float(min(support)), median=float(median(support)),
                                                             max=float(max(support))),
                               first_counts=window_counts(schedule, first),
                               retry_counts=window_counts(data["retry_schedule"], retry),
                               earliest_complete_pairs=len(final), earliest_scored_pairs=sum(pair(block, "score_status")
                                                                                              for block in final.values()),
                               retry_added_windows=data["accepted_retries"], first_rows_sha256=data["first_sha"],
                               retry_rows_sha256=data["retry_sha"], effects=results_by_cohort,
                               first_attempts=account(schedule, first), retry_attempts=account(data["retry_schedule"], retry),
                               unresolved_windows=[window["slug"] for window, _ in schedule if window["slug"] not in final],
                               final_unscored_windows=[slug for slug, block in final.items() if not pair(block, "score_status")])
    limits = {key: manifest[key] for key in ("cap_mib", "occupied_limit_seconds", "teardown_reserve_seconds")}
    return dict(**pins, **limits, partial=partial, datasets=public, all_attempts=total_attempts(public),
                bootstrap_seed=BOOTSTRAP_SEED,
                bootstrap_draws=BOOTSTRAP_DRAWS, equal_dataset={name: calculate(groups, detailed=False)
                                                               for name, groups in cohorts.items()})


LABELS.update(supplied_scene_seconds_zero_retries="Warm supplied, zero retries in both arms",
              scene_seconds_zero_retries="Warm native, zero retries in both arms")


def endpoint_table(effects, *, detailed):
    lines = ["| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for endpoint, summary in effects.items():
        if summary is None:
            lines.append(f"| {LABELS[endpoint]} | — | — | — | — | — | — |")
            continue
        unit = "mm" if endpoint in GEOMETRY else "MiB" if "peak" in endpoint else "s"
        scale = 2**20 if unit == "MiB" else 1
        stat = "median" if detailed else "mean"
        absolute = [f"{summary[f'{arm}_{stat}'] / scale:.2f} {unit}" if f"{arm}_{stat}" in summary else "—"
                    for arm in ("native", "packed")]
        interval = summary["ci95_percent"]
        interval_text = f"[{interval[0]:+.2f}%, {interval[1]:+.2f}%]" if interval else "—"
        upper = summary["upper95_percent"]
        threshold = "—"
        if endpoint in GEOMETRY and upper is not None:
            decision = "≤ +5%" if summary["upper95_at_or_below_five_percent"] else "above +5%"
            threshold = f"{upper:+.2f}% ({decision})"
        lines.append(f"| {LABELS[endpoint]} | {summary['pairs']} | {absolute[0]} | {absolute[1]} | "
                     f"{summary['paired_geometric_percent']:+.2f}% | {interval_text} | {threshold} |")
    return lines


def attempts_line(attempts):
    outcomes = ", ".join(f"{name} {count}" for name, count in sorted(attempts["model_outcomes"].items())) or "—"
    measured = attempts["observed_occupied_attempts"]
    return (f"{attempts['scheduled']} | {attempts['pending']} | {outcomes} | "
            f"{attempts['summed_occupied_seconds'] / 60:.1f} ({measured} attempts) | "
            f"{attempts['failed_attempt_occupied_seconds'] / 60:.1f}")


def markdown(report):
    lines = ["# PackedStorage40 versus NativeTCO40 on six120", "",
             "Both methods have a 40-Adam-update horizon on the same 120 registered five-view windows. "
             f"Each RTX 3080 attempt uses an allocator cap of {report['cap_mib']:,} MiB and a "
             f"{report['occupied_limit_seconds']}-second occupied limit including "
             f"{report['teardown_reserve_seconds']} seconds reserved for teardown. "
             "Each timeout-qualified window has at most one reversed-order retry of both methods. The recovery view "
             "selects the earliest pass where both methods completed on a window. Geometry requires both scores on that pass.", "",
             "Accuracy is the mean nearest-neighbor error from prediction to ground truth and completeness reverses that "
             "direction. Both use the registered valid reference support, the Phase 1 similarity fit and 0.1 m rigid ICP. "
             "Supplied and native camera errors are reported separately. Lower is better for error, time and memory.", "",
             "Paired percentage changes use geometric means of within-window PackedStorage40/NativeTCO40 ratios. "
             "Windows receive equal weight within a recording, recordings within a site, and sites within a dataset. "
             "Across datasets each dataset receives equal weight. The absolute all-dataset error means use the same "
             "hierarchy, and dataset tables give medians over their matched windows. Descriptive percentile intervals and "
             "one-sided 95% upper bounds resample sites within each dataset while retaining their recordings and windows. "
             "An upper bound at or below +5% supports that threshold for the reported endpoint and matched subset. "
             "Intervals require at least two represented sites in each contributing dataset.", "",
             "Warm seconds are from a CPU-resident checkpoint to exported geometry. Occupied seconds include setup, "
             "execution, diagnostic export and teardown. Paired occupied ratios use completed pairs. The attempt ledger "
             "includes all scheduled work and sums recorded occupancy, including failed runs and retries. "
             "The zero-retry warm ratios condition on both completed arms recording zero allocator retries. "
             "Delivery and scoring exclusions can change the mix of windows represented in the matched effects.", ""]
    if report["partial"]:
        lines += ["**Partial results.** Scheduled attempts and scoring may still be pending.", ""]
    lines += ["## Coverage and occupied time", "",
              "| Dataset | Planned windows | First completed pairs | First scored pairs | Retry windows | "
              "Retry completed pairs | Earliest completed pairs | Earliest scored pairs |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, dataset in report["datasets"].items():
        first, retry = dataset["first_counts"], dataset["retry_counts"]
        lines.append(f"| {name} | {first['windows']} | {first['both_completed']} | {first['both_scored']} | "
                     f"{retry['windows']} | {retry['both_completed']} | {dataset['earliest_complete_pairs']} | "
                     f"{dataset['earliest_scored_pairs']} |")
    lines += ["", "| Dataset | Pass | Method | Scheduled | Pending | Model outcomes | Occupied min | Failed occupied min |",
              "|---|---|---|---:|---:|---|---:|---:|"]
    for name, dataset in report["datasets"].items():
        for pass_name in ("first", "retry"):
            for method, attempts in dataset[f"{pass_name}_attempts"].items():
                lines.append(f"| {name} | {pass_name} | {method} | {attempts_line(attempts)} |")
    for method, attempts in report["all_attempts"].items():
        lines.append(f"| **All datasets** | both | {method} | {attempts_line(attempts)} |")
    lines.append("")
    for title, name in (("First pass", "first"), ("Earliest complete same-pass pairs", "earliest_complete_same_pass")):
        lines += [f"## Equal-dataset estimates for {title.lower()}", "",
                  *endpoint_table(report["equal_dataset"][name], detailed=False), ""]
    for name, dataset in report["datasets"].items():
        support = dataset["valid_reference_fraction"]
        lines += [f"## {name}", "", dataset["source_support_protocol"], "",
                  f"Valid ground-truth support spans {support['min']:.1%}–{support['max']:.1%} of the raster per view "
                  f"with median {support['median']:.1%}. "
                  f"The roster spans {len(dataset['site_and_recording_roster'])} physical site groups.", ""]
        if dataset["final_unscored_windows"]:
            windows = ", ".join(f"`{window}`" for window in dataset["final_unscored_windows"])
            lines += [f"Completed pairs with at least one missing geometry score: {windows}.", ""]
        for title, cohort in (("First pass", "first"), ("Earliest complete same-pass pairs", "earliest_complete_same_pass")):
            effects = dataset["effects"][cohort]
            lines += [f"### {title}", "", *endpoint_table(effects, detailed=True), ""]
            for endpoint in GEOMETRY:
                stats = effects[endpoint]
                if stats is None:
                    continue
                worst = stats["largest_packed_regression"]
                best = stats["largest_packed_improvement"]
                lines.append(f"- {LABELS[endpoint]} ranged from {best['paired_percent']:+.1f}% "
                             f"(`{best['window']}`, {best['delta_mm']:+.1f} mm) to {worst['paired_percent']:+.1f}% "
                             f"(`{worst['window']}`, {worst['delta_mm']:+.1f} mm). "
                             f"{stats['windows_over_five_percent']} of {stats['pairs']} pairs exceeded +5%.")
            if any(effects[endpoint] for endpoint in GEOMETRY):
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests" / f"{STUDY}.json")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / STUDY)
    parser.add_argument("--partial", action="store_true", help="Print available evidence without sealing the final report")
    args = parser.parse_args()
    summary = summarize(args.manifest, args.results, partial=args.partial)
    narrative = markdown(summary)
    if args.partial:
        print(narrative)
        return
    public = args.results / "public"
    seal(public / "summary.json", summary)
    report = public / "report.md"
    if report.exists():
        require(report.read_text(encoding="utf-8") == narrative, "Sealed report differs")
    else:
        with report.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(narrative)
    print(report)


if __name__ == "__main__":
    main()
