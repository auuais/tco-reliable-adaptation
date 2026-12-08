"""Summarize matched geometry, resources and coverage for the SIX120 A40 matrix."""
from collections import Counter, defaultdict
from itertools import product
from uuid import uuid4

import numpy as np

from score_tco_six120_a40 import (ARMS, ENDPOINTS, LEDGER, PILOT, PUBLIC, RATES, RESOURCES, ROOT, STUDY,
                                  publish, read, require, sha)


BOOTSTRAP_DRAWS = 10_000
DATASETS = tuple(sorted(PILOT))
FROZEN = ("FrozenVGGT", None)
ADAPTED = tuple(product(ARMS[1:], RATES))


def key(job):
    return job["slug"], (job["arm"], job["lr"]), job["cohort"]


def observation(record, readout, endpoint):
    if record is None or record["status"] != "scored":
        return None
    if endpoint in RESOURCES:
        return record["resources"].get(endpoint)
    return record["geometry"][readout][endpoint]


def endpoint_summary(pairs, dataset_draws, mode):
    """Average windows, recordings, then sites, and resample paired sites within a dataset."""
    cells = defaultdict(lambda: defaultdict(list))
    for slug, row, candidate, reference in pairs:
        site = str(row["site_group"])
        recording = str(row.get("recording") or slug)
        values = [candidate, reference]
        if mode == "savings":
            values = [np.log(candidate / reference), 0.]
        cells[site][recording].append(values)
    sites = np.array([np.mean([np.mean(windows, axis=0) for windows in recordings.values()], axis=0)
                      for _, recordings in sorted(cells.items())])

    def transform(values):
        if mode == "savings":
            return 100 * (1 - np.exp(values[..., 0]))
        change = 100 * (values[..., 0] / values[..., 1] - 1)
        return -change if mode == "gain" else change

    effect = float(transform(sites.mean(axis=0)))
    draws = transform(sites[dataset_draws(len(sites))].mean(axis=1))
    window_effects = {slug: float(100 * ((candidate / reference - 1) if mode == "degradation"
                                        else (1 - candidate / reference)))
                      for slug, _, candidate, reference in pairs}
    worst_order = max if mode == "degradation" else min
    worst = worst_order(window_effects, key=window_effects.get)
    result = dict(effect_percent=effect, matched_windows=len(pairs), sites=len(sites),
                  recordings=sum(len(recordings) for recordings in cells.values()),
                  matched_slugs=sorted(window_effects), window_effect_percent=window_effects,
                  worst_window=dict(slug=worst, effect_percent=window_effects[worst]), **interval(draws))
    if mode == "degradation":
        result["mean_within_5pct"] = effect <= 5
        result["upper_95_within_5pct"] = result["one_sided_95_upper_percent"] <= 5
    return result, draws


def interval(draws):
    low, high, upper = np.quantile(draws, [.025, .975, .95])
    return dict(ci95_percent=[float(low), float(high)], one_sided_95_upper_percent=float(upper))


def compare(rows, candidate, reference, candidate_readout, reference_readout, *, label,
            mode="gain", allowed=None, resources=False):
    selected = sorted(slug for slug in rows if allowed is None or slug in allowed)
    output = dict(n_eligible=len(selected), mode=mode, datasets={dataset: {} for dataset in DATASETS},
                  equal_dataset={}, label=label)
    for index, dataset in enumerate(DATASETS):
        cells = [slug for slug in selected if rows[slug]["dataset"] == dataset]
        output["datasets"][dataset]["eligible_windows"] = len(cells)
    draw_cache = {}

    def indices(dataset, n):
        keys = dataset, n
        if keys not in draw_cache:
            rng = np.random.default_rng(20261207 + DATASETS.index(dataset))
            draw_cache[keys] = rng.integers(0, n, (BOOTSTRAP_DRAWS, n))
        return draw_cache[keys]

    both = [slug for slug in selected
            if all(observation(candidate.get(slug), candidate_readout, endpoint) is not None
                   and observation(reference.get(slug), reference_readout, endpoint) is not None
                   for endpoint in ENDPOINTS)]
    wins = [slug for slug in both
            if all(observation(candidate[slug], candidate_readout, endpoint)
                   < observation(reference[slug], reference_readout, endpoint) for endpoint in ENDPOINTS)]
    output["improving_both"] = dict(windows=len(wins), matched_windows=len(both),
                                    percent=100 * len(wins) / len(both) if both else None)
    for dataset in DATASETS:
        matched = sum(rows[slug]["dataset"] == dataset for slug in both)
        improved = sum(rows[slug]["dataset"] == dataset for slug in wins)
        output["datasets"][dataset]["improving_both"] = dict(
            windows=improved, matched_windows=matched, percent=100 * improved / matched if matched else None)
    for endpoint in ENDPOINTS + (RESOURCES if resources else ()):
        datasets, sim = [], []
        matched = selected if endpoint in RESOURCES else both
        for dataset in DATASETS:
            pairs = []
            for slug in matched:
                if rows[slug]["dataset"] != dataset:
                    continue
                a = observation(candidate.get(slug), candidate_readout, endpoint)
                b = observation(reference.get(slug), reference_readout, endpoint)
                if a is not None and b is not None:
                    pairs.append((slug, rows[slug], a, b))
            if not pairs:
                continue
            value, draws = endpoint_summary(pairs, lambda n: indices(dataset, n),
                                            "savings" if endpoint in RESOURCES else mode)
            output["datasets"][dataset][endpoint] = value
            datasets.append(value)
            sim.append(draws)
        if len(datasets) == len(DATASETS):
            effect = float(np.mean([dataset["effect_percent"] for dataset in datasets]))
            worst_fn = max if mode == "degradation" and endpoint in ENDPOINTS else min
            macro = dict(matched_windows=sum(item["matched_windows"] for item in datasets), effect_percent=effect,
                         worst_window=worst_fn((item["worst_window"] for item in datasets),
                                               key=lambda item: item["effect_percent"]),
                         **interval(np.mean(sim, axis=0)))
            if mode == "degradation" and endpoint in ENDPOINTS:
                macro["mean_within_5pct"] = effect <= 5
                macro["upper_95_within_5pct"] = macro["one_sided_95_upper_percent"] <= 5
            output["equal_dataset"][endpoint] = macro
    if mode == "degradation":
        for estimates in (output["equal_dataset"], *output["datasets"].values()):
            estimates["both_means_within_5pct"] = all(estimates.get(ep, {}).get("mean_within_5pct", False)
                                                     for ep in ENDPOINTS) if all(ep in estimates for ep in ENDPOINTS) else None
            estimates["both_upper_95_within_5pct"] = all(estimates[ep]["upper_95_within_5pct"] for ep in ENDPOINTS
                                                         ) if all(ep in estimates for ep in ENDPOINTS) else None
    return output


def arm_name(spec):
    arm, rate = spec
    return f"{arm}@{rate:.4f}" if rate else arm


def primary_comparisons(rows, selected, eligible):
    comparisons = {}
    arms = {arm: selected.get((arm, "primary"), {}) for arm in (FROZEN, *ADAPTED)}
    for target in ADAPTED:
        candidate = arms[target]
        for head in ("direct", "depth"):
            name = f"{arm_name(target)} vs frozen {head}"
            comparisons[name] = compare(rows, candidate, arms[FROZEN], "native", head, label=name, allowed=eligible)
    for rate in RATES:
        for steps in (10, 40):
            target, control = ("PackedStorage" + str(steps), rate), ("TCO" + str(steps), rate)
            name = f"{arm_name(target)} vs {arm_name(control)}"
            comparisons[name] = compare(rows, arms[target], arms[control], "native", "native", label=name,
                                        mode="degradation", allowed=eligible, resources=True)
        for method in ("TCO", "PackedStorage"):
            target, control = (method + "40", rate), (method + "10", rate)
            name = f"{arm_name(target)} vs {arm_name(control)}"
            comparisons[name] = compare(rows, arms[target], arms[control], "native", "native", label=name,
                                        allowed=eligible, resources=True)
    for method in ARMS[1:]:
        low, high = (method, RATES[0]), (method, RATES[1])
        common = {slug for slug in eligible if slug in arms[low] and slug in arms[high]
                  and slug in arms[FROZEN]}
        for head in ("direct", "depth"):
            for spec in (low, high):
                name = f"{arm_name(spec)} vs frozen {head} on matched learning-rate windows"
                comparisons[name] = compare(rows, arms[spec], arms[FROZEN], "native", head, label=name, allowed=common)
        name = f"{arm_name(high)} vs {arm_name(low)} on matched learning-rate windows"
        comparisons[name] = compare(rows, arms[high], arms[low], "native", "native", label=name,
                                    allowed=common, resources=True)
    for steps in (10, 40):
        specs = [(arm + str(steps), rate) for arm in ("TCO", "PackedStorage") for rate in RATES]
        common = {slug for slug in eligible if all(slug in arms[spec] for spec in specs)}
        for rate in RATES:
            target, control = ("PackedStorage" + str(steps), rate), ("TCO" + str(steps), rate)
            name = f"{arm_name(target)} vs {arm_name(control)} on matched learning-rate windows"
            comparisons[name] = compare(rows, arms[target], arms[control], "native", "native", label=name,
                                        mode="degradation", allowed=common, resources=True)
    return comparisons


def local_historical(rows):
    paths = {}
    for dataset in DATASETS:
        for directory in ("", "completion_only/", "supplemental_recovery/"):
            path = ROOT / "results/tco_six120_v1" / directory / dataset / "rows.json"
            if path.is_file():
                paths[dataset, 10, directory.rstrip("/") or "first"] = path
        for directory in ("", "retry/", "completion_only/"):
            path = ROOT / "results" / STUDY / directory / dataset / "rows.json"
            if path.is_file():
                paths[dataset, 40, directory.rstrip("/") or "first"] = path
    control, provenance = {}, {}
    ledger = read(LEDGER)["datasets"]
    for (dataset, steps, pass_name), path in paths.items():
        provenance[str(path.relative_to(ROOT))] = sha(path)
        for row in read(path)["rows"]:
            slug = row["slug"]
            if row["deployment"] != {10: "Full10", 40: "NativeTCO40"}[steps] or row["score_status"] != "scored":
                continue
            if steps == 40 and ledger[dataset]["selections"][slug]["through_completion"]["geometry_pass"] != row["pass_name"]:
                continue
            if slug in control.get(steps, {}):
                continue
            original = rows[slug]
            require(all(row[k] == original[k] for k in ("input_file_sha256", "reference_file_sha256", "frames"))
                    and row["seed"] == 7 and row["steps"] == steps, f"3080 comparison changed inputs for {slug}")
            control.setdefault(steps, {})[slug] = dict(status="scored", geometry=row["geometry"],
                                                       resources={key: row.get(key) for key in RESOURCES},
                                                       receipt_sha256=row["receipt_sha256"],
                                                       pass_name=row.get("pass_name", pass_name))
    require(len(control.get(10, {})) == 120 and len(control.get(40, {})) == 99,
            "Historical score selection differs from the released 120/99 roster")
    return control, provenance


def diagnostics(rows, selected, historical_release=None):
    output = {}
    historical, provenance = historical_release if historical_release is not None else local_historical(rows)
    for spec in ADAPTED:
        primary = selected.get((spec, "primary"), {})
        arm, rate = spec
        if rate == .0003 and arm.startswith("TCO"):
            bridge = selected.get((spec, "bridge"), {})
            name = f"{arm} strict vs archived implementation on A40"
            output[name] = compare(rows, primary, bridge, "native", "native", label=name,
                                   allowed=set(PILOT.values()), resources=True)
            name = f"{arm} A40 vs RTX 3080 archived implementation"
            output[name] = compare(rows, bridge, historical.get(int(arm[-2:]), {}), "native", "native", label=name,
                                   allowed=set(PILOT.values()))
            output[name]["resource_scope"] = "Historical worker also exported the supplied-camera readout."
        if rate == .001:
            repeat = selected.get((spec, "repeat7"), {})
            seed42 = selected.get((spec, "repeat42"), {})
            name = f"{arm} repeated seed 7 vs primary seed 7"
            output[name] = compare(rows, repeat, primary, "native", "native", label=name,
                                   allowed=set(PILOT.values()), resources=True)
            name = f"{arm} seed 42 vs primary seed 7"
            output[name] = compare(rows, seed42, primary, "native", "native", label=name,
                                   allowed=set(PILOT.values()), resources=True)
    return dict(comparisons=output, historical_3080_release_sha256=provenance)


def matched_execution(scored):
    """Audit comparable runs within a window and seed before using their effects."""
    groups = defaultdict(list)
    for ((arm, _), cohort), windows in scored.items():
        if arm != "FrozenVGGT" and cohort != "bridge":
            for slug, score in windows.items():
                groups[slug, score["job"]["seed"]].append(score)
    issues = []
    checked = 0
    for (slug, seed), group in sorted(groups.items()):
        group.sort(key=lambda score: (score["job"]["cohort"] != "primary", -score["job"]["steps"]))
        control, *others = group
        for peer in others:
            a, b = control["execution"], peer["execution"]
            equal_keys = ("lora_initial_sha256", "lora_rng_before_sha256", "lora_rng_after_sha256",
                          "gpu", "torch_version", "cuda_version", "gsplat_sha256", "timing_scope")
            differences = [key for key in equal_keys if a[key] != b[key]]
            n = peer["job"]["steps"]
            if a["view_permutations"][:n] != b["view_permutations"]:
                differences.append("view_permutations")
            checked += 1
            if differences:
                issues.append(dict(slug=slug, seed=seed, control=control["id"], peer=peer["id"], fields=differences,
                                   control_cohort=control["job"]["cohort"], peer_cohort=peer["job"]["cohort"]))
    return dict(comparisons_checked=checked, mismatches=issues)


def pilot_report(records, audit):
    pilot = [item for item in records if item["job"]["pilot"] and item["job"]["cohort"] == "primary"]
    completed = [item for item in pilot if item.get("score", {}).get("status") == "scored"]
    rates = defaultdict(list)
    for item in pilot:
        transfer = item["transfer"]
        rates[arm_name((item["job"]["arm"], item["job"]["lr"]))].append(
            (item["attempt_receipt"]["occupied_seconds"], transfer["bytes"], transfer["download_verify_seconds"]))
    summary = {}
    for arm, times in sorted(rates.items()):
        occupied, sizes, downloads = np.array(times).T
        summary[arm] = dict(attempts=len(times), mean_occupied_seconds=float(occupied.mean()),
                            total_occupied_seconds=float(occupied.sum()), transfer_bytes=int(sizes.sum()),
                            total_download_verify_seconds=float(downloads.sum()),
                            download_verify_mib_per_second=float(sizes.sum() / downloads.sum() / 2**20))
    for arm, summary_row in summary.items():
        scored = [item["score"]["resources"] for item in completed
                  if arm_name((item["job"]["arm"], item["job"]["lr"])) == arm]
        if scored:
            summary_row["mean_warm_seconds"] = float(np.mean([entry["scene_seconds"] for entry in scored]))
            summary_row["mean_cold_seconds"] = float(np.mean([entry["cold_seconds"] for entry in scored]))
            summary_row["max_peak_allocated_bytes"] = max(entry["peak_allocated"] for entry in scored)
            summary_row["max_peak_reserved_bytes"] = max(entry["peak_reserved"] for entry in scored)
    mismatches = [item for item in audit["mismatches"] if item["slug"] in PILOT.values()]
    return dict(planned_jobs=54, jobs_with_attempts=len({item["id"] for item in pilot}), scored_jobs=len(completed),
                scored_first_attempts=sum(item["attempt"] == "01" for item in completed),
                cpu_replayed_jobs=sum(item["score"]["replay_delta_mm"] is not None for item in completed),
                score_errors=[item["id"] for item in pilot if item.get("score", {}).get("status") == "score_error"],
                matched_execution_mismatches=mismatches, throughput_by_arm=summary)


def markdown(document):
    pilot = document["pilot"]
    audit = document["independent_geometry_audit"]["primary"]
    lines = [
        "# SIX120 A40 scoring",
        "",
        f"Primary scope is the {document['scope']}. Driving scores apply to measured LiDAR support.",
        "",
        "## Pilot validation",
        "",
        f"{pilot['jobs_with_attempts']}/{pilot['planned_jobs']} jobs have collected attempts. "
        f"{pilot['scored_jobs']} have scores and {pilot['cpu_replayed_jobs']} have repeated CPU scores.",
        "",
        f"Execution audit has {len(pilot['matched_execution_mismatches'])} pilot mismatches "
        f"and {len(pilot['score_errors'])} pilot score errors.",
        "",
        "| Arm | Attempts | Occupied s/attempt | Warm s | Cold s | Peak allocated GiB | "
        "Peak reserved GiB | Verified MiB/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def decimal(value, divisor=1):
        return f"{value / divisor:.2f}" if value is not None else "—"

    for arm, row in pilot["throughput_by_arm"].items():
        cols = [arm, str(row["attempts"]), decimal(row["mean_occupied_seconds"]),
                decimal(row.get("mean_warm_seconds")), decimal(row.get("mean_cold_seconds")),
                decimal(row.get("max_peak_allocated_bytes"), 2**30),
                decimal(row.get("max_peak_reserved_bytes"), 2**30),
                decimal(row["download_verify_mib_per_second"])]
        lines.append("| " + " | ".join(cols) + " |")
    incident = document.get("startup_admission")
    if incident:
        lines.extend(["", f"The launcher rejected {incident['startup_attempts']} startup invocations before the model "
                      f"loaded. They occupied {incident['process_occupied_seconds']:.2f} seconds and completed "
                      "zero optimizer updates. The public evidence archive preserves their separate receipts."])
    lines.extend(["", "## Primary coverage", "",
                  "| Arm | Planned | First attempt scored | Scored through retry |",
                  "| --- | ---: | ---: | ---: |"])
    for arm, row in sorted(document["coverage"].items()):
        if arm.endswith(" primary"):
            lines.append(f"| {arm[:-8]} | {row['planned']} | {row['scored_first']} | {row['scored_through_retry']} |")
    lines.extend(["", "## Matched geometry through retry", "",
                  "Effects average the six datasets equally. Brackets give paired site bootstrap 95% intervals. "
                  "Positive gains favor the candidate. Positive degradation means larger PackedStorage errors.",
                  "",
                  "| Comparison | Effect | Matched windows | Accuracy % | Completeness % | "
                  "Both packed upper bounds ≤ 5% |",
                  "| --- | --- | ---: | ---: | ---: | --- |"])

    def effect(endpoint):
        low, high = endpoint["ci95_percent"]
        return f"{endpoint['effect_percent']:+.2f} [{low:+.2f}, {high:+.2f}]"

    comparisons = document["through_retry"]
    any_macro = False
    for name, comparison in comparisons.items():
        values = comparison["equal_dataset"]
        if not all(key in values for key in ENDPOINTS):
            continue
        any_macro = True
        a, c = (values[key] for key in ENDPOINTS)
        bounds = values.get("both_upper_95_within_5pct")
        gate = "—" if bounds is None else "Yes" if bounds else "No"
        lines.append(f"| {name} | {comparison['mode']} | {a['matched_windows']} | {effect(a)} | {effect(c)} | {gate} |")
    if not any_macro:
        lines.extend(["", "Matched scores from all six datasets are pending."])
    lines.extend(["", "## Paired PackedStorage resource savings through retry", "",
                  "| Comparison | Warm % | Cold % | Occupied % | Peak allocated % | Peak reserved % |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for name, comparison in comparisons.items():
        if comparison["mode"] != "degradation":
            continue
        values = comparison["equal_dataset"]
        if all(key in values for key in RESOURCES):
            lines.append("| " + " | ".join([name] + [effect(values[key]) for key in RESOURCES]) + " |")
    lines.extend(["", "## Independent verification", "",
                  f"{audit['geometry_verified']}/{audit['scored']} primary jobs with scores have passed the independent "
                  f"CPU geometry replay. {audit['geometry_mismatches']} exceeded the 0.1 mm tolerance and "
                  f"{audit['audit_errors']} had audit errors.",
                  "",
                  "The public verifier regenerates tables from scores and receipts using Python and NumPy. "
                  "Geometry replay runs separately on local prediction and reference packets.",
                  "",
                  "```text",
                  "python scripts/audit_tco_six120_a40.py --rebuild regenerated_primary_summary.json",
                  "```",
                  "",
                  "The [JSON report](scoring_report.json) records per-dataset and per-window effects, "
                  "first-pass results, the completion cohort and diagnostics. The [public evidence archive]"
                  "(evidence.json.gz) holds attempt receipts, scores and audit records.", ""])
    return "\n".join(lines)


def report(work, rows, attempts):
    from audit_tco_six120_a40 import public_evidence, validate_receipts

    first, recovered, running = defaultdict(dict), defaultdict(dict), defaultdict(set)
    statuses, records, completions = Counter(), [], set()
    for attempt in attempts:
        slug, arm, cohort = key(attempt["job"])
        running[arm, cohort].add(slug)
        label = f"{arm_name(arm)} {cohort}"
        record = dict(attempt)
        number = record["attempt"]
        statuses[label, number, "attempted"] += 1
        outcome = record["attempt_receipt"]["status"]
        statuses[label, number, outcome] += 1
        if record["complete_sha256"]:
            ident = slug, arm, cohort
            require(ident not in completions, f"Multiple completed attempts: {ident}")
            completions.add(ident)
            score = read(work / "scoring/scores" / attempt["id"] / (number + ".json"))
            record["score"] = score
            statuses[label, number, score["status"]] += 1
            if score["status"] == "scored":
                recovered[arm, cohort][slug] = score
                if number == "01":
                    first[arm, cohort][slug] = score
        records.append(record)
    coverage = {}
    for arm, cohort in set(running) | {(spec, "primary") for spec in (FROZEN, *ADAPTED)}:
        label = f"{arm_name(arm)} {cohort}"
        counts = {f"attempt_{number}_{status}": n for (arm_label, number, status), n in statuses.items()
                  if arm_label == label}
        coverage[label] = dict(counts, planned=120 if cohort == "primary" else 6,
                               scored_first=len(first[arm, cohort]), scored_through_retry=len(recovered[arm, cohort]),
                               datasets={dataset: dict(
                                   attempted=sum(rows[slug]["dataset"] == dataset for slug in running[arm, cohort]),
                                   first_scored=sum(rows[slug]["dataset"] == dataset for slug in first[arm, cohort]),
                                   recovered_scored=sum(rows[slug]["dataset"] == dataset
                                                        for slug in recovered[arm, cohort]))
                                   for dataset in DATASETS})
    all_started = all(len(running[spec, "primary"]) == 120 for spec in (FROZEN, *ADAPTED))
    eligible = set(rows) if all_started else set(rows) - set(PILOT.values())
    audit = matched_execution(recovered)
    mismatched_primary = {item["slug"] for item in audit["mismatches"]
                          if item["control_cohort"] == item["peer_cohort"] == "primary"}
    eligible -= mismatched_primary
    completion = {slug for slug, row in rows.items() if row["missing_local_pair"]} & eligible
    historical = local_historical(rows)
    document = dict(scope="full registered roster" if all_started else "partial primary roster excluding pilot",
                    sparse_driving_scope="Measured LiDAR support only",
                    method="Equal dataset mean of per-dataset ratio effects. Windows averaged within recordings, "
                           "recordings within sites, sites within datasets. 10,000 paired site bootstrap draws.",
                    timing_scope=dict(scene_seconds="Synchronized placement, adaptation and native readout",
                                      cold_seconds="CPU checkpoint load start through synchronized native point export",
                                      occupied_seconds="Launcher wall time",
                                      frozen="Frozen VGGT warm scope emits both point maps"),
                    manifest_sha256=sha(work / "manifest.json"), matched_execution=audit,
                    primary_excluded_execution_mismatch=sorted(mismatched_primary),
                    pilot=pilot_report(records, audit), coverage=coverage, attempts=records,
                    diagnostics=diagnostics(rows, recovered, historical),
                    first=primary_comparisons(rows, first, eligible),
                    through_retry=primary_comparisons(rows, recovered, eligible),
                    prior_3080_completion_cohort=primary_comparisons(rows, recovered, completion))
    evidence, evidence_sha = public_evidence(work, rows, records, read(work / "manifest.json")["jobs"],
                                             historical)
    document["public_evidence_sha256"] = evidence_sha
    if "startup_admission" in evidence:
        document["startup_admission"] = evidence["startup_admission"]["receipt"]
    independent = validate_receipts(evidence)
    document["independent_geometry_audit"] = independent
    geometry_minutes = sum(record["score"].get("wall_seconds", 0.) for record in records if "score" in record) / 60
    audit_minutes = sum(record.get("geometry_audit", {}).get("wall_seconds", 0.)
                        for record in evidence["attempts"]) / 60
    document["local_watch"] = dict(
        scorer_wall_minutes=geometry_minutes, independent_audit_wall_minutes=audit_minutes,
        successful_primary_geometry_pending=independent["primary"]["scored"] - independent["primary"]["geometry_verified"]
        - independent["primary"]["audit_errors"] - independent["primary"]["geometry_mismatches"])
    publish(work / "scoring/report.json", document)
    publish(PUBLIC / "scoring_report.json", {key: value for key, value in document.items() if key != "attempts"})
    summary = PUBLIC / "scoring_report.md"
    partial = summary.with_name(summary.name + "." + uuid4().hex + ".tmp")
    partial.write_text(markdown(document), encoding="utf-8")
    partial.replace(summary)
    primary = independent["primary"]
    if (primary["terminal_jobs"] == 1080 and
            primary["completed"] == primary["scored"] == primary["geometry_verified"]):
        publish(work / "scoring/all_primary_locally_verified.json",
                dict(primary, manifest_sha256=document["manifest_sha256"], evidence_sha256=evidence_sha,
                     report_sha256=sha(work / "scoring/report.json"), execution_mismatches=len(audit["mismatches"])))
    if "export_verification" in evidence and all(
            cohort["completed"] == cohort["scored"] == cohort["geometry_verified"]
            for cohort in independent.values()):
        publish(work / "scoring/all_geometry_locally_verified.json",
                dict(cohorts=independent, manifest_sha256=document["manifest_sha256"], evidence_sha256=evidence_sha,
                     report_sha256=sha(work / "scoring/report.json"), execution_mismatches=len(audit["mismatches"])))


if __name__ == "__main__":
    raise SystemExit("Run score_tco_six120_a40.py to validate and report received attempts.")
