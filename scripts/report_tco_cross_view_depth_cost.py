"""Audit sealed TCO40 resource receipts and fixed-decision repeat sensitivity."""

import argparse
from collections import Counter
from datetime import datetime
from itertools import combinations, product
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import mean, median

from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_cross_view_depth_policy_v1"
PUBLIC = ROOT / "results" / STUDY
SCRATCH = Path("E:/ResearchData/TCO/runs") / STUDY
FROZEN = "FrozenSupplied"
ADAPTED = "TCO40SuppliedFocal"
ENDPOINTS = ("accuracy_mm", "completeness_mm")
POLICIES = ("always_tco40", "camera", "camera_depth")
PRIMARY = "estimated_post_checkpoint_seconds"
ALTERNATE = "estimated_with_frozen_native_readout_seconds"
MIB = 1024**2


def describe(values):
    values = list(values)
    if not values:
        return None
    if any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("Expected finite, nonnegative resource observations")
    return dict(n=len(values), total=fsum(values), mean=mean(values), median=median(values), maximum=max(values))


def resources(cells):
    policies = {}
    for name in POLICIES:
        estimates = [cell["timings"]["estimates"][name] for cell in cells]
        policies[name] = dict(
            primary=describe(estimate[PRIMARY] for estimate in estimates),
            with_frozen_native_screening_readout=describe(estimate[ALTERNATE] for estimate in estimates),
            gpu_peak_bytes_proxy={key: describe(estimate["gpu_peak_bytes_proxy"][key] for estimate in estimates)
                                  for key in ("allocated", "reserved")},
        )
    components = {key: describe(cell["timings"]["components_seconds"][key] for cell in cells)
                  for key in cells[0]["timings"]["components_seconds"]}
    feature_rows = [cell for cell in cells if not cell["signal"]["camera_adapt"]]
    cpu_peak_fields = ("cpu_decision_pre_feature_peak_bytes", "cpu_decision_process_peak_bytes",
                       "cpu_focal_process_peak_bytes")
    adapters = dict(always_tco40=len(cells), camera=sum(cell["signal"]["camera_adapt"] for cell in cells),
                    camera_depth=sum(cell["signal"]["adapt"] for cell in cells))
    time_deltas = {}
    for scenario in ("primary", "with_frozen_native_screening_readout"):
        combined = policies["camera_depth"][scenario]["total"]
        time_deltas[scenario] = {name: combined - policies[name][scenario]["total"]
                                 for name in ("camera", "always_tco40")}
    return dict(n=len(cells), adaptations=adapters, policies=policies, components_seconds=components,
                camera_depth_minus_comparator_total_seconds=time_deltas,
                called_depth_seconds=describe(cell["timings"]["components_seconds"]["cpu_depth"]
                                              for cell in feature_rows),
                excluded_decision_file_staging_seconds=describe(
                    cell["timings"]["excluded_decision_file_staging_seconds"] for cell in cells),
                cpu_process_peak_bytes={key: describe(cell["timings"][key] for cell in cells)
                                        for key in cpu_peak_fields})


def attempt_rows(home, slug, phase, method, source):
    attempts = []
    for number, path in enumerate(sorted(home.glob("attempt_*")), 1):
        terminal = path / "terminal.json"
        if not terminal.is_file():
            raise ValueError(f"Attempt has no terminal receipt: {path}")
        value = read(terminal)
        job = path / "job.json"
        task = read(job)
        milestones = sorted(path.glob("model_milestone_*.json"))
        logged = [read(p)["step_loss_logged"] for p in milestones]
        if task["slug"] != slug or task["method"] != method or task["steps"] != (0 if method == "FrozenVGGT" else 40):
            raise ValueError(f"Attempt does not match its registered site and arm: {path}")
        digest = sha(terminal)
        admitted = digest == source["terminal_sha256"]
        if admitted and (value["status"] != "completed" or value["process_code"] != 0
                         or value["receipt_sha256"] != source["receipt_sha256"]
                         or value["occupied_seconds"] != source["occupied_seconds"]):
            raise ValueError(f"Admitted attempt does not match the scored receipt: {path}")
        attempts.append(dict(site=slug, phase=phase, method=method, attempt=number, admitted=admitted,
                             status=value["status"], process_code=value["process_code"],
                             watchdog=value["process_code"] == 124, timeout_seconds=value["timeout_seconds"],
                             occupied_seconds=value["occupied_seconds"], last_logged_loss_step=logged[-1] if logged else None,
                             started_at_utc=value["started_at_utc"], finished_at_utc=value["finished_at_utc"],
                             terminal_sha256=digest, worker_log_sha256=value["worker_log_sha256"],
                             job_sha256=sha(job), last_milestone_sha256=sha(milestones[-1]) if milestones else None))
    if sum(row["admitted"] for row in attempts) != 1:
        raise ValueError(f"Expected exactly one admitted attempt for {phase}/{slug}/{method}")
    return attempts


def audited_model(source, steps, cap):
    peaks = [source[key] for key in ("primary_peak_bytes", "supplied_peak_bytes")]
    if (source["gpu"] != "NVIDIA GeForce RTX 3080" or source["completed_adam_updates"] != steps
            or source["cap_mib"] != cap
            or any(not 0 < peak["allocated"] <= cap * MIB or peak["allocated"] > peak["reserved"] for peak in peaks)):
        raise ValueError(f"Model receipt falls outside registered local GPU, updates or allocation cap: {source}")
    return {key: source[key] for key in ("gpu", "cap_mib", "allocation_retries", "oom_count", "cold_seconds",
                                        "checkpoint_seconds", "primary_peak_bytes", "supplied_peak_bytes")}


def adaptation_benefit(cell, adapted, endpoint):
    baseline = cell["candidates"][FROZEN][endpoint]
    if not isfinite(baseline) or baseline <= 0 or not isfinite(adapted[endpoint]):
        raise ValueError(f"Invalid paired error for {cell['slug']}")
    return 100 * (1 - adapted[endpoint] / baseline)


def repeat_sensitivity(cells, repeats):
    camera_skip = [cell for cell in cells if not cell["signal"]["camera_adapt"]]
    supported = [cell for cell in camera_skip if cell["signal"]["depth"]["score"] is not None]
    strata = Counter(cell["dataset"] for cell in supported)
    budget = Counter(cell["dataset"] for cell in supported if cell["signal"]["adapt"])
    if not camera_skip:
        raise ValueError("Expected a camera-agreeing site")
    sensitivity = {}
    for name, replacements in [("primary", {}), *[(slug, {slug: cell}) for slug, cell in repeats.items()],
                               ("both_repeats", repeats)]:
        endpoints = {}
        for endpoint in ENDPOINTS:
            selected, expected = [], []
            improvements = {dataset: [] for dataset in strata}
            for cell in supported:
                candidate = replacements.get(cell["slug"], cell)["candidates"][ADAPTED]
                benefit = adaptation_benefit(cell, candidate, endpoint)
                dataset = cell["dataset"]
                if cell["signal"]["adapt"]:
                    selected.append(benefit)
                expected.append(benefit * budget[dataset] / strata[dataset])
                improvements[dataset].append(benefit)
            gain = fsum(selected) / len(camera_skip)
            random = fsum(expected) / len(camera_skip)
            draws = [[fsum(chosen) for chosen in combinations(values, budget[dataset])]
                     for dataset, values in improvements.items()]
            outcomes = [fsum(draw) / len(camera_skip) for draw in product(*draws)]
            endpoints[endpoint] = dict(selected_gain_percent=gain, random_gain_percent=random,
                                       advantage_percentage_points=gain - random,
                                       beats_random=gain - random > 1e-12,
                                       random_assignments=len(outcomes),
                                       random_tie_inclusive_upper_tail=sum(value >= gain - 1e-12 for value in outcomes) / len(outcomes))
        sensitivity[name] = endpoints
    return dict(camera_agreeing=len(camera_skip), supported_by_dataset=dict(strata),
                budget_by_dataset={dataset: budget[dataset] for dataset in strata}, scenarios=sensitivity)


def repeat_changes(cell, repeat):
    changes = {}
    for name, candidate in repeat["candidates"].items():
        changes[name] = {}
        primary = cell["candidates"][name]
        for endpoint in ENDPOINTS:
            delta = candidate[endpoint] - primary[endpoint]
            if not isclose(delta, repeat["repeat_minus_primary_mm"][name][endpoint], abs_tol=1e-12):
                raise ValueError("Repeat delta does not match the underlying errors")
            before = adaptation_benefit(cell, primary, endpoint) if name == ADAPTED else None
            after = adaptation_benefit(cell, candidate, endpoint) if name == ADAPTED else None
            sign_changed = None if before is None else (before > 0) != (after > 0) or (before < 0) != (after < 0)
            changes[name][endpoint] = dict(primary_mm=primary[endpoint], repeat_mm=candidate[endpoint], delta_mm=delta,
                                           primary_benefit_percent=before, repeat_benefit_percent=after,
                                           benefit_sign_changed=sign_changed)
    return changes


def collect(public, scratch, registration_path, roster_path, sites_path):
    registration, roster, sites = map(read, (registration_path, roster_path, sites_path))
    if registration["rental_spend_usd"] != 0 or roster["rental_compute_usd"] != 0:
        raise ValueError("Unexpected rental entry in the study registration or packet ledger")
    locked_order = [row["scene"] for row in sites["hypersim"]["windows"]]
    locked_order += [row["visit"] for row in sites["arkitscenes"]["windows"]]
    rows = roster["rooms"]
    packet_order = [row["publisher_scene"] if row["dataset"] == "hypersim" else row["visit"] for row in rows]
    if roster["source_lock_sha256"] != sha(sites_path) or packet_order != locked_order:
        raise ValueError("Packet order does not match the registered source manifest")
    cells, selected, attempts, models, inputs = [], [], [], [], {}
    decisions = {}

    for row in rows:
        slug = row["slug"]
        path = public / "decisions" / f"{slug}.json"
        value = read(path)
        if (value["slug"] != slug or value["input_sha256"] != row["input_sha256"]
                or value["roster_sha256"] != sha(roster_path) or value["sites_sha256"] != sha(sites_path)
                or value["registration_sha256"] != sha(registration_path)):
            raise ValueError(f"Frozen decision does not match the locked packet: {slug}")
        decisions[slug] = value
        inputs[f"decisions/{slug}.json"] = sha(path)
        if not value["signal"]["camera_adapt"] and len(selected) < 2:
            selected.append(slug)

    repeat_paths = {path.stem: path for path in (public / "repeat_cells").glob("*.json")}
    if len(selected) != 2 or set(selected) != set(repeat_paths):
        raise ValueError(f"Expected repeat score receipts for the first two camera-agreeing sites {selected}")

    def model_stage(slug, phase, method, source):
        steps = 0 if method == "FrozenVGGT" else 40
        path = scratch / ("models" if phase == "primary" else "repeats") / slug / method
        ledger = attempt_rows(path, slug, phase, method, source)
        models.append(dict(site=slug, phase=phase, method=method,
                           **audited_model(source, steps, registration["max_allocated_mib"])))
        attempts.extend(ledger)
        if steps and any(datetime.fromisoformat(item["started_at_utc"]) <
                         datetime.fromisoformat(decisions[slug]["decided_at_utc"]) for item in ledger):
            raise ValueError(f"Adaptation began before the frozen decision was sealed: {slug}")

    repeat_scores = {}
    repeat_details = {}
    repeat_timing = {}
    for row in rows:
        slug = row["slug"]
        path = public / "cells" / f"{slug}.json"
        cell = read(path)
        inputs[f"cells/{slug}.json"] = sha(path)
        if (cell["decision_sha256"] != inputs[f"decisions/{slug}.json"] or cell["signal"] != decisions[slug]["signal"]
                or cell["slug"] != slug or cell["reference_sha256"] != row["reference_sha256"]):
            raise ValueError(f"Primary score does not match the frozen decision and locked reference digest: {slug}")
        cells.append(cell)
        model_stage(slug, "primary", "FrozenVGGT", cell["frozen"])
        model_stage(slug, "primary", "TCO40", cell["adapted"])
        if slug in repeat_paths:
            repeat_path = repeat_paths[slug]
            repeat = read(repeat_path)
            inputs[f"repeat_cells/{slug}.json"] = sha(repeat_path)
            fields = ("slug", "input_sha256", "reference_sha256", "decision_sha256", "signal", "frozen")
            if (any(repeat[key] != cell[key] for key in fields) or repeat["primary_score_sha256"] != sha(path)
                    or repeat["adapted"]["terminal_sha256"] == cell["adapted"]["terminal_sha256"]):
                raise ValueError(f"Repeat must pair with the exact primary score and independent execution: {slug}")
            repeat_scores[slug] = repeat
            repeat_details[slug] = repeat_changes(cell, repeat)
            repeat_timing[slug] = {}
            for stage in ("tco40_shared_model", "tco40_focal_cpu_readout"):
                original = cell["timings"]["components_seconds"][stage]
                repeated = repeat["timings"]["components_seconds"][stage]
                repeat_timing[slug][stage] = dict(primary_seconds=original, repeat_seconds=repeated,
                                                 repeat_minus_primary_seconds=repeated - original)
            model_stage(slug, "repeat", "TCO40", repeat["adapted"])

    timing_panels = {"all": resources(cells)}
    groups = [[cell for cell in cells if cell["dataset"] == dataset] for dataset in registration["sites"]]
    timing_panels.update({dataset: resources(group) for dataset, group in zip(registration["sites"], groups) if group})
    camera_agreeing = [cell for cell in cells if not cell["signal"]["camera_adapt"]]
    if camera_agreeing:
        timing_panels["camera_agreeing"] = resources(camera_agreeing)
    started = min(datetime.fromisoformat(item["started_at_utc"]) for item in attempts)
    model_finished = max(datetime.fromisoformat(item["finished_at_utc"]) for item in attempts)
    scored = max(datetime.fromisoformat(cell["scored_at_utc"]) for cell in [*cells, *repeat_scores.values()])
    campaign = dict(first_model_start_utc=started.isoformat(), last_model_finish_utc=model_finished.isoformat(),
                    last_score_utc=scored.isoformat(), model_wall_seconds=(model_finished - started).total_seconds(),
                    through_last_score_wall_seconds=(scored - started).total_seconds(),
                    sum_attempt_occupied_seconds=fsum(item["occupied_seconds"] for item in attempts))
    return dict(study=STUDY, rental_spend_usd=0, device="NVIDIA GeForce RTX 3080",
                allocator_cap_mib=registration["max_allocated_mib"], registered_watchdog_seconds=registration["initial_tco_timeout_seconds"],
                timing_panels=timing_panels, campaign_wall=campaign, attempts=attempts, observed_models=models,
                repeats=dict(selection="First two camera-agreeing sites in the locked source order", sites=selected,
                             screening_reused_from_primary=True,
                             changes=repeat_details, timing=resources(list(repeat_scores.values())),
                             timing_changes=repeat_timing,
                             selection_sensitivity=repeat_sensitivity(cells, repeat_scores)),
                evidence_sha256=dict(registration=sha(registration_path), roster=sha(roster_path),
                                     sources=sha(sites_path), records=inputs, report_code=sha(__file__)))


def markdown(result):
    lines = ["# TCO40 resources and repeat sensitivity", "",
             f"All model executions used the local {result['device']} with a {result['allocator_cap_mib']:,} MiB "
             "allocation cap. Rental spend was **$0** in the registered study and packet ledger.", "",
             "## Estimated post-checkpoint latency", "",
             "Policy latency combines observed model stages with CPU readout and screening. The alternate estimate "
             "adds frozen native readout on adapt branches. Checkpoint loading, startup, file staging, device-to-host "
             "staging for the CPU decision, serialization and inter-process handoff are excluded. GPU peaks are "
             "sequential maxima from independent stage receipts. CPU memory is process high-water RSS.", "",
             "| Cohort | Policy | Adaptations | Total s | Mean s | Median s | Alternate mean s | Max allocated / reserved MiB |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    labels = dict(always_tco40="Always TCO40", camera="Camera only", camera_depth="Camera plus depth")
    for panel, summary in result["timing_panels"].items():
        for name, estimate in summary["policies"].items():
            first = estimate["primary"]
            alternate = estimate["with_frozen_native_screening_readout"]
            peak = estimate["gpu_peak_bytes_proxy"]
            lines.append(f"| {panel.replace('_', ' ')} | {labels[name]} | {summary['adaptations'][name]}/{summary['n']} | "
                         f"{first['total']:.3f} | {first['mean']:.3f} | {first['median']:.3f} | {alternate['mean']:.3f} | "
                         f"{peak['allocated']['maximum']/MIB:.1f} / {peak['reserved']['maximum']/MIB:.1f} |")
    whole = result["timing_panels"]["all"]
    deltas = whole["camera_depth_minus_comparator_total_seconds"]["primary"]
    feature, camera = whole["called_depth_seconds"], whole["components_seconds"]["cpu_camera"]
    rss = whole["cpu_process_peak_bytes"]
    peak_before = rss["cpu_decision_pre_feature_peak_bytes"]["maximum"] / MIB
    peak_decision = rss["cpu_decision_process_peak_bytes"]["maximum"] / MIB
    peak_focal = rss["cpu_focal_process_peak_bytes"]["maximum"] / MIB
    lines += ["", f"Across all sites, camera plus depth changed estimated total time by {deltas['camera']:+.3f} s "
              f"versus camera only and {deltas['always_tco40']:+.3f} s versus always TCO40.",
              "", f"The camera decision took {1000 * camera['mean']:.3f} ms on average. The depth feature ran on "
              f"{feature['n']} sites and took {1000 * feature['mean']:.3f} ms on average "
              f"({1000 * feature['median']:.3f} ms median). Maximum observed CPU worker high-water RSS was "
              f"{peak_before:.1f} MiB immediately before decision computation, {peak_decision:.1f} MiB after decision "
              f"computation and {peak_focal:.1f} MiB after supplied-focal readout.", "", "## Occupied local time", "",
              "| Phase / method | First attempts | First attempt total / mean / median s | Watchdogs | Watchdog total s | Other failures | All attempt total s |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    attempts = result["attempts"]
    for phase, method in (("primary", "FrozenVGGT"), ("primary", "TCO40"), ("repeat", "TCO40")):
        items = [item for item in attempts if item["phase"] == phase and item["method"] == method]
        first = [item for item in items if item["attempt"] == 1]
        timeouts = [item for item in items if item["watchdog"]]
        failed = sum(item["status"] != "completed" and not item["watchdog"] for item in items)
        first_time = describe(item["occupied_seconds"] for item in first)
        first_values = " / ".join(f"{first_time[key]:.3f}" for key in ("total", "mean", "median"))
        lines.append(f"| {phase} / {method} | {len(first)} | {first_values} | "
                     f"{len(timeouts)} | {fsum(item['occupied_seconds'] for item in timeouts):.3f} | {failed} | "
                     f"{fsum(item['occupied_seconds'] for item in items):.3f} |")
    lines += ["", "Watchdog durations include shutdown time and also count toward the applicable first-attempt or retry "
              "total. The attempt ledger records the timeout, last logged loss step and admitted receipt for each attempt."]
    wall = result["campaign_wall"]
    lines += ["", f"Attempts occupied {wall['sum_attempt_occupied_seconds']/60:.2f} minutes in total. Elapsed wall time "
              f"was {wall['model_wall_seconds']/60:.2f} minutes from first model start to final model termination and "
              f"{wall['through_last_score_wall_seconds']/60:.2f} minutes to the last CPU score timestamp. These elapsed "
              "intervals include gaps between processes.", "", "## Independent repeats", "",
              "The first two camera-agreeing sites in the locked source order were "
              "chosen from sealed frozen decisions. The original executions remain in the primary analysis.", "",
              "| Site | Readout | Endpoint | Repeat minus primary, mm | Primary / repeat benefit vs frozen | Sign changed |",
              "|---|---|---|---:|---:|---|"]
    for slug in result["repeats"]["sites"]:
        for readout, metrics in result["repeats"]["changes"][slug].items():
            for endpoint, cell in metrics.items():
                benefit = "—" if cell["primary_benefit_percent"] is None else (
                    f"{cell['primary_benefit_percent']:+.3f}% / {cell['repeat_benefit_percent']:+.3f}%")
                sign = "—" if cell["benefit_sign_changed"] is None else "yes" if cell["benefit_sign_changed"] else "no"
                lines.append(f"| {slug} | {readout} | {endpoint.removesuffix('_mm')} | {cell['delta_mm']:+.4f} | {benefit} | {sign} |")
    timing = result["repeats"]["timing"]["components_seconds"]
    lines += ["", f"The repeated TCO40 shared model stage averaged {timing['tco40_shared_model']['mean']:.3f} s "
              f"and CPU supplied-focal reprojection averaged {timing['tco40_focal_cpu_readout']['mean']:.3f} s.", "",
              "| Site | Primary / repeated TCO40 shared model, s | Primary / repeated CPU focal readout, ms |", "|---|---:|---:|"]
    for slug in result["repeats"]["sites"]:
        stages = result["repeats"]["timing_changes"][slug]
        model, focal = stages["tco40_shared_model"], stages["tco40_focal_cpu_readout"]
        lines.append(f"| {slug} | {model['primary_seconds']:.3f} / {model['repeat_seconds']:.3f} | "
                     f"{1000*focal['primary_seconds']:.3f} / {1000*focal['repeat_seconds']:.3f} |")
    lines += ["",
              "Each substitution keeps the original gate decisions and per-dataset adaptation budget. The values are the "
              "selected policy’s gains over the equal-budget random expectation, in percentage points. The denominator "
              "includes all camera-agreeing sites. The random upper tail is the fraction of assignments that match or "
              "exceed the selected gain.", "",
              "| Substitution | Accuracy advantage | Accuracy random upper tail | Completeness advantage | Completeness random upper tail |",
              "|---|---:|---:|---:|---:|"]
    sensitivity = result["repeats"]["selection_sensitivity"]
    for name, metrics in sensitivity["scenarios"].items():
        values = " | ".join(f"{metrics[endpoint]['advantage_percentage_points']:+.4f} | "
                            f"{metrics[endpoint]['random_tie_inclusive_upper_tail']:.3f}" for endpoint in ENDPOINTS)
        lines.append(f"| {name} | {values} |")
    lines += ["", "[Resource and repeat evidence](resources.json)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--registration", type=Path, default=ROOT / "manifests" / f"{STUDY}.json")
    parser.add_argument("--sites", type=Path, default=ROOT / "manifests" / f"{STUDY}_sites.json")
    args = parser.parse_args()
    output = args.public / "RESOURCES.md"
    result = collect(args.public, args.scratch, args.registration, args.public / "fresh_packets.json", args.sites)
    rendered = markdown(result)
    if output.is_file() and output.read_text(encoding="utf-8") != rendered:
        raise ValueError(f"Immutable resource report differs: {output}")
    seal(args.public / "resources.json", result)
    if not output.is_file():
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(rendered)
    print(f"Verified {len(result['attempts'])} local model attempts and {len(result['repeats']['sites'])} repeats")


if __name__ == "__main__":
    main()
