"""Replay A40 scores on local CPU, and verify public evidence without private data."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from math import copysign, fsum, isclose
from pathlib import Path
from time import perf_counter, time
from uuid import uuid4

import numpy as np

from score_tco_six120_a40 import ENDPOINTS, PUBLIC, publish, read, require, sha


TOLERANCE_MM = .1
CHECKPOINT = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
CHECKPOINT_CONFIG = "a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855"
DATASETS = ("argoverse2", "arkitscenes", "kitti", "scenenn", "sun3d", "tum_rgbd")
SCHEMA = "tco-six120-a40-evidence-v1"
# Windows and Linux NumPy differ by a few ULPs for exp and percentile arithmetic.
REPLAY_ABSOLUTE_TOLERANCE = 1e-12
REPLAY_RELATIVE_TOLERANCE = 1e-13
FLOAT_SUMMARY_FIELDS = frozenset(("effect_percent", "ci95_percent", "one_sided_95_upper_percent"))


def local_replay(task):
    import torch
    from audit_tco_six120_independent import independent_metric
    from score_tco_six120_a40 import packet_arrays

    started = perf_counter()
    require(not torch.cuda.is_available(), "Independent replay must remain CPU-only")
    job, slug = task["job"], task["job"]["slug"]
    source = Path("/incoming/jobs") / task["id"] / task["attempt"]
    dest = Path("/scoring/audit") / task["id"] / (task["attempt"] + ".json")
    require(sha(source / "attempt.json") == task["attempt_sha256"]
            and sha(source / "complete.json") == task["complete_sha256"], f"Attempt receipts changed for {slug}")
    score_path = Path("/scoring/scores") / task["id"] / (task["attempt"] + ".json")
    expected = read(score_path)
    prediction = source / "prediction.npz"
    require(sha(prediction) == expected["prediction_sha256"], f"Point file changed for {slug}")
    _, reference, valid = packet_arrays(task["row"])
    frozen = job["arm"] == "FrozenVGGT"
    names = {"direct": "direct", "depth": "depth"} if frozen else {"native": "pred_pts"}
    with np.load(prediction, allow_pickle=False) as points:
        metrics = {name: independent_metric(points[key][valid], reference[valid]) for name, key in names.items()}
    deltas = {name: {endpoint: abs(metrics[name][endpoint] - expected["geometry"][name][endpoint])
                     for endpoint in ENDPOINTS} for name in names}
    record = dict(id=task["id"], attempt=task["attempt"], score_sha256=sha(score_path),
                  prediction_sha256=expected["prediction_sha256"], differences_mm=deltas,
                  support_points=int(valid.sum()), tolerance_mm=TOLERANCE_MM,
                  wall_seconds=perf_counter() - started, audited_epoch=time(),
                  status="verified" if all(delta <= TOLERANCE_MM for head in deltas.values()
                                           for delta in head.values()) else "geometry_mismatch")
    publish(dest, record)
    print("audit", record["status"], task["id"], flush=True)


def gzip_json(path, record):
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    payload = json.dumps(record, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False)
    temporary.write_bytes(gzip.compress(payload.encode(), compresslevel=5, mtime=0))
    temporary.replace(path)


def public_evidence(work, rows, archive, jobs, historical):
    windows = {slug: {key: row[key] for key in ("dataset", "frames", "site_group", "raster", "input_sha256",
                                               "input_file_sha256", "reference_sha256", "reference_file_sha256",
                                               "valid_reference_points_per_view", "missing_local_pair")}
               | {"recording": row.get("recording") or slug} for slug, row in rows.items()}
    provenance = work / "checkpoint_verification.json"
    checkpoint = (dict(receipt=read(provenance), receipt_sha256=sha(provenance))
                  if provenance.exists() else None)
    attempts = []
    for record in archive:
        attempt = {k: record[k] for k in ("id", "attempt", "attempt_sha256", "complete_sha256", "transfer")}
        outcome = record["attempt_receipt"]
        attempt["launcher"] = {key: outcome[key] for key in ("status", "occupied_seconds", "started_epoch",
                                                             "finished_epoch", "last_completed_adam_update",
                                                             "returncode", "predictions_sha256")}
        if checkpoint is not None:
            attempt["checkpoint_verification_sha256"] = checkpoint["receipt_sha256"]
        audit_file = work / "scoring/audit" / record["id"] / (record["attempt"] + ".json")
        if "score" in record:
            attempt["score"] = {key: value for key, value in record["score"].items() if key != "job"}
            if audit_file.is_file():
                attempt["geometry_audit"] = read(audit_file)
                attempt["geometry_audit_sha256"] = sha(audit_file)
        attempts.append(attempt)
    record = dict(schema=SCHEMA, manifest_sha256=sha(work / "manifest.json"), windows=windows, attempts=attempts,
                  checkpoint=dict(expected_model_sha256=CHECKPOINT, cloud_verification=checkpoint),
                  schedule=[{key: job[key] for key in ("job_id", "slug", "arm", "lr", "seed", "steps", "cohort",
                                                      "execution_profile", "pilot")} for job in jobs],
                  historical_3080=historical[0], historical_3080_source_sha256=historical[1])
    export_seal = work / "all_exports_verified.json"
    if export_seal.is_file():
        record["export_verification"] = {k: v for k, v in read(export_seal).items() if k != "pod_id"}
    startup = work / "startup_admission_receipt.json"
    if startup.is_file():
        record["startup_admission"] = dict(receipt=read(startup), receipt_sha256=sha(startup))
    path = PUBLIC / "evidence.json.gz"
    gzip_json(path, record)
    return record, sha(path)


def validate_receipts(evidence):
    require(evidence["schema"] == SCHEMA, "Unknown public evidence format")
    windows = evidence["windows"]
    require(len(windows) == 120 and all(count == 20 for count in Counter(w["dataset"] for w in windows.values()).values())
            and set(w["dataset"] for w in windows.values()) == set(DATASETS), "Incorrect registered windows")
    jobs = {job["job_id"]: job for job in evidence["schedule"]}
    require(len(jobs) == 1140 and sum(job["cohort"] == "primary" for job in jobs.values()) == 1080,
            "Incorrect job matrix")
    observations = defaultdict(list)
    counts = Counter()
    checkpoint = evidence["checkpoint"]["cloud_verification"]
    if checkpoint is not None:
        receipt = checkpoint["receipt"]
        require(receipt["study"] == "tco_six120_a40_v1" and receipt["status"] == "verified"
                and receipt["manifest_sha256"] == evidence["manifest_sha256"] and receipt["model_sha256"] == CHECKPOINT
                and receipt["config_sha256"] == CHECKPOINT_CONFIG
                and receipt["files"]["model.safetensors"]["sha256"] == CHECKPOINT
                and receipt["files"]["config.json"]["sha256"] == CHECKPOINT_CONFIG,
                "Cloud checkpoint verification differs from study pins")
    if "startup_admission" in evidence:
        incident = evidence["startup_admission"]["receipt"]
        require(incident["phase"] == "startup_admission" and incident["scientific_attempts"] == 0
                and len(incident["attempts"]) == incident["startup_attempts"]
                and all(entry["job_id"] in jobs and not entry["model_started"]
                        and entry["completed_adam_updates"] == 0 for entry in incident["attempts"]),
                "Startup incident contains scientific attempts")
    for attempt in evidence["attempts"]:
        job = jobs[attempt["id"]]
        number = attempt["attempt"]
        launcher = attempt["launcher"]
        require(job["slug"] in windows and number in ("01", "02")
                and attempt["transfer"]["key"] == f"{attempt['id']}/{number}", "Attempt does not match its window")
        if checkpoint is not None:
            require(attempt["checkpoint_verification_sha256"] == checkpoint["receipt_sha256"]
                    and launcher["started_epoch"] >= checkpoint["receipt"]["verified_epoch"],
                    "Attempt lacks matching checkpoint verification before dispatch")
        observations[job["job_id"]].append(attempt)
        if launcher["status"] != "completed":
            require("score" not in attempt, "Unexpected score for failed attempt")
            continue
        require(launcher["last_completed_adam_update"] == job["steps"], "Incomplete updates")
        counts[job["cohort"], "completed"] += 1
        score = attempt.get("score", {})
        if score.get("status") != "scored":
            continue
        counts[job["cohort"], "scored"] += 1
        require(score["prediction_sha256"] == launcher["predictions_sha256"] and
                score["complete_sha256"] == attempt["complete_sha256"], "Score provenance differs from attempt")
        if job["arm"] == "FrozenVGGT":
            require(set(score["geometry"]) == {"direct", "depth"}, "Frozen readouts missing")
        else:
            require(set(score["geometry"]) == {"native"}, "Native readout missing")
        expected_points = sum(windows[job["slug"]]["valid_reference_points_per_view"])
        require(all(head["valid_points"] == expected_points and all(head[key] > 0 for key in ENDPOINTS)
                    for head in score["geometry"].values()), "Invalid reference support or score")
        if "geometry_audit" in attempt:
            independent = attempt["geometry_audit"]
            if independent["status"] == "audit_error":
                counts[job["cohort"], "audit_errors"] += 1
                continue
            require(independent["prediction_sha256"] == score["prediction_sha256"]
                    and independent["support_points"] == expected_points, "Independent geometry audit differs")
            if independent["status"] == "verified":
                require(max(delta for head in independent["differences_mm"].values() for delta in head.values())
                        <= TOLERANCE_MM, "Independent geometry audit exceeded tolerance")
                counts[job["cohort"], "geometry_verified"] += 1
            else:
                counts[job["cohort"], "geometry_mismatches"] += 1
    archive_seals = []
    for identifier in jobs:
        entries = sorted(observations.get(identifier, []), key=lambda item: item["attempt"])
        require([item["attempt"] for item in entries] in ([], ["01"], ["01", "02"]), "Invalid retry coverage")
        require(len(entries) < 2 or entries[0]["launcher"]["status"] != "completed", "Retry after completion")
        archive_seals.extend((identifier, item["attempt"], item["transfer"]["sha256"]) for item in entries)
        if entries:
            cohort = jobs[identifier]["cohort"]
            counts[cohort, "attempted_jobs"] += 1
            counts[cohort, "terminal_jobs"] += int(len(entries) == 2 or entries[-1]["launcher"]["status"] == "completed")
    if "export_verification" in evidence:
        seal = evidence["export_verification"]
        diagnostic_selection = [job["job_id"] for job in jobs.values() if job["cohort"] != "primary"]
        require(seal["manifest_sha256"] == evidence["manifest_sha256"] and
                seal["primary_verified"] == 1080 and seal["diagnostics_verified"] == 60
                and counts["primary", "terminal_jobs"] == 1080
                and sum(n for (cohort, state), n in counts.items() if state == "terminal_jobs"
                        and cohort != "primary") == 60
                and seal["selected_diagnostics_verified"]
                and seal["diagnostic_selection_sha256"] == hashlib.sha256(
                    json.dumps(diagnostic_selection).encode()).hexdigest()
                and seal["primary_predictions_verified"] == counts["primary", "completed"]
                and seal["diagnostic_predictions_verified"] == sum(n for (cohort, state), n in counts.items()
                                                                   if state == "completed" and cohort != "primary")
                and seal["archive_seals_sha256"] == hashlib.sha256(json.dumps(archive_seals).encode()).hexdigest(),
                "Public transfers do not reproduce the verified export seal")
    return {cohort: {state: counts[cohort, state] for state in
                     ("attempted_jobs", "terminal_jobs", "completed", "scored", "geometry_verified",
                      "audit_errors", "geometry_mismatches")}
            for cohort in ("primary", "bridge", "repeat7", "repeat42")}


def replay_public(evidence):
    from report_tco_six120_a40 import diagnostics, primary_comparisons, matched_execution

    first, recovered = defaultdict(dict), defaultdict(dict)
    started = set()
    jobs = {job["job_id"]: job for job in evidence["schedule"]}
    for attempt in evidence["attempts"]:
        job = jobs[attempt["id"]]
        arm = (job["arm"], job["lr"]), job["cohort"]
        if job["cohort"] == "primary":
            started.add(job["job_id"])
        score = attempt.get("score")
        if score and score["status"] == "scored":
            recovered[arm][job["slug"]] = dict(score, job=job)
            if attempt["attempt"] == "01":
                first[arm][job["slug"]] = recovered[arm][job["slug"]]
    rows = evidence["windows"]
    audit = matched_execution(recovered)
    pilot = {job["slug"] for job in jobs.values() if job["pilot"]}
    eligible = set(rows) if len(started) == 1080 else set(rows) - pilot
    eligible -= {item["slug"] for item in audit["mismatches"]
                 if item["control_cohort"] == item["peer_cohort"] == "primary"}
    completion = {slug for slug in eligible if rows[slug]["missing_local_pair"]}
    final = primary_comparisons(rows, recovered, eligible)
    independently_verify_primary(rows, recovered, final, eligible)
    historical = {int(steps): data for steps, data in evidence["historical_3080"].items()}
    return dict(first=primary_comparisons(rows, first, eligible), through_retry=final,
                prior_3080_completion_cohort=primary_comparisons(rows, recovered, completion),
                diagnostics=diagnostics(rows, recovered, (historical, evidence["historical_3080_source_sha256"])),
                coverage=replay_coverage(evidence), matched_execution=audit)


def replay_coverage(evidence):
    """Count public launcher outcomes independently of geometry aggregation."""
    jobs = {job["job_id"]: job for job in evidence["schedule"]}
    by_arm = defaultdict(list)
    for attempt in evidence["attempts"]:
        job = jobs[attempt["id"]]
        by_arm[job["cohort"], job["arm"], job["lr"]].append(attempt)
    for job in jobs.values():
        if job["cohort"] == "primary":
            by_arm.setdefault((job["cohort"], job["arm"], job["lr"]), [])
    output = {}
    for (cohort, arm, rate), attempts in by_arm.items():
        seen = {dataset: set() for dataset in DATASETS}
        first, all_scored = Counter(), Counter()
        status = Counter()
        for attempt in attempts:
            job = jobs[attempt["id"]]
            dataset = evidence["windows"][job["slug"]]["dataset"]
            seen[dataset].add(job["slug"])
            prefix = f"attempt_{attempt['attempt']}_"
            status[prefix + "attempted"] += 1
            status[prefix + attempt["launcher"]["status"]] += 1
            score_status = attempt.get("score", {}).get("status")
            if score_status:
                status[prefix + score_status] += 1
            if score_status == "scored":
                first[dataset] += int(attempt["attempt"] == "01")
                all_scored[dataset] += 1
        label = (arm if rate is None else f"{arm}@{rate:.4f}") + " " + cohort
        output[label] = dict(status, planned=120 if cohort == "primary" else 6, scored_first=sum(first.values()),
                             scored_through_retry=sum(all_scored.values()),
                             datasets={dataset: dict(attempted=len(seen[dataset]), first_scored=first[dataset],
                                                    recovered_scored=all_scored[dataset]) for dataset in DATASETS})
    return output


def verify_summary(actual, expected, path=()):
    """Compare discrete evidence exactly and allow round-off in percentage summaries only."""
    message = "Regenerated report differs at " + ".".join(map(str, path))
    require(type(actual) is type(expected), message)
    if isinstance(actual, dict):
        require(actual.keys() == expected.keys(), message)
        for key in expected:
            verify_summary(actual[key], expected[key], (*path, key))
    elif isinstance(actual, list):
        require(len(actual) == len(expected), message)
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            verify_summary(actual_item, expected_item, (*path, index))
    elif type(actual) is float:
        require(copysign(1., actual) == copysign(1., expected), message)
        field_path = path[:-1] if path and isinstance(path[-1], int) else path
        field = field_path[-1] if field_path else None
        if field in FLOAT_SUMMARY_FIELDS:
            require(isclose(actual, expected, abs_tol=REPLAY_ABSOLUTE_TOLERANCE,
                            rel_tol=REPLAY_RELATIVE_TOLERANCE), message)
        else:
            require(actual == expected, message)
    else:
        require(actual == expected, message)


def independently_verify_primary(rows, recovered, estimates, eligible):
    from report_tco_six120_a40 import ADAPTED, FROZEN, arm_name

    def dataset_value(window_values):
        windows_per_recording = Counter((site, recording) for site, recording, _ in window_values)
        recordings_per_site = Counter(site for site, _ in windows_per_recording)
        return fsum(value / (windows_per_recording[site, recording] * recordings_per_site[site] *
                             len(recordings_per_site)) for site, recording, value in window_values)

    def verify(a, b, a_head, b_head, name, sign):
        for endpoint in ENDPOINTS:
            effects = []
            for dataset in DATASETS:
                data = [[], []]
                for slug in sorted(set(a) & set(b) & eligible):
                    row = rows[slug]
                    if row["dataset"] != dataset:
                        continue
                    for values, arm, head in zip(data, (a, b), (a_head, b_head)):
                        values.append((row["site_group"], row["recording"], arm[slug]["geometry"][head][endpoint]))
                if data[0]:
                    effect = sign * 100 * (dataset_value(data[0]) / dataset_value(data[1]) - 1)
                    effects.append(effect)
                    source = estimates[name]["datasets"][dataset][endpoint]
                    require(isclose(effect, source["effect_percent"], rel_tol=1e-8, abs_tol=1e-8)
                            and source["matched_windows"] == len(data[0]), f"Independent effect differs for {name}")
            if len(effects) == len(DATASETS):
                source = estimates[name]["equal_dataset"][endpoint]
                require(isclose(fsum(effects) / len(effects), source["effect_percent"], rel_tol=1e-8, abs_tol=1e-8),
                        f"Independent macro effect differs for {name}")

    frozen = recovered[(FROZEN, "primary")]
    for arm in ADAPTED:
        candidate = recovered[arm, "primary"]
        for head in ("direct", "depth"):
            verify(candidate, frozen, "native", head, f"{arm_name(arm)} vs frozen {head}", -1)
        if arm[0].startswith("PackedStorage"):
            control = ("TCO" + arm[0][-2:], arm[1])
            verify(candidate, recovered[control, "primary"], "native", "native",
                   f"{arm_name(arm)} vs {arm_name(control)}", 1)


def high_rate_tco40_audit(evidence):
    """Attribute TCO40 error differences to datasets and windows on matched support."""
    jobs = {job["job_id"]: job for job in evidence["schedule"]}
    windows = evidence["windows"]
    scores = defaultdict(dict)
    for attempt in evidence["attempts"]:
        job, score = jobs[attempt["id"]], attempt.get("score", {})
        if job["cohort"] == "primary" and score.get("status") == "scored":
            scores[job["arm"], job["lr"]][job["slug"]] = score["geometry"]
    target = scores["TCO40", .001]
    comparisons = {}
    for name, control, head in (
        ("TCO40 at 0.0003", scores["TCO40", .0003], "native"),
        ("TCO10 at 0.001", scores["TCO10", .001], "native"),
        ("Frozen VGGT direct", scores["FrozenVGGT", None], "direct"),
        ("Frozen VGGT depth with predicted cameras", scores["FrozenVGGT", None], "depth"),
    ):
        matched = sorted(target.keys() & control.keys())
        datasets, cases = {}, {}
        for dataset in DATASETS:
            slugs = [slug for slug in matched if windows[slug]["dataset"] == dataset]
            group = {slug: (str(windows[slug]["site_group"]), windows[slug]["recording"]) for slug in slugs}
            windows_per_recording = Counter(group.values())
            recordings_per_site = Counter(site for site, _ in windows_per_recording)
            weights = {slug: 1 / (windows_per_recording[site, recording] * recordings_per_site[site]
                                  * len(recordings_per_site)) for slug, (site, recording) in group.items()}
            baseline = {endpoint: fsum(weights[slug] * control[slug][head][endpoint] for slug in slugs)
                        for endpoint in ENDPOINTS}
            worst, most_contribution = {}, {}
            for slug in slugs:
                cases[slug] = dict(dataset=dataset, endpoints={})
                for endpoint in ENDPOINTS:
                    high = target[slug]["native"][endpoint]
                    reference = control[slug][head][endpoint]
                    cases[slug]["endpoints"][endpoint] = dict(
                        high_rate_mm=high, comparator_mm=reference,
                        change_percent=100 * (high / reference - 1),
                        contribution_to_dataset_points=100 * weights[slug] * (high - reference) / baseline[endpoint],
                    )
            changes = {endpoint: fsum(cases[slug]["endpoints"][endpoint]["contribution_to_dataset_points"]
                                       for slug in slugs) for endpoint in ENDPOINTS} if slugs else {}
            for endpoint in changes:
                worst[endpoint] = max(slugs, key=lambda slug: cases[slug]["endpoints"][endpoint]["change_percent"])
                most_contribution[endpoint] = max(
                    slugs, key=lambda slug: cases[slug]["endpoints"][endpoint]["contribution_to_dataset_points"])
            wins = sum(all(cases[slug]["endpoints"][ep]["change_percent"] < 0 for ep in ENDPOINTS) for slug in slugs)
            losses = sum(all(cases[slug]["endpoints"][ep]["change_percent"] > 0 for ep in ENDPOINTS) for slug in slugs)
            datasets[dataset] = dict(windows=len(slugs), sites=len(recordings_per_site), both_improved=wins,
                                     both_worsened=losses, endpoint_change_percent=changes,
                                     worst_relative_window=worst, largest_weighted_error_increase=most_contribution)
        macro = {}
        if all(dataset["windows"] for dataset in datasets.values()):
            for endpoint in ENDPOINTS:
                changes = {name: data["endpoint_change_percent"][endpoint] for name, data in datasets.items()}
                worst = max(matched, key=lambda slug: cases[slug]["endpoints"][endpoint]["change_percent"])
                contribution = {slug: data["endpoints"][endpoint]["contribution_to_dataset_points"] / len(DATASETS)
                                for slug, data in cases.items()}
                largest = max(contribution, key=contribution.get)
                macro[endpoint] = dict(
                    change_percent=fsum(changes.values()) / len(DATASETS), worst_relative_window=worst,
                    worst_relative_change_percent=cases[worst]["endpoints"][endpoint]["change_percent"],
                    largest_weighted_error_increase_window=largest,
                    largest_weighted_error_increase_points=contribution[largest],
                    dataset_contributions_points={key: value / len(DATASETS) for key, value in changes.items()},
                )
        comparisons[name] = dict(matched_windows=len(matched), registered_windows=len(windows),
                                 both_improved=sum(item["both_improved"] for item in datasets.values()),
                                 both_worsened=sum(item["both_worsened"] for item in datasets.values()),
                                 equal_dataset=macro, datasets=datasets, windows=cases)
        if macro:
            comparisons[name]["sensitivity_leave_one_dataset_out"] = {
                excluded: {endpoint: fsum(datasets[dataset]["endpoint_change_percent"][endpoint]
                                          for dataset in DATASETS if dataset != excluded) / (len(DATASETS) - 1)
                           for endpoint in ENDPOINTS}
                for excluded in DATASETS}
    return dict(target="Standard TCO40 at 0.001", definitions="Positive changes mean larger errors. Every matched "
                "window contributes with weights for recording, physical site, and dataset.",
                comparisons=comparisons)


def write_release(destination, evidence, rebuilt, counts):
    require("export_verification" in evidence and
            sum(cohort["terminal_jobs"] for cohort in counts.values()) == 1140 and
            all(cohort["completed"] == cohort["scored"] == cohort["geometry_verified"]
                for cohort in counts.values()), "Wait for final archive verification and independent geometry replay")
    comparisons = rebuilt["through_retry"]
    attribution = high_rate_tco40_audit(evidence)
    publish(destination / "high_rate_tco40_audit.json", attribution)
    lines = ["# SIX120 A40 comparison", "",
             "The study used a single NVIDIA A40, six datasets, and 120 registered five-view windows. "
             "Standard TCO and PackedStorage used the same LoRA scope, update counts, camera priors, learning rates, "
             "and seed 7. Frozen VGGT used the RGB images and emitted both point maps from one forward pass.",
             "",
             "## Direct VGGT baseline", "",
             "Accuracy and completeness appear in that order. Positive gains mean lower error. Positive packed error "
             "changes mean higher error. The quality verdict requires both one-sided 95% upper bounds at or below 5%. "
             "Time and memory values average the paired geometric savings across datasets.",
             "",
             "| Updates | Learning rate | Standard gain % | Packed gain % | Packed error change % | "
             "95% upper bounds % | Both ≤5% | Warm / occupied / allocated saved % |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |"]

    def pair(values, field):
        return " / ".join(f"{values[metric][field]:+.2f}" for metric in ENDPOINTS)

    depth_rows, matched_counts, window_limits = [], set(), []
    for steps in (10, 40):
        for rate in ("0.0003", "0.0010"):
            standard, packed = f"TCO{steps}@{rate}", f"PackedStorage{steps}@{rate}"
            standard_direct = comparisons[f"{standard} vs frozen direct"]["equal_dataset"]
            packed_direct = comparisons[f"{packed} vs frozen direct"]["equal_dataset"]
            paired = comparisons[f"{packed} vs {standard}"]
            packed_vs_standard = paired["equal_dataset"]
            matched_counts.update(values["accuracy_mm"]["matched_windows"]
                                  for values in (standard_direct, packed_direct, packed_vs_standard))
            resources = " / ".join(f"{packed_vs_standard[key]['effect_percent']:.2f}"
                                   for key in ("scene_seconds", "occupied_seconds", "peak_allocated"))
            verdict = "Yes" if packed_vs_standard["both_upper_95_within_5pct"] else "No"
            lines.append(f"| {steps} | {rate.rstrip('0')} | {pair(standard_direct, 'effect_percent')} | "
                         f"{pair(packed_direct, 'effect_percent')} | {pair(packed_vs_standard, 'effect_percent')} | "
                         f"{pair(packed_vs_standard, 'one_sided_95_upper_percent')} | {verdict} | {resources} |")
            depth = [pair(comparisons[f"{arm} vs frozen depth"]["equal_dataset"], "effect_percent")
                     for arm in (standard, packed)]
            depth_rows.append(f"At {rate.rstrip('0')} for {steps} updates, standard gained **{depth[0]}%** "
                              f"and packed gained **{depth[1]}%**.")
            if rate == "0.0003":
                window_effects = {metric: {slug: effect for dataset in paired["datasets"].values()
                                           for slug, effect in dataset.get(metric, {}).get("window_effect_percent", {}).items()}
                                  for metric in ENDPOINTS}
                matched = set.intersection(*(set(effects) for effects in window_effects.values()))
                within = sum(all(effects[slug] <= 5 for effects in window_effects.values()) for slug in matched)
                window_limits.append(f"**{within}/{len(matched)}** windows at {steps} updates")
    matched_text = str(min(matched_counts)) if len(matched_counts) == 1 else f"{min(matched_counts)}–{max(matched_counts)}"
    lines.extend(["", f"Each comparison uses {matched_text} matched windows."])
    lines.extend(["", "At learning rate 0.0003, both errors stayed within the +5% limits on "
                  + " and ".join(window_limits) + "."])
    if (destination / "benchmark.png").is_file():
        lines.extend(["", "![Accuracy, completeness, warm time and memory in the SIX120 A40 comparison](benchmark.png)"])
    lines.extend(["", "## Frozen predicted-camera depth sensitivity", "",
                  "Accuracy and completeness gains in the same four configurations are shown below.", ""])
    lines.extend(f"- {row}" for row in depth_rows)

    low = attribution["comparisons"]["TCO40 at 0.0003"]
    high = attribution["comparisons"]["TCO10 at 0.001"]
    dataset_names = dict(argoverse2="Argoverse 2", arkitscenes="ARKitScenes", kitti="KITTI", scenenn="SceneNN",
                         sun3d="SUN3D", tum_rgbd="TUM RGB-D")
    lines.extend(["", "## Standard TCO40 at learning rate 0.001", "",
                  f"Against TCO40 at 0.0003, accuracy and completeness errors changed by "
                  f"**{pair(low['equal_dataset'], 'change_percent')}%**. Both improved on "
                  f"**{low['both_improved']}/{low['matched_windows']}** matched windows and both worsened on "
                  f"**{low['both_worsened']}/{low['matched_windows']}**. Against TCO10 at 0.001, the corresponding "
                  f"changes were **{pair(high['equal_dataset'], 'change_percent')}%** with both improving on "
                  f"**{high['both_improved']}/{high['matched_windows']}**.",
                  "",
                  "| Endpoint | Largest dataset increase vs 0.0003 | Worst relative window change | "
                  "Largest window contribution to macro change |",
                  "| --- | --- | --- | --- |"])
    for endpoint, label in zip(ENDPOINTS, ("Accuracy", "Completeness")):
        row = low["equal_dataset"][endpoint]
        largest_dataset = max(row["dataset_contributions_points"], key=row["dataset_contributions_points"].get)
        dataset_pct = low["datasets"][largest_dataset]["endpoint_change_percent"][endpoint]
        lines.append(f"| {label} | {dataset_names[largest_dataset]} {dataset_pct:+.2f}% | "
                     f"`{row['worst_relative_window']}` {row['worst_relative_change_percent']:+.2f}% | "
                     f"`{row['largest_weighted_error_increase_window']}` "
                     f"{row['largest_weighted_error_increase_points']:+.2f} pp |")
    largest_completeness = max(low["equal_dataset"]["completeness_mm"]["dataset_contributions_points"],
                               key=low["equal_dataset"]["completeness_mm"]["dataset_contributions_points"].get)
    sensitivity = low["sensitivity_leave_one_dataset_out"][largest_completeness]
    lines.extend(["", f"Leaving out {dataset_names[largest_completeness]} as a sensitivity check changed the "
                  f"high-versus-low-rate results to {sensitivity['accuracy_mm']:+.2f}% accuracy error and "
                  f"{sensitivity['completeness_mm']:+.2f}% completeness error.", "",
                  "The [rate audit](high_rate_tco40_audit.json) includes every matched window, both frozen "
                  "comparisons, and leave-one-dataset-out sensitivity.", "",
                  "## Coverage and verification", ""])

    primary = counts["primary"]
    scored_first = sum(v["scored_first"] for arm, v in rebuilt["coverage"].items() if arm.endswith(" primary"))
    diagnostics = sum(data["scored"] for cohort, data in counts.items() if cohort != "primary")
    unique_mismatches = sorted({item["slug"] for item in rebuilt["matched_execution"]["mismatches"]})
    repeat = rebuilt["diagnostics"]["comparisons"]["TCO10 repeated seed 7 vs primary seed 7"]["equal_dataset"]
    repeat_errors = " / ".join(f"{-repeat[metric]['effect_percent']:+.2f}" for metric in ENDPOINTS)
    lines.extend([
        f"Primary coverage was **{primary['scored']:,}/1,080** scores, with {scored_first:,} scored on first attempts. "
        f"Diagnostic coverage was **{diagnostics}/60** scores. The independent CPU replay verified every released "
        "score. The six-window pilot qualified both raster shapes and remains in the registered primary roster.",
        "",
        f"The LoRA initialization and view-order audit recorded {len(unique_mismatches)} windows with mismatches.",
        "",
        f"The six pilot repeats at learning rate 0.001 varied despite matching seeds, initial adapters, and view "
        f"orders. For TCO10, mean accuracy and completeness errors changed by **{repeat_errors}%** relative to "
        "the first fits on those six windows.",
        "",
        "Windows were weighted within recordings, recordings within physical sites, and datasets equally. "
        "Confidence bounds used 10,000 paired site bootstrap draws. Driving scores use measured LiDAR support.",
        "",
        "[Full scoring report](scoring_report.md) · [Rental receipt](rental.json) · "
        "[Per-window evidence and receipts](evidence.json.gz) · "
        "[Registered plan](../../docs/TCO_SIX120_A40_PLAN.md)",
        "",
        "```sh",
        "python scripts/audit_tco_six120_a40.py --rebuild regenerated_primary_summary.json",
        "```",
        "",
    ])
    temp = destination / ("README.md." + uuid4().hex + ".tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(destination / "README.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=PUBLIC / "evidence.json.gz")
    parser.add_argument("--report", type=Path, default=PUBLIC / "scoring_report.json")
    parser.add_argument("--rebuild", type=Path, help="Write regenerated primary summaries")
    parser.add_argument("--high-rate-audit", type=Path, help="Write TCO40 high-rate attribution on all matched support")
    parser.add_argument("--release", type=Path, help="Write the final release README and rate audit")
    args = parser.parse_args()
    with gzip.open(args.evidence, "rt", encoding="utf-8") as stream:
        evidence = json.load(stream)
    counts = validate_receipts(evidence)
    rebuilt = replay_public(evidence)
    if args.rebuild:
        publish(args.rebuild, rebuilt)
    if args.high_rate_audit:
        publish(args.high_rate_audit, high_rate_tco40_audit(evidence))
    if args.report.is_file():
        expected = read(args.report)
        require(expected["public_evidence_sha256"] == sha(args.evidence),
                "The report and evidence archive came from different snapshots")
        for key, value in rebuilt.items():
            require(key in expected, f"Missing regenerated report section {key}")
            verify_summary(value, expected[key], (key,))
    if args.release:
        write_release(args.release, evidence, rebuilt, counts)
    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
