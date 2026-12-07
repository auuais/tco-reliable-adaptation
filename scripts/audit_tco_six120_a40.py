"""Replay A40 scores on local CPU, and verify public evidence without private data."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from math import fsum, isclose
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=PUBLIC / "evidence.json.gz")
    parser.add_argument("--report", type=Path, default=PUBLIC / "scoring_report.json")
    parser.add_argument("--rebuild", type=Path, help="Write regenerated primary summaries")
    args = parser.parse_args()
    with gzip.open(args.evidence, "rt", encoding="utf-8") as stream:
        evidence = json.load(stream)
    counts = validate_receipts(evidence)
    rebuilt = replay_public(evidence)
    if args.rebuild:
        publish(args.rebuild, rebuilt)
    if args.report.is_file():
        expected = read(args.report)
        require(expected["public_evidence_sha256"] == sha(args.evidence),
                "The report and evidence archive came from different snapshots")
        require(all(expected[key] == value for key, value in rebuilt.items()), "Public metrics do not reproduce report")
    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
