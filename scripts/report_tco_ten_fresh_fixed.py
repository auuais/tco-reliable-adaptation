"""Publish the sealed two-cohort Full10/PackedStorage10 comparison."""
import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import mean, median

from report_tco_fixed_camera_cache import DRAWS, DRAW_SEED, ERRORS, RESOURCES, add, comparison, require, room_key
from report_tco_frontier_confirmation import independent_bounds
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_ten_fresh_fixed_v1"
REGISTER = ROOT / "manifests" / (STUDY + ".json")
PUBLIC = ROOT / "results" / STUDY
OUTLIER_RULES = ROOT / "docs/TCO_TEN_OUTLIER_RULES.md"
ENDPOINTS = ("supplied", "native")
CONTROL, CANDIDATE = "Full10", "PackedStorage10"
FIELDS = ERRORS + RESOURCES
OCCUPIED = "occupied_seconds"
EXPOSURE = {
    "arkit": ("fresh_arkit_exposure.json", "fresh_arkit_geometry_audit.json", "ARKitScenes Validation", "mobile LiDAR"),
    "hypersim": ("fresh_hypersim_scientific_exposure.json", "fresh_hypersim_geometry_audit.json", "Hypersim test", "publisher floating-point range"),
}


def effects(index, mapping, endpoint, metrics):
    left, right = f"{CANDIDATE}/{endpoint}", f"{CONTROL}/{endpoint}"
    available = {room: [seed for seed in seeds if (room, left, seed) in index and (room, right, seed) in index]
                 for room, seeds in mapping.items()}
    observed = comparison(index, {room: seeds for room, seeds in available.items() if seeds}, left, right, metrics)
    observed.update(registered_sites=len(mapping), registered_pairs=sum(map(len, mapping.values())),
                    observed_pairs=sum(map(len, available.values())), observed_seeds=available,
                    full_cohort=available == mapping)
    if observed["full_cohort"]:
        direct = independent_bounds(index, mapping, left, right, metrics, DRAWS)
        for field, value in direct.items():
            require(all(math.isclose(value[a], observed["metrics"][field][b], rel_tol=1e-12)
                        for a, b in (("point", "ratio"), ("upper", "upper_95"))), "Independent bootstrap disagrees")
    return observed


def timing_without_retries(index, mapping, endpoint):
    values, covered = {}, 0
    for room, seeds in mapping.items():
        pairs = []
        for seed in seeds:
            a, b = (index.get((room, f"{arm}/{endpoint}", seed)) for arm in (CANDIDATE, CONTROL))
            if a and b and a["allocation_retries"] == b["allocation_retries"] == 0:
                pairs.append((a["scene_seconds"], b["scene_seconds"]))
        if pairs:
            candidate, control = (median(side) for side in zip(*pairs))
            values[room] = dict(pairs=len(pairs), candidate_seconds=candidate, control_seconds=control,
                                ratio=candidate / control)
            covered += len(pairs)
    return dict(paired_seeds=covered, sites=len(values), per_site=values,
                equal_site_ratio=mean(v["ratio"] for v in values.values()) if values else None)


def flags_for(fields, ratios, room, endpoint, seed=None):
    flags = []
    for field in fields:
        ratio = ratios[field]
        flagged = (ratio > 1.05) if field in ERRORS else (ratio >= 1)
        if flagged:
            flags.append(dict(room=room, seed=seed, endpoint=endpoint, field=field, ratio=ratio))
    return flags


def flags(index, endpoint, summary, fields):
    out = []
    for room, seeds in summary["observed_seeds"].items():
        for seed in seeds:
            a, b = (index[(room, f"{arm}/{endpoint}", seed)] for arm in (CANDIDATE, CONTROL))
            out.extend(flags_for(fields, {field: a[field] / b[field] for field in fields}, room, endpoint, seed))
        if seeds:
            out.extend(flags_for(fields, {field: summary["per_room"][room][field]["ratio"] for field in fields}, room, endpoint))
    return out


def dataset_exposure(cohort, specs):
    audit_name, geometry_name, name, source = EXPOSURE[cohort]
    directory = ROOT / "results/tco_frontier_v1"
    audit = read(directory / audit_name)
    if cohort == "arkit":
        require(not ({r["visit"] for r in specs} & set(audit["excluded_visits"])), "Previously exposed ARKitScenes visit")
        scope = "Six distinct publisher visits. Building independence is unknown."
    else:
        scene_ids = {r["room"].split("/")[1] for r in specs}
        require(not (scene_ids & set(audit["prior_scene_ids"])), "Previously exposed Hypersim scene")
        scope = "Six different publisher scene-ID prefixes. Loader qualification used a disjoint training scene."
    return dict(name=name, reference=source, prior_audit=audit_name, prior_audit_sha256=sha(directory / audit_name),
                geometry_audit=geometry_name, geometry_audit_sha256=sha(directory / geometry_name), scope=scope)


def analyze(reg, predictions, scores, occupied):
    jobs = {j["id"]: j for j in reg["jobs"]}
    terminal = {case["id"]: case for case in predictions["cases"]}
    require(len(jobs) == len(terminal) == len(predictions["cases"]) == predictions["registered"] == 72
            and jobs.keys() == terminal.keys(), "All 72 terminal cases are required")
    require(sum(t["status"] == "completed" for t in terminal.values()) == predictions["completed"],
            "Seal completion count disagrees")
    require(all(len(t["attempts"]) == 1 and t["attempts"][0]["status"] == t["status"] for t in terminal.values()),
            "Each fresh opportunity must have exactly one sealed attempt")
    index, occupied_index, seen, signature, schedules = {}, {}, {}, {}, {}
    identity = ("dataset", "room", "cohort", "arm", "steps", "seed", "frames", "input_sha256", "reference_sha256")
    for row in scores["rows"]:
        identifier = row["id"]
        j, case = jobs[identifier], terminal[identifier]
        require(all(row.get(k) == j[k] for k in identity) and row["status"] == case["status"] and
                row["attempts"] == case["attempts"], "Score row does not match sealed job and attempt")
        endpoints = seen.setdefault(identifier, set())
        endpoint = row["readout"]
        require(endpoint not in endpoints and endpoint in ENDPOINTS, "Unexpected or duplicate endpoint")
        endpoints.add(endpoint)
        if row["status"] != "completed":
            require(endpoint == "native", "Unexpected terminal placeholder")
            continue
        require(row["completed_adam_updates"] == j["steps"] == 10 and row["site_group"] == j["site_group"] and
                all(math.isfinite(row[k]) and row[k] > 0 for k in FIELDS), "Incomplete or invalid scored endpoint")
        hashes = (("model_receipt_sha256", "receipt_sha256"), ("predictions_sha256", "predictions_sha256"),
                  ("readouts_sha256", "readouts_sha256"))
        require(all(row[a] == case[b] for a, b in hashes), "Score detached from sealed prediction")
        key = room_key(j)
        values = (row["input_sha256"], row["reference_sha256"], tuple(row["frames"]), row["protocol"],
                  row["valid_points"], row["emitted_points"])
        require(0 < row["valid_points"] <= row["emitted_points"] == 5 * math.prod(j["raster"]) and
                signature.setdefault(key, values) == values, "Reference support, raster or scoring protocol differs")
        order = row["view_permutations"]
        require(len(order) == 10 and all(sorted(v) == list(range(5)) for v in order) and
                schedules.setdefault((key, row["seed"]), order) == order, "Matched renderer schedules differ")
        add(index, row, endpoint)
        if endpoint == "supplied" and identifier in occupied:
            add(occupied_index, {**row, OCCUPIED: occupied[identifier][OCCUPIED]}, "occupied")

    cohorts = {}
    for cohort, specs in reg["rooms"].items():
        require(len(specs) == len({r["site_group"] for r in specs}) == 6, "Duplicate or missing independent site")
        mapping = {room_key(r): reg["seeds"] for r in specs}
        ids = [i for i, j in jobs.items() if j["cohort"] == cohort]
        require(len(ids) == 36, "Incorrect per-cohort count")
        errors = []
        for i in ids:
            t = terminal[i]
            if t["status"] != "completed":
                errors.append(dict(id=i, kind="missing_surface", status=t["status"], attempts=len(t["attempts"])))
            else:
                for key in ENDPOINTS:
                    if key not in seen.get(i, ()):
                        errors.append(dict(id=i, kind="missing_endpoint", endpoint=key))
            if i not in occupied:
                errors.append(dict(id=i, kind="missing_occupancy_receipt"))
            elif occupied[i]["overrun_seconds"] > 0:
                errors.append(dict(id=i, kind="occupied_overrun", seconds=occupied[i]["overrun_seconds"]))
        summaries = {ep: effects(index, mapping, ep, FIELDS) for ep in ENDPOINTS}
        summaries["occupied"] = effects(occupied_index, mapping, "occupied", (OCCUPIED,))
        outliers, retry_free, rescores = [], {}, {}
        for endpoint in ENDPOINTS:
            outliers.extend(flags(index, endpoint, summaries[endpoint], FIELDS))
            retry_free[endpoint] = timing_without_retries(index, mapping, endpoint)
            for arm in (CONTROL, CANDIDATE):
                rescores[f"{arm}/{endpoint}"] = sorted(r["id"] for (site, ep, _), r in index.items()
                    if site in mapping and ep == f"{arm}/{endpoint}" and
                    0 <= r.get("independent_rescore_max_abs_mm", math.inf) <= .0001)
        outliers.extend(flags(occupied_index, "occupied", summaries["occupied"], (OCCUPIED,)))
        all_scores = all(summaries[ep]["full_cohort"] for ep in ENDPOINTS)
        main = summaries["supplied"]["metrics"]
        gates = {}
        for field in ERRORS + RESOURCES[:2]:
            if not all_scores or not all(rescores.values()):
                gates[field] = "incomplete"
                continue
            point, upper = main[field]["ratio"], main[field]["upper_95"]
            if field in ERRORS:
                gates[field] = "point_miss" if point > 1.05 else "inconclusive" if upper > 1.05 else "pass"
            else:
                gates[field] = "pass" if point < 1 else "point_miss"
        costs = {}
        for arm in (CONTROL, CANDIDATE):
            arm_ids = [i for i in ids if jobs[i]["arm"] == arm]
            seen_occupancy = [occupied[i] for i in arm_ids if i in occupied]
            native = [r for (site, ep, _), r in index.items() if site in mapping and ep == f"{arm}/native"]
            costs[arm] = dict(registered=len(arm_ids), status=dict(Counter(terminal[i]["status"] for i in arm_ids)),
                              scored_supplied=sum("supplied" in seen.get(i, ()) and terminal[i]["status"] == "completed"
                                                  for i in arm_ids),
                              recorded_occupancies=len(seen_occupancy), occupied_seconds=sum(r[OCCUPIED] for r in seen_occupancy),
                              delivered_within_deadline=sum(r["delivered_within_600s"] for r in seen_occupancy),
                              attempts=sum(len(terminal[i]["attempts"]) for i in arm_ids),
                              scored_allocator_retries=sum(r["allocation_retries"] for r in native),
                              scored_allocator_ooms=sum(r["oom_count"] for r in native))
        state = next((v for v in ("incomplete", "point_miss", "inconclusive") if v in gates.values()), "pass")
        cohorts[cohort] = dict(exposure=dataset_exposure(cohort, specs), registered_sites=len(specs),
            registered_jobs=len(ids), scores=summaries, cost=costs, retry_free_warm=retry_free, outliers=outliers,
            coverage_flags=errors, rescores=rescores, gates=gates, verdict=state,
            observed_support={room: dict(valid_points=signature[room][-2], emitted_points=signature[room][-1])
                              for room in mapping if room in signature})
    return dict(study=STUDY, bootstrap_draws=DRAWS, bootstrap_seed=DRAW_SEED, cohorts=cohorts,
                two_dataset_pass=all(c["verdict"] == "pass" for c in cohorts.values()), rental_compute_usd=0)


def pct(ratio):
    return f"{100 * (ratio - 1):+.2f}%"


def markdown(result):
    lines = ["# Five-view surface reconstruction after ten updates", "",
             "Full10 and PackedStorage10 used identical frames and update budgets on the local RTX 3080. "
             "Supplied readout uses the same publisher cameras and each model’s own final depth multiplier. "
             "The evaluator compares reconstructed and reference surfaces after similarity alignment and rigid ICP.", ""]
    for cohort in result["cohorts"].values():
        exposure = cohort["exposure"]
        lines.extend([f'## {exposure["name"]}', "", f'**Decision:** {cohort["verdict"].replace("_", " ")}. '
            f'{cohort["registered_sites"]} sites and {cohort["registered_jobs"]} registered runs. '
            f'{exposure["scope"]} Reference surfaces come from {exposure["reference"]}. '
            f'[Exposure audit](../tco_frontier_v1/{exposure["prior_audit"]}) · '
            f'[Geometry audit](../tco_frontier_v1/{exposure["geometry_audit"]})', "",
            "| Endpoint | Pairs | Accuracy, Full → Packed (mm) | Change (95% upper) | Completeness, Full → Packed (mm) | Change (95% upper) |",
            "|---|---:|---:|---:|---:|---:|"])
        for ep in ENDPOINTS:
            s = cohort["scores"][ep]
            cells = [ep, f'{s["observed_pairs"]}/{s["registered_pairs"]}']
            for field in ERRORS:
                v = s["metrics"].get(field)
                cells += [f'{v["equal_room_control"]:.2f} → {v["equal_room_candidate"]:.2f}',
                          f'{pct(v["ratio"])} ({pct(v["upper_95"])})'] if v else ["—", "—"]
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "| Measurement | Supplied Packed/Full (95% upper) | Native Packed/Full (95% upper) |",
                      "|---|---:|---:|"])
        for field, label in zip(RESOURCES, ("Warm scene time", "Peak live allocation", "Peak reserved allocation", "Cold scene time")):
            cells = [label]
            for ep in ENDPOINTS:
                value = cohort["scores"][ep]["metrics"].get(field)
                cells.append(f'{value["ratio"]:.3f} ({value["upper_95"]:.3f})' if value else "—")
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "| Arm | Scored surfaces | Delivered within 600 s | Total occupied min | Scored allocator retries |",
                      "|---|---:|---:|---:|---:|"])
        for arm, row in cohort["cost"].items():
            lines.append(f'| {arm} | {row["scored_supplied"]}/{row["registered"]} | '
                         f'{row["delivered_within_deadline"]}/{row["registered"]} | {row["occupied_seconds"]/60:.2f} | '
                         f'{row["scored_allocator_retries"]} |')
        occupied = cohort["scores"]["occupied"]["metrics"].get(OCCUPIED)
        if occupied:
            lines.extend(["", f'For matched completed cases, the occupied-time ratio was {occupied["ratio"]:.3f}.'])
        retry = cohort["retry_free_warm"]["supplied"]
        if retry["paired_seeds"]:
            lines.extend(["", f'The supplied warm-time ratio was {retry["equal_site_ratio"]:.3f} across '
                f'{retry["paired_seeds"]} retry-free pairs in {retry["sites"]} sites.'])
        else:
            lines.extend(["", "Zero matched pairs were retry-free in both arms. Warm-time ratios include allocation retries."])
        site_flags = [f'{x["room"].split("/", 1)[1]} {x["field"].replace("_mm", "")} {pct(x["ratio"])}'
                      for x in cohort["outliers"] if x["seed"] is None and x["endpoint"] == "supplied" and x["field"] in ERRORS]
        if site_flags:
            lines.extend(["", "Supplied surface errors above +5% by site: " + ", ".join(site_flags) + "."])
        if cohort["coverage_flags"]:
            lines.extend(["", f'{len(cohort["coverage_flags"])} coverage or occupied-time flags appear in the result ledger.'])
        lines.append("")
    lines.append("Both datasets have missing surfaces. The paired estimates and their bounds apply to the observed pairs. "
                 "The quality decision uses the paired point estimates and one-sided 95% upper bounds against +5%. "
                 "The resource decision uses the warm scene-time and peak live-allocation point estimates. "
                 "Each site contributes a matched-seed median. The relative effect gives sites equal weight. "
                 "Absolute distances average the site medians. [Prospective outlier rules](../../docs/TCO_TEN_OUTLIER_RULES.md)")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    prediction_file = PUBLIC / "sealed_model_predictions.json"
    score_file = PUBLIC / "fresh_rows.json"
    committed(REGISTER, OUTLIER_RULES, Path(__file__), prediction_file)
    reg, predictions, rows = map(read, (REGISTER, prediction_file, score_file))
    require(predictions["roster_sha256"] == predictions["nominee_sha256"] == rows["roster_sha256"] ==
            rows["nominee_sha256"] == sha(REGISTER) and rows["predictions_sha256"] == sha(prediction_file),
            "Scored rows detached from committed global seal or registration")
    occupied = {}
    for case in predictions["cases"]:
        identifier = case["id"]
        receipt = case.get("occupied")
        if receipt:
            wall = receipt[OCCUPIED]
            raw_status = "completed" if case["status"] == "deadline_overrun" else case["status"]
            require(receipt["id"] == identifier and receipt["status"] == raw_status and wall > 0 and
                    receipt["delivered_within_600s"] == (case["status"] == "completed" and wall <= 600) and
                    math.isclose(receipt["overrun_seconds"], max(0, wall - 600)), "Invalid occupation receipt")
            occupied[identifier] = receipt
    result = analyze(reg, predictions, rows, occupied)
    result.update(roster_sha256=sha(REGISTER), predictions_sha256=sha(prediction_file), row_sha256=sha(score_file),
                  outlier_rules_sha256=sha(OUTLIER_RULES))
    document, record = PUBLIC / "fresh_verdict.md", PUBLIC / "fresh_verdict.json"
    if args.verify:
        require(read(record) == result and document.read_text(encoding="utf-8") == markdown(result), "Published report differs")
    else:
        seal(record, result)
        if document.is_file():
            require(document.read_text(encoding="utf-8") == markdown(result), "Published Markdown differs")
        else:
            document.write_text(markdown(result), encoding="utf-8")
    print({k: v["verdict"] for k, v in result["cohorts"].items()})


if __name__ == "__main__":
    main()
