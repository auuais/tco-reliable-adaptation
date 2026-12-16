"""Check the public matched-pixel Faro/mobile bridge with the Python standard library."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean

from report_tco_precision_fresh_sites import match, require


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_precision_independent_scans_v1"
PUBLIC = ROOT / "results" / STUDY
QA = PUBLIC / "geometry_qa"
ENDPOINTS = ("accuracy_mm", "completeness_mm")
SENSORS = ("faro", "mobile")
SOURCE_SCRIPT = ROOT / "scripts" / "bridge_tco_independent_scan_geometry.py"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def source_records(plan, roster):
    locked = read(ROOT / plan["site_lock"])
    windows = {window["video"]: window for window in locked["arkitscenes"]["windows"]}
    checks = read(QA / "bridge_source_check.json")["sites"]
    checked = {record["site"]: record for record in checks}
    require(len(checked) == len(checks) == len(roster), "Bridge reverse-geometry roster differs")
    members = {}
    for site, row in roster.items():
        source = read(QA / f"{row['site_rank']:02}_bridge_source.json")
        require(source.pop("site") == site and source["video"] == row["video"]
                and source["frames_ms"] == row["frames"]
                and source["model_sha256"] == row["input_file_sha256"]
                and source["faro_reference_sha256"] == row["reference_file_sha256"],
                f"Bridge source identity differs at {site}")
        audit = checked[site]
        require(audit["video"] == row["video"], f"Bridge geometry identity differs at {site}")
        if source["status"] == "ready":
            archive = source["archive"]
            expected_url = ("https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/"
                            f"{row['split']}/{row['video']}/lowres_depth.zip")
            require(archive["url"] == expected_url and archive["bytes"] > 0 and archive["etag"]
                    and source["trajectory_sha256"] == windows[row["video"]]["trajectory_sha256"]
                    and sha(source["pair_sha256"]) and audit["pair_sha256"] == source["pair_sha256"],
                    f"Bridge publisher source pin differs at {site}")
            names = {}
            for name, member_sha in source["mobile_member_sha256"].items():
                stem = re.fullmatch(rf"{row['video']}_(\d+)\.(\d{{3}})\.png", Path(name).name)
                require(stem is not None and sha(member_sha), f"Invalid mobile member pin at {site}/{name}")
                names[int(stem[1]) * 1000 + int(stem[2])] = member_sha
            require(set(names) == set(row["frames"]) and len(source["mobile_member_sha256"]) == len(row["frames"]),
                    f"Mobile archive timestamps differ at {site}")
            support = source["valid_pixels_per_view"]
            require(support["faro"] == row["reference_pixels_per_frame"], f"Faro support differs at {site}")
            for time, faro, mobile, shared, frame in zip(row["frames"], support["faro"], support["mobile"],
                                                        support["shared"], audit["frames"], strict=True):
                require(type(shared) is int and type(mobile) is int and 0 <= mobile <= 192 * 256
                        and 0 <= shared <= min(faro, mobile)
                        and frame["time_ms"] == time and frame["shared_points"] == shared,
                        f"Bridge shared support differs at {site}/{time}")
                if shared:
                    for field, cap in (("max_native_reprojection_px", .002), ("max_model_reprojection_px", .502),
                                       ("max_axial_error_m", 5e-6)):
                        require(0 <= frame[field] <= cap, f"Bridge source geometry differs at {site}/{time}/{field}")
        else:
            require(source["status"] == audit["status"] == "missing", f"Unknown mobile source status at {site}")
        members[site] = source
    return members


def arm_scores(site, record, fits, plan):
    frozen_id = f"{site}_frozen"
    runs = fits["runs"]
    frozen = runs[frozen_id]
    available = {}
    if record["bridge"]["status"] != "ready" or "model" not in frozen:
        expected = "missing bridge source" if record["bridge"]["status"] != "ready" else "missing frozen anchor"
        require(record["scores"] == [] and record["status"] == expected, f"Missing bridge status differs at {site}")
        return available

    require(record["frozen_job_id"] == frozen_id and record["frozen_receipt_sha256"] == frozen["model_receipt_sha256"]
            and record["frozen_prediction_sha256"] == frozen["model"]["predictions_sha256"]
            and record["cpu_image"] == plan["image"] and record["torch_scorer_sources"] == fits["score_source_files"]
            and record["bridge_scorer_sha256"] == record["worker_source_sha256"] == hashlib.sha256(
                SOURCE_SCRIPT.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            f"Bridge worker or frozen anchor differs at {site}")
    wrapped = {"cpu_image", "raw_score_sha256", "torch_scorer_sources", "bridge_scorer_sha256"}
    raw = {key: value for key, value in record.items() if key not in wrapped}
    raw_sha = hashlib.sha256((json.dumps(raw, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    require(raw_sha == record["raw_score_sha256"], f"Raw CPU bridge score receipt differs at {site}")
    scale = record["frozen_depth_to_rig_scale"]
    if "normalization" in frozen:
        match(frozen["normalization"]["frozen_depth_to_rig_scale"], scale, f"{site}/frozen_scale")
    expected = {(arm, seed): runs[f"{site}_{seed}_original_{arm}"]
                for arm in plan["arms"] for seed in plan["seeds"]}
    admitted = {key for key, run in expected.items() if "model" in run}
    seen = set()
    for cell in record["scores"]:
        key = cell["arm"], cell["seed"]
        require(key in admitted and key not in seen, f"Unexpected or duplicate primary bridge cell at {site}/{key}")
        seen.add(key)
        run = expected[key]
        require(cell["job_id"] == run["job"]["id"] and run["role"] == "primary"
                and cell["model_receipt_sha256"] == run["model_receipt_sha256"]
                and cell["prediction_sha256"] == run["model"]["predictions_sha256"]
                and run["job"]["input_file_sha256"] == record["bridge"]["model_sha256"],
                f"Primary bridge model provenance differs at {site}/{key}")
        scores = cell["scores"]
        dense = run.get("scores", {}).get(plan["primary_readout"])
        if dense is not None:
            for field in ("median_adapted_to_frozen_ratio", "positive_finite_paired_pixels", "packet_pixels"):
                match(run["normalization"][field], cell["normalization"][field], f"{site}/{key}/{field}")
            require(bool(scores), f"Missing readable matched scores at {site}/{key}")
        if scores:
            require(set(scores) == set(SENSORS) and scale is not None, f"Bridge endpoints unavailable at {site}/{key}")
            valid_points = sum(record["bridge"]["valid_pixels_per_view"]["shared"])
            for sensor in SENSORS:
                scored = scores[sensor]
                require(scored["valid_points"] == valid_points and all(
                    math.isfinite(scored[name]) and scored[name] > 0 for name in (*ENDPOINTS, "align_scale")),
                    f"Bridge score or reference support differs at {site}/{key}/{sensor}")
            available[key] = cell
    require(seen == admitted, f"Bridge omitted admitted primary models at {site}")
    return available


def paired(stock, stable):
    return {endpoint: math.log(stable[endpoint] / stock[endpoint]) for endpoint in ENDPOINTS}


def log_average(rows):
    return {endpoint: fmean(row[endpoint] for row in rows) for endpoint in ENDPOINTS}


def percent(row):
    return {endpoint: 100 * math.expm1(value) for endpoint, value in row.items()}


def compare(plan, roster, fits, sources):
    sites, shared_panel, all_fits = [], [], {}
    for site, row in roster.items():
        path = QA / f"{row['site_rank']:02}_bridge_scores.json"
        record = read(path)
        source = sources[site]
        require(record["bridge"] == source, f"Bridge score opened a different reference at {site}")
        available = arm_scores(site, record, fits, plan)
        all_fits[site] = (path, available)
        seeds = [seed for seed in plan["seeds"] if all((arm, seed) in available for arm in plan["arms"])]
        item = dict(video=row["video"], paired_seeds=seeds, site_score_sha256=digest(path),
                    received_primary_fits=len(record["scores"]), reference_support=source.get("valid_pixels_per_view"),
                    unavailable=record.get("status"), unavailable_primary_cells=[
                        dict(arm=arm, seed=seed) for seed in plan["seeds"] for arm in plan["arms"]
                        if (arm, seed) not in available])
        effects = {seed: {sensor: paired(available["stock", seed]["scores"][sensor],
                                          available["stable", seed]["scores"][sensor]) for sensor in SENSORS}
                   for seed in seeds}
        if seeds:
            item["paired_seed_error_percent"] = [
                dict(seed=seed, **{sensor: percent(effects[seed][sensor]) for sensor in SENSORS}) for seed in seeds
            ]
            item["sensor_log_ratio"] = {sensor: log_average([effects[seed][sensor] for seed in seeds]) for sensor in SENSORS}
        sites.append(item)
        dense = {}
        for seed in seeds:
            scores = [fits["runs"][f"{site}_{seed}_original_{arm}"].get("scores", {}).get(plan["primary_readout"])
                      for arm in plan["arms"]]
            if all(scores):
                dense[seed] = paired(*scores)
        if dense:
            same = [{"dense_faro": dense[seed], "sparse_faro": effects[seed]["faro"],
                     "sparse_mobile": effects[seed]["mobile"]} for seed in dense]
            alts = {target: log_average([fit[target] for fit in same]) for target in same[0]}
            shared_panel.append(dict(site=site, seeds=list(dense), log_effect=alts,
                                     stable_vs_stock_error_percent={target: percent(metrics)
                                                                    for target, metrics in alts.items()}))
    included = [site for site in sites if site["paired_seeds"]]
    summary = dict(registered_sites=len(roster), matched_sites=len(included),
                   all_three_seed_sites=sum(len(site["paired_seeds"]) == len(plan["seeds"]) for site in included),
                   matched_primary_fits=2 * sum(len(site["paired_seeds"]) for site in included),
                   required_primary_fits=plan["primary_fits"], sites=sites,
                   stable_vs_stock_error_percent={
                       sensor: percent(log_average([site["sensor_log_ratio"][sensor] for site in included]))
                       for sensor in SENSORS
                   } if included else {})
    for key, sensor in (("common", "shared"), ("faro", "faro"), ("mobile", "mobile")):
        summary[f"{key}_support_pixels"] = sum(sum(site["reference_support"][sensor]) for site in included)
    match(summary, read(QA / "bridge_summary.json"), "bridge_summary")
    result = dict(study=STUDY, sites=shared_panel, eligible_sites=len(roster),
                  paired_sites=len(shared_panel), paired_primary_fits=2 * sum(len(site["seeds"]) for site in shared_panel))
    if shared_panel:
        effect = {target: percent(log_average([site["log_effect"][target] for site in shared_panel]))
                  for target in shared_panel[0]["log_effect"]}
        result["stable_vs_stock_error_percent"] = effect
        result["percentage_point_differences"] = {
            label: {metric: effect[second][metric] - effect[first][metric] for metric in ENDPOINTS}
            for label, first, second in (
                ("sparse_minus_dense_faro", "dense_faro", "sparse_faro"),
                ("mobile_minus_faro_on_sparse_support", "sparse_faro", "sparse_mobile"))
        }
    return result, all_fits


def replay(all_fits):
    replay = read(QA / "bridge_numerical_check.json")
    expected = next((site for site, (_, cells) in all_fits.items()
                     if all((arm, 7) in cells for arm in ("stock", "stable"))), None)
    require(expected is not None and replay["site"] == expected and replay["tolerance_mm"] == .0001,
            "Replay did not use the first eligible seed-7 pair")
    path, cells = all_fits[expected]
    require(replay["source_result_sha256"] == digest(path) and sha(replay["replay_result_sha256"]),
            "Replay receipt pin differs")
    seen = set()
    for row in replay["evaluations"]:
        key = row["arm"], row["sensor"]
        require(key not in seen and row["seed"] == 7 and row["sensor"] in SENSORS,
                "Unexpected bridge replay evaluation")
        seen.add(key)
        cell = cells[row["arm"], row["seed"]]
        scored = cell["scores"][row["sensor"]]
        require(row["prediction_sha256"] == cell["prediction_sha256"]
                and row["model_receipt_sha256"] == cell["model_receipt_sha256"]
                and row["valid_points"] == scored["valid_points"], "Replay used a different fit or support")
        for endpoint in ENDPOINTS:
            require(row["original_mm"][endpoint] == scored[endpoint], f"Original replay endpoint differs: {endpoint}")
            delta = abs(row["replay_mm"][endpoint] - scored[endpoint])
            require(delta == row["absolute_error_mm"][endpoint] <= replay["tolerance_mm"],
                    f"Numerical replay failed at {key}/{endpoint}")
    require(seen == {(arm, sensor) for arm in ("stock", "stable") for sensor in SENSORS}, "Incomplete paired replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sources", "collect", "check"))
    args = parser.parse_args()
    path = ROOT / "manifests" / f"{STUDY}.json"
    plan = read(path)
    require(plan["study"] == STUDY and plan["arms"] == ["stock", "stable"], "Unexpected bridge registration")
    packets = ROOT / plan["source_packets"]
    roster = {row["slug"]: row for row in sorted(read(packets)["rooms"], key=lambda row: row["site_rank"])}
    require(len(roster) == plan["sites_per_domain"], "Bridge roster size differs from registered sites")
    sources = source_records(plan, roster)
    if args.action == "sources":
        print(f"Checked mobile bridge sourcing and original sample geometry for {len(sources)} sites")
        return
    fits = read(PUBLIC / "fits.json")
    require(fits["registration_sha256"] == digest(path) and fits["source_packets_sha256"] == digest(packets)
            and fits["site_lock_sha256"] == digest(ROOT / plan["site_lock"]), "Bridge's released fits use a different panel")
    result, all_fits = compare(plan, roster, fits, sources)
    replay(all_fits)
    comparison = QA / "bridge_comparison.json"
    if args.action == "collect":
        comparison.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        match(result, read(comparison), "dense and sparse matched-panel comparison")
    print(f"Checked bridge scores and paired numerical replay for {result['paired_sites']} dense/sparse matched sites")


if __name__ == "__main__":
    main()
