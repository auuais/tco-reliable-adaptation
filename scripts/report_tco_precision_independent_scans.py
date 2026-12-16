"""Verify sealed Faro sources and reproduce the supplied-camera precision comparison."""

import argparse
from hashlib import sha256
import math
from pathlib import Path
from statistics import geometric_mean, median

import check_tco_precision_fresh_sites as independent
import report_tco_precision_fresh_sites as base
from report_tco_precision_fresh_sites import ROOT, digest, match, read, require, write


STUDY = "tco_precision_independent_scans_v1"
PUBLIC = ROOT / "results" / STUDY
MANIFEST = ROOT / "manifests" / (STUDY + ".json")
SCRATCH = Path("E:/ResearchData/TCO/runs") / STUDY


def sources(plan):
    lock_file = ROOT / plan["site_lock"]
    exposure_file = PUBLIC / "source_exposure.json"
    lock, exposure = read(lock_file), read(exposure_file)
    previous = read(ROOT / plan["historical_manifest"])
    old_lock = ROOT / previous["site_lock"]
    old_exposure = ROOT / "results" / previous["study"] / "source_exposure.json"
    require(lock["study"] == exposure["study"] == STUDY and exposure["anchor"] == plan["baseline_commit"]
            and lock["exposure_sha256"] == digest(exposure_file) and lock["plan_sha256"] == digest(ROOT / plan["protocol"])
            and lock["registration_sha256"] == digest(MANIFEST)
            and lock["scores_opened"] is lock["reference_payloads_opened"] is False
            and exposure["prior_precision_sites_sha256"] == digest(old_lock)
            and exposure["prior_precision_exposure_sha256"] == digest(old_exposure), "Source registration chain differs")
    panel = lock["arkitscenes"]
    prior = read(old_lock)["arkitscenes"]["windows"]
    denied = set(exposure["denied_arkit_groups"])
    require((set(read(old_exposure)["denied_arkit_groups"]) | {r["site_group"] for r in prior}) <= denied,
            "Historical physical groups escaped exclusion")

    def rank(group):
        return sha256(f"{STUDY}|arkitscenes|{group}".encode()).hexdigest()

    ordered = panel["ordered_publisher_groups"]
    windows = panel["windows"]
    chosen = {r["site_group"] for r in windows}
    require(len(set(ordered)) == len(ordered) == panel["publisher_groups"] and ordered == sorted(ordered, key=rank)
            and len(chosen) == len(windows) == plan["sites_per_domain"] and chosen.isdisjoint(denied)
            and panel["split"] == plan["source_splits"]["arkitscenes"] and panel["revision"] == plan["source_revision"]
            and panel["metadata"] == exposure["publisher_metadata"] and panel["reference_source"] == plan["reference_source"],
            "Publisher selection or provenance differs")
    ranks = [r["publisher_rank"] for r in windows]
    for r in panel["exclusions"]:
        require(r["reason"] and ordered[r["publisher_rank"] - 1] == r["group"], "Unexplained publisher bypass")
    require(ranks == sorted(ranks) and set(ordered[:max(ranks)]) == chosen | {r["group"] for r in panel["exclusions"]},
            "Source order or bypass ledger differs")
    seen_visits, seen_scans = set(exposure["prior_visits"]), set()
    seen_rgb = {h for r in prior for h in r["rgb_sha256"]}
    for i, row in enumerate(windows, start=1):
        g, frames = row["site_group"], row["frames"]
        visits, scans = (set(row["physical_group_linkage"][k]) for k in ("visits", "laser_scan_ids"))
        rgb = set(row["rgb_sha256"])
        require(row["site_rank"] == i and rank(g) == row["site_rank_sha256"] and ordered[row["publisher_rank"] - 1] == g
                and row["visit"] in visits and scans and visits.isdisjoint(seen_visits) and scans.isdisjoint(seen_scans)
                and len(rgb) == len(frames) == plan["views"] and rgb.isdisjoint(seen_rgb) and frames == sorted(set(frames)),
                f"Non-independent group, rank or imagery at {g}")
        limits = plan["source_selection"]
        require(limits["baseline_m"][0] <= row["baseline_m"] <= limits["baseline_m"][1]
                and row["dense_max_gap_ms"] <= limits["dense_max_adjacent_gap_ms"]
                and row["stride"] in limits["window_strides"], f"Window eligibility differs at {g}")
        for t, (lo, hi), w in zip(frames, row["pose_brackets_ms"], row["pose_interpolation_weights"], strict=True):
            require(lo <= t <= hi and hi - lo <= limits["max_pose_bracket_ms"]
                    and math.isclose(w, (t - lo) / (hi - lo) if hi > lo else 0.), f"Camera time mismatch at {g}/{t}")
        for names in row["members"].values():
            require([round(float(Path(n).stem.split("_")[-1]) * 1000) for n in names] == frames,
                    f"Member timestamp mismatch at {g}")
        seen_visits.update(visits)
        seen_scans.update(scans)
        seen_rgb.update(rgb)
    return windows


def registration(plan, windows):
    packet_path = ROOT / plan["source_packets"]
    packets = read(packet_path)
    pins = dict(registration_sha256=digest(MANIFEST), source_packets_sha256=digest(packet_path),
                site_lock_sha256=digest(ROOT / plan["site_lock"]), protocol_sha256=digest(ROOT / plan["protocol"]))
    require(packets["study"] == STUDY and packets["site_lock_sha256"] == packets["source_lock_sha256"] == pins["site_lock_sha256"]
            and packets["scores_opened"] is False and packets["rental_compute_usd"] == 0
            and packets["plan_sha256"] == pins["protocol_sha256"], "Prepared roster has different sources")
    roster = {}
    for row, window in zip(packets["rooms"], windows, strict=True):
        site = f"arkit__{window['visit']}__{window['video']}"
        require(site == row["slug"] and row["room"] == site.replace("__", "/") and row["raster"] == plan["raster_hw"]
                and row["dataset"] == "arkitscenes" and row["reference_source"] == plan["reference_source"]
                and all(row[key] == window[key] for key in ("split", "frames", "site_rank", "site_rank_sha256", "visit",
                                                            "video", "site_group")), f"Prepared roster differs at {site}")
        proof = read(PUBLIC / "packet_receipts" / f"arkitscenes_{row['visit']}.json")
        require(proof["room"] == row and proof["source_lock_sha256"] == pins["site_lock_sha256"]
                and proof["trajectory_sha256"] == window["trajectory_sha256"], f"Prepared packet differs at {site}")
        for asset, names in window["members"].items():
            hashes = proof["source_members_sha256"][asset]
            require(set(hashes) == set(names) and all(len(bytes.fromhex(hashes[n])) == 32 for n in names),
                    f"Invalid source hashes at {site}/{asset}")
            field = {"lowres_wide": "rgb_sha256", "lowres_wide_intrinsics": "calibration_sha256",
                     "wide_intrinsics": "wide_calibration_sha256"}.get(asset)
            if field:
                require([hashes[n] for n in names] == window[field], f"Changed input member at {site}/{asset}")
        for t, n, check in zip(row["frames"], row["reference_pixels_per_frame"], proof["reference_pixel_checks"], strict=True):
            require(check["frame"] == t and check["valid_pixels"] == n and 0 <= n <= math.prod(row["raster"])
                    and (check["native_inverse_projection_max_px"] <= .005 if n else check["native_inverse_projection_max_px"] is None),
                    f"Projection check differs at {site}/{t}")
        roster[site] = row
    verify_geometry(roster, windows, pins)
    replay = read(PUBLIC / "packet_rebuild_replay.json")
    cohort = replay["cohort_replay"]
    first = next(iter(roster.values()))
    require(replay["study"] == STUDY and replay["site"] == first["room"] and all(replay["checks"].values())
            and replay["receipt_sha256"] == digest(PUBLIC / "packet_receipts" / f"arkitscenes_{first['visit']}.json")
            and replay["model_npz_sha256"] == first["input_file_sha256"] and replay["reference_npz_sha256"] == first["reference_file_sha256"]
            and cohort["source_lock_sha256"] == pins["site_lock_sha256"] and cohort["published_roster_sha256"] == pins["source_packets_sha256"]
            and cohort["all_digests_matched"] and cohort["published_roster_and_receipts_preserved"]
            and cohort["sites"] == cohort["model_packets"] == cohort["reference_packets"] == cohort["matched_sealed_public_receipts"] == len(roster)
            and cohort["native_files"] == sum(1 + 3 * len(row["frames"]) for row in roster.values())
            and cohort["private_files_verified"] == cohort["native_files"] + 2 * len(roster),
            "Clean input rebuild differs from the published packets")
    return roster, pins


def verify_geometry(roster, windows, pins):
    """Bind the independent frame and directed-pair geometry checks to the public packets."""
    qa = PUBLIC / "geometry_qa"
    frames, adjacencies = [], []
    for (site, row), window in zip(roster.items(), windows, strict=True):
        receipt = read(qa / f"{row['site_rank']:02}_native.json")
        require(receipt["site"] == site and receipt["video"] == row["video"]
                and receipt["source_lock_sha256"] == pins["site_lock_sha256"]
                and receipt["model_sha256"] == row["input_file_sha256"]
                and receipt["reference_sha256"] == row["reference_file_sha256"], f"Geometry audit input differs at {site}")
        for t, bracket, n, checked in zip(row["frames"], window["pose_brackets_ms"], row["reference_pixels_per_frame"],
                                           receipt["frames"], strict=True):
            require(checked["time_ms"] == t and checked["trajectory_bracket_ms"] == sorted(set(bracket))
                    and checked["valid_pixels"] == n and checked["max_native_reprojection_px"] < .005
                    and checked["max_model_reprojection_px"] <= checked["model_bound_px"]
                    and checked["max_world_component_error_m"] <= 5e-6, f"Real geometry closure differs at {site}/{t}")
        expected = set(zip(row["frames"], row["frames"][1:]))
        both = expected | {(b, a) for a, b in expected}
        pairs = receipt["directed_adjacent"]
        require(len(pairs) == len(both) and {(p["source_ms"], p["target_ms"]) for p in pairs} == both,
                f"Neighbor visibility directions differ at {site}")
        frames.extend(receipt["frames"])
        adjacencies.extend(pairs)
    pixels = [f["valid_pixels"] for f in frames]
    residuals = [p["median_abs_mm"] for p in adjacencies if p["comparable"]]
    expected = dict(sites=len(roster), frames=len(frames), directed_pairs=len(adjacencies),
                    min_faro_model_pixels=min(pixels), max_faro_model_pixels=max(pixels),
                    comparable_native_samples=sum(p["comparable"] for p in adjacencies),
                    behind_50mm=sum(p["behind_50mm"] for p in adjacencies),
                    in_front_50mm=sum(p["in_front_50mm"] for p in adjacencies),
                    pairs_with_eligible_samples=len(residuals), pooled_median_of_pair_medians_mm=median(residuals) if residuals else None,
                    max_model_reprojection_px=max(f["max_model_reprojection_px"] for f in frames))
    match(expected, read(qa / "native_summary.json"), "native geometry audit")


def describe(evidence, result, plan, roster):
    """Add absolute units, direction and influence to the registered relative estimates."""
    readout = plan["primary_readout"]
    primary = result["readouts"][readout]
    admitted, _ = base.admit(evidence, plan, roster)
    endpoints = plan["endpoints"]
    sites = {site: row["change_pct"] for site, row in primary["by_site"].items() if row["change_pct"] is not None}
    data = dict(absolute_geometric_mean_mm={}, site_effects={}, seed_effects={})
    for arm in (*plan["arms"], "frozen"):
        by_site = []
        for site in sites:
            if arm == "frozen":
                rows = [admitted.get((site, 7, "frozen", "frozen"), {}).get(readout)]
            else:
                rows = [admitted[site, seed, "primary", arm][readout] for seed in plan["seeds"]]
            if all(rows):
                by_site.append([geometric_mean(r[key] for r in rows) for key in endpoints])
        data["absolute_geometric_mean_mm"][arm] = dict(
            sites=len(by_site), errors=[geometric_mean(col) for col in zip(*by_site, strict=True)] if by_site else None)
    intervals = primary["confidence"]
    data["upper_bounds_support_any_accuracy_gain_with_completeness_limit"] = (
        intervals is not None and intervals[endpoints[0]]["one_sided_95_upper_pct"] < 0
        and intervals[endpoints[1]]["one_sided_95_upper_pct"] <= plan["thresholds"]["completeness_error_percent"])
    for i, key in enumerate(endpoints):
        rows = [dict(site=site, change_pct=x[i]) for site, x in sites.items()]
        seeds = [dict(site=r["site"], seed=r["seed"], change_pct=r["change_pct"][i]) for r in primary["by_pair"]]
        for name, samples in (("site_effects", rows), ("seed_effects", seeds)):
            data[name][key] = dict(
                n=len(samples), improved=sum(r["change_pct"] < 0 for r in samples),
                improved_more_than_5_pct=sum(r["change_pct"] < -5 for r in samples),
                worsened_more_than_5_pct=sum(r["change_pct"] > 5 for r in samples),
                largest_increase=max(samples, key=lambda r: r["change_pct"]) if samples else None)
        omissions = primary["leave_one_site_out_change_pct"]
        if omissions:
            overall = primary["equal_domain_change_pct"][i]
            deleted = max(omissions, key=lambda site: abs(omissions[site][i] - overall))
            without = omissions[deleted][i]
            data["site_effects"][key]["most_influential_omission"] = dict(
                site=deleted, pooled_without_site_pct=without, shift_percentage_points=without - overall)
    return data


def verify_execution(evidence, plan, pins):
    """Require the same camera worker, evaluator, environment and checkpoint as the prior experiment."""
    previous = read(ROOT / plan["historical_manifest"])
    original = read(ROOT / "results" / previous["study"] / "fits.json")
    require(all(evidence[key] == value for key, value in pins.items())
            and evidence["model_image"] == original["model_image"] == plan["image"]
            and evidence["checkpoint_sha256"] == original["checkpoint_sha256"] == plan["checkpoint_sha256"]
            and evidence["upstream"] == original["upstream"] == plan["upstream"]
            and evidence["upstream_export_patch_sha256"] == original["upstream_export_patch_sha256"],
            "Evidence differs from the registered runtime")
    computational = {name: fingerprint for name, fingerprint in original["source_files"].items()
                     if name.startswith(("scripts/", "configs/"))}
    require(computational and all(evidence["source_files"].get(name) == value for name, value in computational.items())
            and evidence["score_source_files"] == original["score_source_files"], "Historical computation sources differ")
    for run in evidence["runs"].values():
        for attempt in run["attempts"]:
            if attempt["start_sha256"]:
                require(attempt["launch_commit"] == evidence["launch_commit"] and attempt["source_files"]
                        and all(evidence["source_files"].get(path) == fingerprint
                                for path, fingerprint in attempt["source_files"].items()), "Fit source or launch differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sources", "packets", "collect", "check"))
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--crosscheck", type=Path, help="Verify independent on-array remeasurements")
    parser.add_argument("--csv", type=Path, help="Export paired error values")
    args = parser.parse_args()
    plan = read(MANIFEST)
    windows = sources(plan)
    if args.action == "sources":
        print(f"Verified prospective source lock for {len(windows)} independent scan groups")
        return
    roster, pins = registration(plan, windows)
    if args.action == "packets":
        print(f"Verified {len(roster)} paired model and independent reference packets")
        return
    fits = PUBLIC / "fits.json"
    summary = PUBLIC / "geometry_summary.json"
    evidence = base.collect(args.scratch, plan, roster, pins) if args.action == "collect" else read(fits)
    verify_execution(evidence, plan, pins)
    result = base.analyze(evidence, plan, roster)
    result["supplied_camera_evidence"] = describe(evidence, result, plan, roster)
    independent.verify(evidence, result, plan, roster)
    if args.crosscheck:
        independent.verify_cloud_crosscheck(read(args.crosscheck), evidence, plan, roster)
    if args.action == "collect":
        write(fits, evidence)
        write(summary, result)
    else:
        match(result, read(summary), "independent_scans/geometry_summary")
    if args.csv:
        independent.export_seed_scores(args.csv, evidence, plan, roster)
    primary = result["readouts"][plan["primary_readout"]]
    print(f"{primary['matched_pairs']}/{primary['expected_pairs']} paired supplied-camera results; "
          f"robust practical confirmation = {primary['decision']['robust_confirmation']}")


if __name__ == "__main__":
    main()
