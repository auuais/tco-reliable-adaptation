"""Collect and summarize the registered fresh-site precision experiment on CPU."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import fmean, median, variance


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_precision_fresh_sites_v1"
PUBLIC = ROOT / "results" / STUDY
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
SCRATCH = Path("E:/ResearchData/TCO/runs") / STUDY
DOMAINS = ("hypersim", "arkitscenes")
ARMS = ("stock", "stable")
METRICS = ("accuracy_mm", "completeness_mm")
READOUTS = ("native", "full_supplied_normalized", "full_supplied_frozen_scale", "full_supplied_raw")
TARGETS = (-5, 5)
JOB_INPUT_FIELDS = ("slug", "room", "dataset", "frames", "raster", "input_sha256", "input_file_sha256")
INPUT_ARRAYS = ("rgb", "intrinsics", "original_w2c", "transformed_w2c_fp64", "model_w2c", "relative_c2w_fp64")
SCORE_FIELDS = (*METRICS, "valid_points", "align_scale")
MODEL_FIELDS = (
    "input_sha256", "predictions_sha256", "readouts_sha256", "model_input_array_sha256",
    "completed_adam_updates", "lora_initial_sha256", "lora_final_sha256", "view_schedule_sha256",
    "lora_gradients_sha256", "pose_boundaries_sha256", "rank", "alpha", "lora_lr", "scene_seconds",
    "peak_allocated", "peak_reserved", "cap_mib", "allocation_retries", "oom_count", "runtime",
    "rental_compute_usd", "supplied_peak_allocated", "supplied_peak_reserved",
    "fp64_relative_pose_max_translation_difference_m", "retained_taps", "raster_shape",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match(expected, actual, where):
    """Compare a published JSON tree with tolerance limited to floating-point values."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), f"Different keys at {where}")
        for key, value in expected.items():
            match(value, actual[key], f"{where}/{key}")
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Different array at {where}")
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            match(left, right, f"{where}/{index}")
    elif type(expected) is float:
        # Different Python builds can round the last places of the same calculation differently.
        require(type(actual) is float and math.isclose(expected, actual, rel_tol=2e-10, abs_tol=2e-10),
                f"{where}: recomputed {expected}, published {actual}")
    else:
        require(type(actual) is type(expected) and expected == actual,
                f"{where}: recomputed {expected!r}, published {actual!r}")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def columns(rows):
    return zip(*rows, strict=True)


def pct(log_ratios):
    return [100 * math.expm1(value) for value in log_ratios]


def average(rows):
    return tuple(map(fmean, columns(rows)))


def grouped(rows, roster, domains):
    return {domain: [values for site, values in rows.items() if roster[site]["dataset"] == domain]
            for domain in domains}


def balanced(groups):
    return average(average(group) for group in groups.values()) if all(groups.values()) else None


def ratios(candidate, reference):
    require(candidate["valid_points"] == reference["valid_points"], "Compared scores have different mask support")
    return tuple(math.log(candidate[key] / reference[key]) for key in METRICS)


def t_critical(probability, degrees):
    """Invert Student's t CDF using the bounded angular form of its density."""
    log_normalizer = (math.lgamma((degrees + 1) / 2) - math.lgamma(degrees / 2)
                      - 0.5 * math.log(math.pi))

    def cdf(t):
        stop = math.atan(t / math.sqrt(degrees))

        def integral(a, b, fa, fm, fb, whole, tolerance):
            mid = (a + b) / 2
            left = math.cos((a + mid) / 2) ** (degrees - 1)
            right = math.cos((mid + b) / 2) ** (degrees - 1)
            low = (mid - a) * (fa + 4 * left + fm) / 6
            high = (b - mid) * (fm + 4 * right + fb) / 6
            delta = low + high - whole
            if abs(delta) <= 15 * tolerance:
                return low + high + delta / 15
            return (integral(a, mid, fa, left, fm, low, tolerance / 2)
                    + integral(mid, b, fm, right, fb, high, tolerance / 2))

        middle, end = (math.cos(angle) ** (degrees - 1) for angle in (stop / 2, stop))
        area = integral(0, stop, 1, middle, end, stop * (1 + 4 * middle + end) / 6, 1e-13)
        return 0.5 + math.exp(log_normalizer) * area

    low, high = 0.0, 16.0
    require(cdf(high) > probability, "Student t critical value exceeds the search range")
    for _ in range(44):
        mid = (low + high) / 2
        if cdf(mid) < probability:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def confidence(groups, center, one_sided):
    result = {}
    for index, metric in enumerate(METRICS):
        pieces = [variance(site[index] for site in group) / (len(groups)**2 * len(group)) for group in groups.values()]
        total = fmean(pieces) * len(pieces)
        se = math.sqrt(total)
        # Identical observed site effects give a degenerate interval.
        degrees = total**2 / sum(piece**2 / (len(group) - 1)
                                for piece, group in zip(pieces, groups.values(), strict=True)) if total else None
        two_sided = se * t_critical(0.975, degrees) if total else 0.0
        result[metric] = dict(standard_error_log=se, degrees_of_freedom=degrees,
                              two_sided_95_pct=pct((center[index] - two_sided, center[index] + two_sided)))
        if one_sided:
            upper = se * t_critical(0.95, degrees) if total else 0.0
            result[metric]["one_sided_95_upper_pct"] = pct((center[index] + upper,))[0]
    return result


def registration(path):
    raw = path.read_bytes()
    plan = json.loads(raw)
    require(plan["study"] == STUDY, "Wrong registration")
    packets = ROOT / plan["source_packets"]
    lock = ROOT / plan["site_lock"]
    registration_hash = sha256(raw).hexdigest()
    roster_hash = digest(packets)
    lock_hash = digest(lock)
    protocol_hash = digest(ROOT / plan["protocol"])
    packet_manifest = read(packets)
    site_lock = read(lock)
    require(packet_manifest["study"] == site_lock["study"] == STUDY
            and packet_manifest["source_lock_sha256"] == lock_hash and site_lock["plan_sha256"] == protocol_hash,
            "Source lock, protocol and prepared packet roster differ")
    rows = packet_manifest["rooms"]
    roster = {row["slug"]: row for row in rows}
    sites = plan.get("model_sites", list(roster))
    require(len(roster) == len(rows) == len(sites) == 12 and set(roster) == set(sites), "Wrong site roster")
    roster = {site: roster[site] for site in sites}
    require(all(re.fullmatch(r"[a-z0-9_-]+", site) for site in roster), "Unsafe site identifier")
    for domain in DOMAINS:
        selected = [row for row in rows if row["dataset"] == domain]
        locked = site_lock[domain]["windows"]
        require(len(selected) == len({row["site_group"] for row in selected}) == 6,
                f"{domain} must have six distinct site groups")
        require(len(locked) == 6, f"{domain} site lock must have six windows")
        for rank, (row, window) in enumerate(zip(selected, locked, strict=True), start=1):
            require(row["site_group"] == window["site_group" if domain == "arkitscenes" else "group"]
                    and row["frames"] == window["frames"] and row["raster"] == plan["raster_hw"]
                    and row["site_rank"] == window["site_rank"] == rank
                    and row["site_rank_sha256"] == window["site_rank_sha256"], f"Prepared window differs: {row['slug']}")
    require(plan["seeds"] == [7, 17, 42] and set(plan["arms"]) == set(ARMS) and plan["repeat"]["seed"] == 7
            and plan["primary_fits"] == 72 and plan["repeat"]["fits"] == 24
            and tuple(plan["domains"]) == DOMAINS and plan["sites_per_domain"] == 6
            and tuple(plan["readouts"]) == READOUTS
            and plan["thresholds"] == dict(accuracy_error_percent=-5.0, completeness_error_percent=5.0),
            "Unexpected registered seed, arm, repeat, readout or threshold design")
    pins = dict(registration_sha256=registration_hash, source_packets_sha256=roster_hash,
                site_lock_sha256=lock_hash, protocol_sha256=protocol_hash)
    return plan, roster, pins


def design(plan, roster):
    for site in roster:
        yield f"{site}_frozen", dict(site=site, seed=7, origin="original", role="frozen", arm="frozen")
        for seed, arm in product(plan["seeds"], ARMS):
            base = f"{site}_{seed}_original_{arm}"
            yield base, dict(site=site, seed=seed, origin="original", role="primary", arm=arm)
            if seed == plan["repeat"]["seed"]:
                yield base + "_repeat", dict(site=site, seed=seed, origin="original", role="repeat", arm=arm)


def summarize_pairs(pairs, plan, roster):
    site_logs = {}
    by_site = {}
    for site, row in roster.items():
        matched = [pairs[site, seed] for seed in plan["seeds"] if (site, seed) in pairs]
        if len(matched) == len(plan["seeds"]):
            site_logs[site] = average(matched)
        by_site[site] = dict(domain=row["dataset"], matched_seeds=len(matched),
                             change_pct=pct(site_logs[site]) if site in site_logs else None)
    groups = grouped(site_logs, roster, plan["domains"])
    center = balanced(groups)
    complete = len(site_logs) == len(roster)

    def events(values):
        logs = list(values)
        return dict(both_errors_lower=sum(max(row) < 0 for row in logs),
                    either_error_above_5_pct=sum(max(row) > math.log(1.05) for row in logs),
                    largest_change_pct=pct(tuple(map(max, columns(logs)))) if logs else None)

    return dict(
        matched_pairs=len(pairs), expected_pairs=len(roster) * len(plan["seeds"]),
        missing_pairs=[dict(site=site, seed=seed) for site, seed in product(roster, plan["seeds"])
                       if (site, seed) not in pairs],
        complete_sites=len(site_logs), complete=complete,
        equal_domain_change_pct=pct(center) if center is not None else None,
        domains={name: dict(complete_sites=len(group), expected_sites=plan["sites_per_domain"],
                            change_pct=pct(average(group)) if group else None) for name, group in groups.items()},
        by_site=by_site,
        by_pair=[dict(site=site, seed=seed, change_pct=pct(logs)) for (site, seed), logs in pairs.items()],
        pair_events=events(pairs.values()), site_events=events(site_logs.values()),
    ), site_logs


def repeats(get_score, pairs, plan, roster):
    seed = plan["repeat"]["seed"]
    variation, missing, candidates = {arm: {} for arm in ARMS}, [], {}
    for site in roster:
        primary = {arm: get_score(site, seed, "primary", arm) for arm in ARMS}
        duplicate = {arm: get_score(site, seed, "repeat", arm) for arm in ARMS}
        for arm in ARMS:
            if primary[arm] and duplicate[arm]:
                variation[arm][site] = ratios(duplicate[arm], primary[arm])
            else:
                missing.append(dict(site=site, arm=arm, primary=bool(primary[arm]), repeat=bool(duplicate[arm])))
        if (not all(primary.values()) or not all(duplicate.values())
                or any((site, s) not in pairs for s in plan["seeds"])):
            continue
        fixed = [pairs[site, s] for s in plan["seeds"] if s != seed]
        candidates[site] = {}
        for stable_repeat, stock_repeat in product((False, True), repeat=2):
            a = (duplicate if stable_repeat else primary)["stable"]
            b = (duplicate if stock_repeat else primary)["stock"]
            candidates[site][stable_repeat, stock_repeat] = average([*fixed, ratios(a, b)])

    result = dict(missing_repeat_pairs=missing, complete_sites=len(candidates), bounds=None, by_arm={})
    for arm, rows in variation.items():
        absolute = [tuple(map(abs, values)) for values in rows.values()]
        result["by_arm"][arm] = dict(
            compared=len(rows), by_site_change_pct={site: pct(values) for site, values in rows.items()},
            median_absolute_change_factor_pct=pct(tuple(map(median, columns(absolute)))) if rows else None,
            maximum_absolute_change_factor_pct=pct(tuple(map(max, columns(absolute)))) if rows else None,
        )
    if len(candidates) != len(roster):
        return result
    # The positive site weights do not depend on either execution selected for any site.
    result["bounds"] = dict(assignments=4 ** len(roster), endpoints={})
    for index, metric in enumerate(METRICS):
        endpoint = {}
        for bound, select in (("min", min), ("max", max)):
            chosen = {site: select(choices, key=lambda key: choices[key][index])
                      for site, choices in candidates.items()}
            logs = {site: candidates[site][key] for site, key in chosen.items()}
            endpoint[bound] = dict(
                change_pct=pct(balanced(grouped(logs, roster, plan["domains"])))[index],
                witness={site: dict(stable="repeat" if stable else "primary", stock="repeat" if stock else "primary")
                         for site, (stable, stock) in chosen.items()},
            )
        result["bounds"]["endpoints"][metric] = endpoint
    return result


def analyze(evidence, plan, roster):
    admitted, coverage = admit(evidence, plan, roster)
    output = dict(study=plan["study"], registration_sha256=evidence["registration_sha256"],
                  metric_order=list(METRICS), threshold_pct=list(TARGETS), coverage=coverage, readouts={})
    for readout in READOUTS:
        def get(site, seed, role, arm):
            return admitted.get((site, seed, role, arm), {}).get(readout)

        pairs = {}
        frozen_pairs = {arm: {} for arm in ARMS}
        for site, seed in product(roster, plan["seeds"]):
            stock, stable = (get(site, seed, "primary", arm) for arm in ARMS)
            frozen = get(site, 7, "frozen", "frozen")
            if stock and stable:
                pairs[site, seed] = ratios(stable, stock)
            for arm, score in zip(ARMS, (stock, stable), strict=True):
                if frozen and score:
                    frozen_pairs[arm][site, seed] = ratios(score, frozen)
        summary, site_logs = summarize_pairs(pairs, plan, roster)
        summary["vs_frozen"] = {arm: summarize_pairs(rows, plan, roster)[0] for arm, rows in frozen_pairs.items()}
        summary["repeat_sensitivity"] = repeats(get, pairs, plan, roster)
        summary["leave_one_site_out_change_pct"] = {
            omitted: pct(balanced(grouped({site: row for site, row in site_logs.items() if site != omitted},
                                          roster, plan["domains"])))
            for omitted in roster
        } if summary["complete"] else None
        if readout in (plan["primary_readout"], plan["key_secondary"]):
            intervals = None
            if summary["complete"]:
                groups = grouped(site_logs, roster, plan["domains"])
                intervals = confidence(groups, balanced(groups), one_sided=readout == plan["primary_readout"])
            summary["confidence"] = intervals
        if readout == plan["primary_readout"]:
            summary["decision"] = decision(summary)
        output["readouts"][readout] = summary
    return output


def decision(summary):
    def meets(values):
        return all(value <= target for value, target in zip(values, pct(tuple(
            math.log(1 + percent / 100) for percent in TARGETS
        )), strict=True))

    intervals = summary["confidence"]
    omitted = summary["leave_one_site_out_change_pct"]
    repeat_bounds = summary["repeat_sensitivity"]["bounds"]
    checks = dict(
        point_target_met=summary["complete"] and meets(summary["equal_domain_change_pct"]),
        interval_target_met=intervals is not None and meets(
            [intervals[key]["one_sided_95_upper_pct"] for key in METRICS]),
        all_leave_one_site_targets_met=omitted is not None and all(map(meets, omitted.values())),
        observed_repeat_bounds_target_met=repeat_bounds is not None and meets(
            [repeat_bounds["endpoints"][key]["max"]["change_pct"] for key in METRICS]),
        any_site_above_5_pct=bool(summary["site_events"]["either_error_above_5_pct"]),
        any_seed_pair_above_5_pct=bool(summary["pair_events"]["either_error_above_5_pct"]),
    )
    checks["robust_confirmation"] = all(checks[name] for name in (
        "point_target_met", "interval_target_met", "all_leave_one_site_targets_met", "observed_repeat_bounds_target_met",
    ))
    return checks


def valid_score(score):
    for field in (*METRICS, "align_scale"):
        require(type(score[field]) in (float, int) and math.isfinite(score[field]) and score[field] > 0,
                f"Invalid score {field}")
    require(type(score["valid_points"]) is int and score["valid_points"] > 0, "Invalid scored support size")


def validate_job(identifier, identity, job, row, plan):
    registered = dict(
        id=identifier, study=plan["study"], origin="original", origin_m=[0, 0, 0], model_frame="original",
        translation_offset_m=0.0, duplicate=identity["role"] == "repeat",
        rank=plan["lora_rank"], steps=0 if identity["role"] == "frozen" else plan["updates"],
        **{key: identity[key] for key in ("role", "arm", "seed")},
        **{key: row[key] for key in JOB_INPUT_FIELDS},
    )
    if identity["role"] == "frozen":
        registered["method"] = "FrozenVGGT"
    require(all(job.get(key) == value for key, value in registered.items()), f"Job differs from design: {identifier}")


def validate_fit(model, identity, row, plan):
    frozen = identity["role"] == "frozen"
    require(model["input_sha256"] == row["input_sha256"]
            and model["completed_adam_updates"] == (0 if frozen else plan["updates"]),
            f"Input or completed updates differ: {identity}")
    cap = plan["model_allocator_cap_mib"]
    require(model["cap_mib"] == cap and 0 < model["peak_allocated"] <= model["peak_reserved"] <= cap * 2**20
            and model["rental_compute_usd"] == 0 and model["runtime"]["gpu"] == plan["gpu"], f"Runtime differs: {identity}")
    require(model["runtime"]["torch"] == "2.7.1+cu128" and model["runtime"]["cuda"] == "12.8",
            f"Historical stack differs: {identity}")
    if not frozen:
        require(model["rank"] == plan["lora_rank"] and model["alpha"] == plan["lora_alpha"]
                and model["lora_lr"] == plan["rate"] and model["lora_initial_sha256"] != model["lora_final_sha256"],
                f"LoRA differs: {identity}")
        pose = model["first_pose_dtypes"]
        is_stock = identity["arm"] == "stock"
        require(pose["live_pose_encoding"] == "bfloat16" and pose["autocast_in_pose"]["enabled"] == is_stock
                and pose["pose_arithmetic"]["gt_poses"] == ("bfloat16" if is_stock else "float32"),
                f"Pose precision intervention differs: {identity}")
        require(model["fp64_relative_pose_max_translation_difference_m"] <= 1e-10,
                f"Original-origin relative camera gauge differs: {identity}")
    else:
        require(0 < model["supplied_peak_allocated"] <= model["supplied_peak_reserved"] <= cap * 2**20,
                f"Frozen supplied memory differs: {identity}")


def admit(evidence, plan, roster):
    require(evidence["study"] == plan["study"], "Portable evidence has a different study")
    runs = evidence["runs"]
    require(set(runs) == {identifier for identifier, _ in design(plan, roster)}, "Run identifiers differ")
    admitted, coverage = {}, {}
    same_inputs, same_seeds, mask_support, frozen_scale = {}, {}, {}, {}
    for identifier, identity in design(plan, roster):
        run = runs[identifier]
        site, seed, role, arm = (identity[key] for key in ("site", "seed", "role", "arm"))
        row = roster[site]
        require(all(run[key] == value for key, value in identity.items()), f"Run identity differs: {identifier}")
        attempts = run["attempts"]
        score_attempts = run["score_attempts"]
        totals = coverage.setdefault(role, dict(registered=0, fitted=0, scored=0,
                                              first_fit_status=Counter(), fit_status=Counter(), score_status=Counter()))
        totals["registered"] += 1
        totals["first_fit_status"][attempts[0]["status"] if attempts else "unattempted"] += 1
        totals["fit_status"].update(attempt["status"] for attempt in attempts)
        totals["score_status"].update(attempt["status"] for attempt in score_attempts)
        for ledger in (attempts, score_attempts):
            require(all(attempt["attempt"] == f"attempt_{index:03d}"
                        for index, attempt in enumerate(ledger, start=1)), f"Attempt sequence differs: {identifier}")
        successes = [attempt for attempt in attempts if attempt["status"] == "completed"]
        score_successes = [attempt for attempt in score_attempts if attempt["status"] == "completed"]
        require(len(successes) == int("model" in run) and bool(score_successes) == ("scores" in run),
                f"Fit or score completion differs: {identifier}")
        if not successes:
            require(not score_attempts, f"Score attempt without accepted fit: {identifier}")
            continue
        job, model = run["job"], run["model"]
        validate_job(identifier, identity, job, row, plan)
        validate_fit(model, identity, row, plan)
        require(run["model_receipt_sha256"] == successes[0]["receipt_sha256"],
                f"Admitted model receipt differs: {identifier}")
        totals["fitted"] += 1
        if role != "frozen":
            inputs = tuple(model["model_input_array_sha256"][key] for key in INPUT_ARRAYS)
            seed_hashes = (model["lora_initial_sha256"], model["view_schedule_sha256"])
            require(same_inputs.setdefault(site, inputs) == inputs, f"Model input arrays differ: {identifier}")
            require(same_seeds.setdefault((site, seed), seed_hashes) == seed_hashes,
                    f"Initialization or view order differs: {identifier}")
        if not score_successes:
            continue
        scores = run["scores"]
        require(set(scores) == set(READOUTS) and scores["native"] is not None, f"Readouts differ: {identifier}")
        require(sum(run["score_sha256"] == attempt["receipt_sha256"] for attempt in score_successes) == 1,
                f"Admitted score differs: {identifier}")
        base = runs[f"{site}_frozen"]
        provenance = run["score_provenance"]
        require(provenance["input_file_sha256"] == row["input_file_sha256"]
                and provenance["reference_file_sha256"] == row["reference_file_sha256"]
                and provenance["reference_sha256"] == row["reference_sha256"]
                and provenance["model_receipt_sha256"] == run["model_receipt_sha256"]
                and provenance["prediction_sha256"] == model["predictions_sha256"]
                and provenance["image"] == plan["image"],
                f"Score model or scoring inputs differ: {identifier}")
        require(provenance["source_files"] == evidence["score_source_files"], f"Scoring sources differ: {identifier}")
        normalization = run["normalization"]
        scale = normalization["frozen_depth_to_rig_scale"]
        if run["score_mode"] == "partial":
            require(role != "frozen" and "scores" not in base and scale is None
                    and all(provenance[key] is None for key in (
                        "frozen_receipt_sha256", "frozen_prediction_sha256", "baseline_sha256",
                    )), f"Unexpected partial score: {identifier}")
        else:
            require(run["score_mode"] == "full" and provenance["frozen_receipt_sha256"] == base["model_receipt_sha256"]
                    and provenance["frozen_prediction_sha256"] == base["model"]["predictions_sha256"]
                    and provenance["baseline_sha256"] == (None if role == "frozen" else base["score_sha256"]),
                    f"Score frozen baseline differs: {identifier}")
        if scale is not None:
            require(math.isfinite(scale) and scale > 0 and frozen_scale.setdefault(site, scale) == scale,
                    f"Frozen rig scale differs: {identifier}")
        else:
            require(normalization.get("frozen_scale_unavailable")
                    and scores["full_supplied_normalized"] is scores["full_supplied_frozen_scale"] is None,
                    f"Unavailable frozen scale has supplied scores: {identifier}")
        raw_scale = normalization["output_depth_to_rig_scale"]
        require((raw_scale is None and normalization.get("raw_scale_unavailable") and scores["full_supplied_raw"] is None)
                or (raw_scale is not None and math.isfinite(raw_scale) and raw_scale > 0
                    and scores["full_supplied_raw"] is not None), f"Per-output gauge provenance differs: {identifier}")
        if scores["full_supplied_normalized"] is not None:
            ratio = normalization["median_adapted_to_frozen_ratio"]
            require(math.isfinite(ratio) and ratio > 0 and (role != "frozen" or ratio == 1.0),
                    f"Invalid label-free depth normalization: {identifier}")
        for score in scores.values():
            if score is not None:
                valid_score(score)
                size = score["valid_points"]
                require(size == sum(row["reference_pixels_per_frame"]), f"Reference pixel count differs: {identifier}")
                require(mask_support.setdefault(site, size) == size, f"Scored support differs: {identifier}")
        totals["scored"] += 1
        admitted[site, seed, role, arm] = scores
    return admitted, coverage


def attempt_ledger(directory, registration_sha, score=False):
    """Verify raw ledger links, retaining concise attempt provenance without local mount paths."""
    output = []
    for path in sorted(directory.glob("attempt_[0-9][0-9][0-9]")):
        terminal_path = path / "terminal.json"
        start_path = path / "start.json"
        if not terminal_path.is_file():
            raise ValueError(f"Attempt has no terminal record: {path}")
        terminal = read(terminal_path)
        start = read(start_path) if start_path.is_file() else {}
        if start:
            require(start.get("manifest_sha256", registration_sha) == registration_sha, f"Wrong registration: {path}")
            input_path = path / ("spec.json" if score else "job.json")
            input_hash = start.get("spec_sha256" if score else "job_sha256")
            if input_hash is not None:
                require(digest(input_path) == input_hash, f"Attempt input differs: {path}")
            previous = output[-1]["terminal_sha256"] if output else None
            if "previous_terminal_sha256" in start:
                require(start["previous_terminal_sha256"] == previous, f"Attempt chain differs: {path}")
        log = path / "docker.log"
        if terminal.get("log_sha256") is not None:
            require(digest(log) == terminal["log_sha256"], f"Attempt log differs: {path}")
        fields = ("status", "process_code", "occupied_seconds", "finished_at_utc", "stopped", "log_sha256",
                  "last_logged_loss_step", "adam_progress", "receipt_sha256")
        item = {key: terminal[key] for key in fields if key in terminal}
        item.update(attempt=path.name, terminal_sha256=digest(terminal_path),
                    start_sha256=digest(start_path) if start else None,
                    timeout_seconds=terminal.get("timeout_seconds", start.get("timeout_seconds")),
                    started_at_utc=start.get("started_at_utc"), retry_reason=start.get("retry_reason"),
                    source_files=start.get("source_files"), launch_commit=start.get("launch_commit"),
                    earlier_deadline_crossings=[read(p) for p in sorted(path.glob("elapsed_*s.json"))])
        if terminal.get("error"):
            item["error_type"] = terminal["error"].split("(", 1)[0]
        output.append(item)
    return output


def collect(scratch, plan, roster, pins):
    registration_sha = pins["registration_sha256"]
    provenance_path = scratch / "input_provenance.json"
    source = read(provenance_path)
    require(source["manifest_sha256"] == registration_sha and source["image"] == plan["image"]
            and source["upstream"] == plan["upstream"] and source["checkpoint_sha256"] == plan["checkpoint_sha256"]
            and source["rental_compute_usd"] == 0, "Model preflight differs from registration")
    for path_key, sha_key in (("protocol", "protocol_sha256"), ("site_lock", "site_lock_sha256"),
                              ("source_packets", "source_packets_sha256")):
        require(source["source_files"][plan[path_key]] == pins[sha_key], f"Published {path_key} differs from preflight")
    for slug, row in roster.items():
        require(all(source["sites"][slug][key] == row[key] for key in (
            "input_sha256", "input_file_sha256", "reference_sha256", "reference_file_sha256",
        )), f"Prepared input or reference changed: {slug}")
    evidence = dict(study=plan["study"], **pins, input_provenance_sha256=digest(provenance_path),
                    launch_commit=source["launch_commit"], model_image=source["image"],
                    checkpoint_sha256=source["checkpoint_sha256"], upstream=source["upstream"],
                    upstream_export_patch_sha256=source["upstream_export_patch_sha256"],
                    source_files=source["source_files"], score_source_files=None, runs={})
    for identifier, identity in design(plan, roster):
        site = identity["site"]
        fit_root = scratch / "fits" / identifier
        scoring_root = scratch / "scoring" / identifier
        row = roster[site]
        attempts = attempt_ledger(fit_root, registration_sha)
        scores = attempt_ledger(scoring_root, registration_sha, score=True)
        require(all(attempt["launch_commit"] == source["launch_commit"] and attempt["source_files"]
                    and all(source["source_files"].get(path) == sha for path, sha in attempt["source_files"].items())
                    for attempt in attempts if attempt["start_sha256"]), f"Fit execution differs from preflight: {identifier}")
        run = dict(identity, attempts=attempts, score_attempts=scores)
        evidence["runs"][identifier] = run
        succeeded = [attempt for attempt in attempts if attempt["status"] == "completed"]
        require(len(succeeded) <= 1, f"Duplicate accepted model receipt: {identifier}")
        completed = [attempt for attempt in scores if attempt["status"] == "completed"]
        require(len(completed) <= 2, f"Duplicate accepted score receipt: {identifier}")
        full = scratch / "scores" / f"{identifier}.json"
        partial = scratch / "partial_scores" / f"{identifier}.json"
        require(len(completed) == int(full.is_file()) + int(partial.is_file()),
                f"Score terminals and files differ: {identifier}")
        if not succeeded:
            require(not completed, f"Scored without a completed fit: {identifier}")
            continue
        fit = fit_root / succeeded[0]["attempt"]
        job = read(fit / "job.json")
        receipt = fit / "model" / "complete.json"
        model = read(receipt)
        model_hash = digest(receipt)
        require(model_hash == succeeded[0]["receipt_sha256"] and all(model.get(key) == value for key, value in job.items()),
                f"Model receipt differs: {identifier}")
        validate_job(identifier, identity, job, row, plan)
        fields = {key: model[key] for key in MODEL_FIELDS if key in model}
        if identity["role"] != "frozen":
            fields["first_pose_dtypes"] = model["pose_loss_calls"][0]
        run.update(job=job, model_receipt_sha256=model_hash, model=fields)
        if not completed:
            continue
        output = full if full.is_file() else partial
        score_hash = digest(output)
        matching = [attempt for attempt in completed if attempt["receipt_sha256"] == score_hash]
        require(len(matching) == 1, f"Score receipt differs: {identifier}")
        raw = read(output)
        spec = raw["spec"]
        require(spec["job"] == job and spec["row"] == row and spec["manifest_sha256"] == registration_sha,
                f"Score specification differs: {identifier}")
        score_attempt = scoring_root / matching[0]["attempt"]
        require(spec == read(score_attempt / "spec.json"), f"Archived score specification differs: {identifier}")
        source_files = spec["score_source_files"]
        require(all(source["source_files"].get(path) == sha for path, sha in source_files.items()),
                f"Scorer differs from published launch: {identifier}")
        if evidence["score_source_files"] is None:
            evidence["score_source_files"] = source_files
        require(evidence["score_source_files"] == source_files, f"Changed scorer sources: {identifier}")
        score_fields = ("model_receipt_sha256", "frozen_receipt_sha256", "baseline_sha256", "image",
                        "scorer_sha256", "metric_sha256")
        run.update(
            score_sha256=score_hash, score_mode="full" if output == full else "partial",
            score_provenance=dict(
                {key: spec[key] for key in score_fields},
                **{key: row[key] for key in ("input_file_sha256", "reference_file_sha256", "reference_sha256")},
                source_files=source_files, prediction_sha256=raw["prediction_sha256"],
                frozen_prediction_sha256=raw["frozen_prediction_sha256"],
            ),
            scores={key: None if score is None else {field: score[field] for field in SCORE_FIELDS}
                    for key, score in raw["scores"].items()},
            normalization=raw["normalization"],
        )
        if "camera_agreement" in raw:
            run["camera_agreement"] = raw["camera_agreement"]
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "check"))
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--registration", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=PUBLIC)
    args = parser.parse_args()
    plan, roster, pins = registration(args.registration)
    fits, report = (args.output / filename for filename in ("fits.json", "geometry_summary.json"))
    if args.action == "collect":
        evidence = collect(args.scratch, plan, roster, pins)
    else:
        evidence = read(fits)
    for key, value in pins.items():
        require(evidence[key] == value, f"Evidence differs from pinned {key}")
    result = analyze(evidence, plan, roster)
    if args.action == "collect":
        write(fits, evidence)
        write(report, result)
    else:
        match(result, read(report), "geometry_summary")
    native = result["readouts"]["native"]
    print(f'{native["matched_pairs"]} / {native["expected_pairs"]} native primary pairs')
    print(f'Robust confirmation: {native["decision"]["robust_confirmation"]}')


if __name__ == "__main__":
    main()
