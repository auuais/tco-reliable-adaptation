"""Independently verify fresh-study effect estimates, Student bounds and repeat witnesses."""

import argparse
import csv
from itertools import product
import math
from pathlib import Path
from statistics import geometric_mean, stdev

from report_tco_precision_fresh_sites import MANIFEST, PUBLIC, admit, read, registration, require


def match(expected, actual, where):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), f"Different keys: {where}")
        for key, value in expected.items():
            match(value, actual[key], f"{where}/{key}")
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Different length: {where}")
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            match(left, right, f"{where}/{index}")
    elif isinstance(expected, float):
        require(type(actual) in (float, int) and math.isclose(expected, actual, rel_tol=2e-10, abs_tol=2e-10),
                f"{where}: recomputed {expected}, published {actual}")
    else:
        require(expected == actual, f"{where}: recomputed {expected}, published {actual}")


def pct(factors):
    return [100 * (x - 1) for x in factors]


def by_column(rows, reducer=geometric_mean):
    return tuple(reducer(col) for col in zip(*rows, strict=True))


def groups(sites, roster, plan):
    return {domain: [values for site, values in sites.items() if roster[site]["dataset"] == domain]
            for domain in plan["domains"]}


def aggregate(domains):
    return by_column(by_column(rows) for rows in domains.values()) if all(domains.values()) else None


def summarize(pairs, plan, roster):
    domain_of = {site: row["dataset"] for site, row in roster.items()}
    site_summary, site_values = {}, {}
    missing = []
    for site in roster:
        present = []
        for seed in plan["seeds"]:
            if (site, seed) in pairs:
                present.append(pairs[site, seed])
            else:
                missing.append(dict(site=site, seed=seed))
        if len(present) == len(plan["seeds"]):
            site_values[site] = by_column(present)
        site_summary[site] = dict(domain=domain_of[site], matched_seeds=len(present),
                                  change_pct=pct(site_values[site]) if site in site_values else None)
    domain_values = groups(site_values, roster, plan)
    pooled = aggregate(domain_values)

    def events(values):
        return dict(both_errors_lower=sum(all(factor < 1 for factor in row) for row in values),
                    either_error_above_5_pct=sum(any(factor > 1.05 for factor in row) for row in values),
                    largest_change_pct=pct(by_column(values, max)) if values else None)

    return dict(
        matched_pairs=len(pairs), expected_pairs=len(roster) * len(plan["seeds"]), missing_pairs=missing,
        complete_sites=len(site_values), complete=not missing, equal_domain_change_pct=pct(pooled) if pooled else None,
        domains={domain: dict(complete_sites=len(rows), expected_sites=plan["sites_per_domain"],
                              change_pct=pct(by_column(rows)) if rows else None)
                 for domain, rows in domain_values.items()},
        by_site=site_summary, by_pair=[dict(site=site, seed=seed, change_pct=pct(pair))
                                       for (site, seed), pair in pairs.items()],
        pair_events=events(pairs.values()), site_events=events(site_values.values()),
    ), site_values


def quantile(probability, df):
    """Compute Student's t quantile by Simpson quadrature of its original density."""
    log_scale = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - math.log(math.pi * df) / 2
    n = 1024

    def area(t):
        h = t / n
        middle = math.fsum((4 if i % 2 else 2) * math.exp(-(df + 1) / 2 * math.log1p((i * h) ** 2 / df))
                           for i in range(1, n))
        return 0.5 + math.exp(log_scale) * h / 3 * (1 + middle + (1 + t * t / df) ** (-(df + 1) / 2))

    low, high = 0.0, 16.0
    for _ in range(45):
        mid = (low + high) / 2
        if area(mid) < probability:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def intervals(sites, roster, plan, primary):
    if len(sites) != len(roster):
        return None
    domains = groups(sites, roster, plan)
    pooled = aggregate(domains)
    result = {}
    for i, metric in enumerate(plan["endpoints"]):
        components = {domain: (stdev(math.log(row[i]) for row in rows) / (2 * math.sqrt(len(rows)))) ** 2
                      for domain, rows in domains.items()}
        se = math.sqrt(math.fsum(components.values()))
        df = se**4 / math.fsum(components[domain] ** 2 / (len(rows) - 1)
                               for domain, rows in domains.items()) if se else None
        width = math.exp(quantile(0.975, df) * se) if se else 1
        result[metric] = dict(standard_error_log=se, degrees_of_freedom=df,
                              two_sided_95_pct=pct((pooled[i] / width, pooled[i] * width)))
        if primary:
            width = math.exp(quantile(0.95, df) * se) if se else 1
            result[metric]["one_sided_95_upper_pct"] = pct((pooled[i] * width,))[0]
    return result


def verify_repeats(observed, get, compare, pairs, plan, roster):
    seed = plan["repeat"]["seed"]
    runs = {site: {arm: {role: get(site, seed, role, arm) for role in ("primary", "repeat")}
                   for arm in plan["arms"]} for site in roster}
    missing, arm_variation = [], {}
    for arm in plan["arms"]:
        changes = {}
        for site in roster:
            data = runs[site][arm]
            if not all(data.values()):
                continue
            changes[site] = compare(data["repeat"], data["primary"])
        magnitudes = [tuple(max(value, 1 / value) for value in row) for row in changes.values()]

        def abs_log_median(col):
            ordered = sorted(col)
            return geometric_mean(ordered[(len(ordered) - 1) // 2: len(ordered) // 2 + 1])

        arm_variation[arm] = dict(compared=len(changes), by_site_change_pct={site: pct(row) for site, row in changes.items()},
                                  median_absolute_change_factor_pct=pct(by_column(magnitudes, abs_log_median))
                                  if magnitudes else None,
                                  maximum_absolute_change_factor_pct=pct(by_column(magnitudes, max))
                                  if magnitudes else None)
    for site, arm in product(roster, plan["arms"]):
        data = runs[site][arm]
        if not all(data.values()):
            missing.append(dict(site=site, arm=arm, primary=bool(data["primary"]), repeat=bool(data["repeat"])))
    incomplete = {row["site"] for row in missing}
    complete_sites = sum(site not in incomplete and all((site, s) in pairs for s in plan["seeds"]) for site in roster)
    match(missing, observed["missing_repeat_pairs"], "repeat coverage")
    match(complete_sites, observed["complete_sites"], "complete repeat sites")
    match(arm_variation, observed["by_arm"], "observed arm repeat variation")
    bounds = observed["bounds"]
    if complete_sites != len(roster):
        require(bounds is None, "Published a full repeat range with incomplete repeat data")
        return
    require(bounds["assignments"] == 2 ** (len(roster) * len(plan["arms"])), "Wrong repeat assignment count")
    for i, metric in enumerate(plan["endpoints"]):
        for bound, numerator, denominator in (("min", min, max), ("max", max, min)):
            entry = bounds["endpoints"][metric][bound]
            witness = entry["witness"]
            require(set(witness) == set(roster), f"Incomplete witness for {metric} {bound}")
            optimum, actual = {}, {}
            for site in roster:
                stable = {role: score[metric] for role, score in runs[site]["stable"].items()}
                stock = {role: score[metric] for role, score in runs[site]["stock"].items()}
                baseline = [pairs[site, s][i] for s in plan["seeds"] if s != seed]
                ideal_ratio = numerator(stable.values()) / denominator(stock.values())
                chosen_ratio = stable[witness[site]["stable"]] / stock[witness[site]["stock"]]
                match(ideal_ratio, chosen_ratio, f"{site}/{metric}/{bound} attaining ratio")
                optimum[site] = (geometric_mean([*baseline, ideal_ratio]),)
                actual[site] = (geometric_mean([*baseline, chosen_ratio]),)
            for label, values in (("optimum", optimum), ("witness", actual)):
                computed = pct(aggregate(groups(values, roster, plan)))[0]
                match(computed, entry["change_pct"], f"{metric}/{bound}/{label}")


def verify(evidence, published, plan, roster):
    admitted, coverage = admit(evidence, plan, roster)
    match(coverage, published["coverage"], "coverage")
    require(published["study"] == plan["study"] and published["registration_sha256"] == evidence["registration_sha256"],
            "Summary registration differs")
    match(plan["endpoints"], published["metric_order"], "endpoints")
    match(list(plan["thresholds"].values()), published["threshold_pct"], "thresholds")
    require(set(published["readouts"]) == set(plan["readouts"]), "Summary readouts differ")
    for name in plan["readouts"]:
        result = published["readouts"][name]

        def get(site, seed, role, arm):
            return admitted.get((site, seed, role, arm), {}).get(name)

        def compare(a, b):
            return tuple(a[metric] / b[metric] for metric in plan["endpoints"])

        def compare_panel(left, right):
            matched = {}
            for site, seed in product(roster, plan["seeds"]):
                a, b = left(site, seed), right(site, seed)
                if a and b:
                    matched[site, seed] = compare(a, b)
            return matched

        def stock(site, seed):
            return get(site, seed, "primary", "stock")

        def stable(site, seed):
            return get(site, seed, "primary", "stable")

        def frozen(site, _):
            return get(site, 7, "frozen", "frozen")

        pairs = compare_panel(stable, stock)
        expected, sites = summarize(pairs, plan, roster)
        for key, value in expected.items():
            match(value, result[key], f"{name}/{key}")
        for arm, get_primary in (("stock", stock), ("stable", stable)):
            expected_frozen, _ = summarize(compare_panel(get_primary, frozen), plan, roster)
            match(expected_frozen, result["vs_frozen"][arm], f"{name}/{arm} vs frozen")
        verify_repeats(result["repeat_sensitivity"], get, compare, pairs, plan, roster)
        omitted = {site: pct(aggregate(groups({other: value for other, value in sites.items() if other != site},
                                               roster, plan))) for site in sites} if expected["complete"] else None
        match(omitted, result["leave_one_site_out_change_pct"], f"{name}/leave-one-site-out")
        if name in (plan["primary_readout"], plan["key_secondary"]):
            primary = name == plan["primary_readout"]
            interval = intervals(sites, roster, plan, primary=primary)
            match(interval, result["confidence"], f"{name}/confidence")
            if primary:
                verify_decision(result, plan, interval)


def verify_decision(result, plan, interval):
    def meets(percentages):
        bounds = list(plan["thresholds"].values())
        return all(1 + change / 100 <= 1 + limit / 100
                   for change, limit in zip(percentages, bounds, strict=True))

    leave_one_out = result["leave_one_site_out_change_pct"]
    repeat = result["repeat_sensitivity"]["bounds"]
    verdict = dict(
        point_target_met=result["complete"] and meets(result["equal_domain_change_pct"]),
        interval_target_met=interval is not None and meets(
            [result["confidence"][key]["one_sided_95_upper_pct"] for key in plan["endpoints"]]),
        all_leave_one_site_targets_met=leave_one_out is not None and all(map(meets, leave_one_out.values())),
        observed_repeat_bounds_target_met=repeat is not None and meets(
            [repeat["endpoints"][key]["max"]["change_pct"] for key in plan["endpoints"]]),
    )
    verdict["robust_confirmation"] = all(verdict.values())
    verdict["any_site_above_5_pct"] = bool(result["site_events"]["either_error_above_5_pct"])
    verdict["any_seed_pair_above_5_pct"] = bool(result["pair_events"]["either_error_above_5_pct"])
    match(verdict, result["decision"], "native verdict")


def export_seed_scores(path, evidence, plan, roster):
    """Export the verified distance errors in long form for downstream use."""
    scores, _ = admit(evidence, plan, roster)
    metrics = plan["endpoints"]
    sources = ("stock", "stable", "frozen")
    heading = ["site", "domain", "seed", "readout"]
    heading.extend(f"{source}_{metric}" for source, metric in product(sources, metrics))
    heading.extend(f"stable_vs_stock_{metric.removesuffix('_mm')}_change_pct" for metric in metrics)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(heading)
        for site, seed, readout in product(roster, plan["seeds"], plan["readouts"]):
            stock = scores.get((site, seed, "primary", "stock"), {}).get(readout)
            stable = scores.get((site, seed, "primary", "stable"), {}).get(readout)
            frozen = scores.get((site, plan["repeat"]["seed"], "frozen", "frozen"), {}).get(readout)
            errors = [record[metric] if record else None
                      for record, metric in product((stock, stable, frozen), metrics)]
            change = [100 * (stable[key] / stock[key] - 1) if stable and stock else None for key in metrics]
            writer.writerow([site, roster[site]["dataset"], seed, readout,
                             *("" if value is None else format(value, ".12g") for value in errors + change)])


def verify_cloud_crosscheck(receipt, evidence, plan, roster):
    """Bind the independent on-array remeasurements to the published fit and score evidence."""
    distance_tolerance, scale_tolerance = 1e-4, 2e-6
    require(receipt["study"] == plan["study"] and receipt["seed"] == 7 and receipt["role"] == "primary"
            and receipt["roster_sha256"] == evidence["source_packets_sha256"]
            and receipt["registration_sha256"] == evidence["registration_sha256"]
            and receipt["endpoint_tolerance_mm"] == distance_tolerance
            and receipt["relative_scale_tolerance"] == scale_tolerance, "Cloud cross-check scope or tolerance differs")
    first_rank = {(row["dataset"], row["room"]): (site, row) for site, row in roster.items() if row["site_rank"] == 1}
    cases = {(row["dataset"], row["room"]): row for row in receipt["sites"]}
    require(len(cases) == len(receipt["sites"]) == len(first_rank) == 2 and cases.keys() == first_rank.keys(),
            "Cloud cross-check does not contain both first-rank sites")
    offsets = []
    for key, cross in cases.items():
        site, row = first_rank[key]
        frozen = evidence["runs"][f"{site}_frozen"]
        scale = frozen["normalization"]["frozen_depth_to_rig_scale"]
        require(cross["site_rank"] == 1 and cross["reference_pixels_per_frame"] == row["reference_pixels_per_frame"]
                and cross["frozen_fit_receipt_sha256"] == frozen["model_receipt_sha256"]
                and cross["frozen_prediction_sha256"] == frozen["model"]["predictions_sha256"]
                and cross["frozen_score_sha256"] == frozen["score_sha256"]
                and cross["official_frozen_depth_to_rig_scale"] == scale
                and abs(cross["recomputed_frozen_depth_to_rig_scale"] / scale - 1) <= scale_tolerance,
                f"Cloud cross-check frozen evidence differs: {site}")
        require(set(cross["arms"]) == set(plan["arms"]), f"Cloud cross-check arms differ: {site}")
        for arm, comparison in cross["arms"].items():
            identifier = f"{site}_7_original_{arm}"
            fit = evidence["runs"][identifier]
            norm = fit["normalization"]
            require(comparison["id"] == identifier and comparison["fit_receipt_sha256"] == fit["model_receipt_sha256"]
                    and comparison["prediction_sha256"] == fit["model"]["predictions_sha256"]
                    and comparison["official_score_sha256"] == fit["score_sha256"]
                    and comparison["positive_finite_paired_pixels"] == norm["positive_finite_paired_pixels"]
                    and comparison["paired_depth_packet_pixels"] == norm["packet_pixels"]
                    and math.isclose(comparison["recomputed_median_adapted_to_frozen_ratio"],
                                     norm["median_adapted_to_frozen_ratio"], rel_tol=1e-12),
                    f"Cloud cross-check fit evidence differs: {identifier}")
            require(set(comparison["readouts"]) == {plan["primary_readout"], plan["key_secondary"]},
                    f"Cloud cross-check readouts differ: {identifier}")
            for readout, result in comparison["readouts"].items():
                published = fit["scores"][readout]
                require(result["official"] == published and result["agrees"] is True,
                        f"Cloud cross-check official values or parity differ: {identifier}/{readout}")
                measured = result["measured"]
                require(measured["valid_points"] == published["valid_points"] == sum(row["reference_pixels_per_frame"]),
                        f"Cloud cross-check reference support differs: {identifier}/{readout}")
                deltas = {key: measured[key] - value for key, value in published.items()}
                require(deltas == result["delta"] and abs(deltas["align_scale"]) <= scale_tolerance * published["align_scale"]
                        and all(abs(deltas[key]) <= distance_tolerance for key in plan["endpoints"]),
                        f"Cloud cross-check deltas exceed tolerances: {identifier}/{readout}")
                offsets.append(max(abs(deltas[key]) for key in plan["endpoints"]))
    require(len(offsets) == receipt["compared_readouts"] == receipt["matched_readouts"] == 8
            and receipt["matches_all"] is True and max(offsets) == receipt["max_absolute_endpoint_delta_mm"],
            "Cloud cross-check summary does not reproduce")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, default=MANIFEST)
    parser.add_argument("--fits", type=Path, default=PUBLIC / "fits.json")
    parser.add_argument("--summary", type=Path, default=PUBLIC / "geometry_summary.json")
    parser.add_argument("--csv", type=Path, help="Export verified per-seed, per-readout scores")
    parser.add_argument("--crosscheck", type=Path, help="Verify independent on-array measurements against the released fits")
    args = parser.parse_args()
    plan, roster, pins = registration(args.registration)
    evidence = read(args.fits)
    for key, value in pins.items():
        require(evidence[key] == value, f"Evidence differs from pinned {key}")
    verify(evidence, read(args.summary), plan, roster)
    if args.crosscheck is not None:
        verify_cloud_crosscheck(read(args.crosscheck), evidence, plan, roster)
    if args.csv is not None:
        export_seed_scores(args.csv, evidence, plan, roster)
    print("Verified paired site geometry, uncertainty, coverage and attaining repeat assignments")


if __name__ == "__main__":
    main()
