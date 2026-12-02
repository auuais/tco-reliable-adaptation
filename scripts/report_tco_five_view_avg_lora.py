"""Reduce the two-seed, two-repeat effective LoRA averaging panel by publisher site."""
import csv
from collections import Counter
from itertools import product
from statistics import mean, median, stdev

from run_tco_five_view_avg_lora import PUBLIC, REGISTER, PREDICTIONS, read, require, seal, sha

METHODS = ("control", "average")
SEEDS = (7, 77)
REPEATS = (1, 2)
ENDPOINTS = tuple(product(("native", "supplied"), ("accuracy_mm", "completeness_mm")))
RESOURCE = {
    "Warm native (s)": ("scene_seconds", 1),
    "Warm supplied (s)": ("supplied_scene_seconds", 1),
    "Cold process (s)": ("cold_seconds", 1),
    "Occupied (s)": ("occupied_seconds", 1),
    "Peak live native (MiB)": ("peak_allocated", 2 ** 20),
    "Peak live supplied (MiB)": ("supplied_peak_allocated", 2 ** 20),
    "Peak reserved native (MiB)": ("peak_reserved", 2 ** 20),
    "Peak reserved supplied (MiB)": ("supplied_peak_reserved", 2 ** 20),
    "Allocation retries": ("allocation_retries", 1),
    "CUDA OOM events": ("oom_count", 1),
}


def gap(a, b):
    absolute = abs(a - b)
    return dict(values_mm=[a, b], gap_mm=absolute, gap_percent=100 * absolute / mean((a, b)))


def changes(control, candidate):
    return dict(control_mm=control, average_mm=candidate, change_mm=candidate-control,
                change_percent=100 * (candidate/control - 1))


def site_summary(block, readout, metric):
    seed_rows = []
    for seed in SEEDS:
        values = {arm: [block[seed, rep, arm].get("geometry", {}).get(readout, {}).get(metric)
                        for rep in REPEATS] for arm in METHODS}
        within = {arm: gap(*pair) if None not in pair else None for arm, pair in values.items()}
        effect = changes(*(mean(values[arm]) for arm in METHODS)) if all(within.values()) else None
        seed_rows.append(dict(seed=seed, repeat=within, effect=effect))
    between = {}
    for arm in METHODS:
        observations = [row["repeat"][arm] for row in seed_rows]
        if all(observations):
            between[arm] = gap(*(mean(obs["values_mm"]) for obs in observations))
    effect = None
    if all(row["effect"] is not None for row in seed_rows):
        effect = {k: mean(r["effect"][k] for r in seed_rows) for k in seed_rows[0]["effect"]}
    return dict(seeds=seed_rows, between_seeds=between, effect=effect)


def aggregate(sites):
    effects = [site["effect"] for site in sites if site["effect"] is not None]
    if not effects:
        return dict(n=0)
    ratios = [effect["change_percent"] for effect in effects]
    ratio = mean(ratios)
    upper = ratio + 2.3533634348018264 * stdev(ratios) / 2 if len(ratios) == 4 else None
    return dict(n=len(effects), **{k: mean(e[k] for e in effects) for k in effects[0]},
                upper95_percent=upper, favorable=sum(x < 0 for x in ratios),
                improved_gt5=sum(x < -5 for x in ratios), worsened_gt5=sum(x > 5 for x in ratios))


def resources(rows):
    blocks = {}
    for row in rows:
        blocks.setdefault((row["room"], row["seed"], row["repeat"]), {})[row["method"]] = row
    out = {}
    for label, (key, divisor) in RESOURCE.items():
        arms = {}
        for arm in METHODS:
            values = [r[key] / divisor for r in rows if r["method"] == arm and key in r]
            arms[arm] = dict(n=len(values), median=median(values), max=max(values), total=sum(values)) if values else dict(n=0)
        deltas = [(b["average"][key] - b["control"][key]) / divisor for b in blocks.values()
                  if all(key in b.get(arm, {}) for arm in METHODS)]
        ratios = [100 * (b["average"][key] / b["control"][key] - 1) for b in blocks.values()
                  if all(key in b.get(arm, {}) for arm in METHODS) and b["control"][key] > 0]
        out[label] = dict(**arms, matched_n=len(deltas),
                          matched_median_difference=median(deltas) if deltas else None,
                          matched_median_change_percent=median(ratios) if ratios else None,
                          matched_min_difference=min(deltas) if deltas else None,
                          matched_max_difference=max(deltas) if deltas else None)
    return out


def reduce(rows):
    blocks = {}
    cohorts = {}
    for r in rows:
        blocks.setdefault(r["room"], {})[r["seed"], r["repeat"], r["method"]] = r
        cohorts[r["room"]] = r["cohort"]
    result = {}
    for readout, metric in ENDPOINTS:
        sites = {room: site_summary(block, readout, metric) for room, block in blocks.items()}
        eligible = [v for v in sites.values() if v["effect"] is not None]
        def variation(arm, key):
            if not eligible:
                return None
            return dict(within=mean(mean(r["repeat"][arm][key] for r in s["seeds"]) for s in eligible),
                        between_seeds=mean(s["between_seeds"][arm][key] for s in eligible))
        result[f"{readout} {metric}"] = dict(
            sites=sites, overall=aggregate(eligible),
            cohorts={c: aggregate([sites[r] for r in sites if cohorts[r] == c]) for c in sorted(set(cohorts.values()))},
            variation={a: {k: variation(a, k) for k in ("gap_mm", "gap_percent")} for a in METHODS})
    return result


def export_csv(rows):
    keys = ["id", "cohort", "room", "site_group", "seed", "repeat", "method", "status",
            "frames", "input_sha256", "reference_sha256", "view_permutations",
            *(key for key, _ in RESOURCE.values()), "receipt_sha256", "terminal_sha256", "score_sha256"]
    flattened = []
    for row in rows:
        flat = {key: row.get(key) for key in keys}
        for readout, metric in ENDPOINTS:
            flat[readout + "_" + metric] = row.get("geometry", {}).get(readout, {}).get(metric)
        flattened.append(flat)
    with (PUBLIC / "per_case.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)


def format_number(value):
    return "—" if value is None else f"{value:.3f}"


def report(summary):
    lines = ["# Final-state LoRA averaging on four fresh sites", "",
             "This pilot compares PackedStorage10 with the same worker configuration using the mean effective "
             "LoRA products from updates 6–10 for final readout. Both arms ran ten Adam updates at learning rate "
             "0.0003 on the same five RGB views and camera priors. Reference geometry was scored after model escrow. "
             "Accuracy and completeness are directed surface distances, where lower is better.", "",
             f"**Pilot gate {'met' if summary['gate'] else 'not met'}.** {summary['scored']}/32 attempts scored "
             "on the local RTX 3080. The gate requires full delivery, at least 1% lower on each native endpoint, "
             "at most 1% higher on each supplied endpoint, and adherence to the registered limits.", "",
             "| Endpoint | Sites | Packed mm | Average mm | Difference mm | Change % | One-sided 95% upper % | Favorable | Beyond ±5% (better/worse) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, endpoint in summary["endpoints"].items():
        overall = endpoint["overall"]
        fields = [format_number(overall.get(k)) for k in (
            "control_mm", "average_mm", "change_mm", "change_percent", "upper95_percent")]
        lines.append(f"| {label} | {overall['n']} | " + " | ".join(fields) +
                     f" | {overall.get('favorable', 0)} | {overall.get('improved_gt5', 0)}/{overall.get('worsened_gt5', 0)} |")
    lines += ["", "The exploratory bounds use a Student-t approximation conditional on independent, approximately "
              "normal site effects. The four sites were identifier-selected. The two seeds and two repeats are "
              "averaged within each site and do not increase the site count.", "",
              "## Site and dataset effects", "",
              "| Site or dataset | Native accuracy % | Native completeness % | Supplied accuracy % | Supplied completeness % |",
              "| --- | ---: | ---: | ---: | ---: |"]
    example = next(iter(summary["endpoints"].values()))
    for level in ("sites", "cohorts"):
        for name in example[level]:
            effects = [(ep[level][name]["effect"] or {}) if level == "sites" else ep[level][name]
                       for ep in summary["endpoints"].values()]
            lines.append("| " + name + " | " + " | ".join(format_number(e.get("change_percent")) for e in effects) + " |")
    lines += ["", "## Repeat variability", "",
              "Within-seed gaps compare the two fresh processes on the same input and seed. Between-seed gaps "
              "compare the two seed means. Percentage gaps divide the absolute gap by the pair mean.", "",
              "| Endpoint | Packed within % | Average within % | Packed between seeds % | Average between seeds % |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label, ep in summary["endpoints"].items():
        values = [format_number((ep["variation"][method]["gap_percent"] or {}).get(k))
                  for k in ("within", "between_seeds") for method in METHODS]
        lines.append("| " + label + " | " + " | ".join(values) + " |")
    lines += ["", "## Resources and delivery", "",
              "| Metric | Packed median / max | Average median / max | Matched median difference | Matched median change % | Matched n |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, row in summary["resources"].items():
        values = [" / ".join(format_number(row[a].get(k)) for k in ("median", "max")) for a in METHODS]
        lines.append(f"| {label} | " + " | ".join(values) +
                     f" | {format_number(row['matched_median_difference'])} | "
                     f"{format_number(row['matched_median_change_percent'])} | {row['matched_n']} |")
    for a in METHODS:
        counts = ", ".join(f"{status} {n}" for status, n in sorted(summary["delivery"][a].items()))
        lines.extend(("", f"- {a.capitalize()} attempts (16 scheduled) — {counts}."))
    lines.extend(("", "[Protocol](protocol.md) · [Fresh input receipt](fresh_packets.json) "
                  "· [Per-case CSV](per_case.csv) · [Raw gaps and reduction](summary.json) "
                  "· [Scored rows](rows.json) · [Prediction and terminal receipt hashes](model_predictions.json)", ""))
    (PUBLIC / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    scored_path = PUBLIC / "rows.json"
    scored = read(scored_path)
    manifest = read(PREDICTIONS)
    require(scored["predictions_sha256"] == sha(PREDICTIONS) and
            manifest["registration_sha256"] == sha(REGISTER), "Changed registration or prediction escrow")
    rows = scored["rows"]
    require(len(rows) == 32 and [r["id"] for r in rows] == [r["id"] for r in manifest["rows"]],
            "Scored roster diverges from prediction escrow")
    supports = {}
    for r in rows:
        if r["status"] == "completed":
            require(set(r["geometry"]) == {"native", "supplied"}, "Missing primary or guardrail readout")
            for key, values in r["geometry"].items():
                identity = r["room"], key
                support = values["valid_points"], values["protocol"]
                require(support == supports.setdefault(identity, support), "Changed scoring support")
    n = sum(r["status"] == "completed" for r in rows)
    endpoints = reduce(rows)
    gate = n == 32 and all(ep["overall"]["change_percent"] <= (-1 if label.startswith("native") else 1)
                           for label, ep in endpoints.items())
    summary = dict(scored=n, gate=gate, endpoints=endpoints, resources=resources(rows),
                   delivery={a: dict(Counter(r["status"] for r in rows if r["method"] == a)) for a in METHODS},
                   scored_rows_sha256=sha(scored_path))
    export_csv(rows)
    seal(PUBLIC / "summary.json", summary)
    report(summary)


if __name__ == "__main__":
    main()
