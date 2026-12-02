"""Score and report the sealed step-8 holdout study on CPU."""
import argparse
import csv
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from tco_final_ln_protocol import ROOT, read, seal, sha

STUDY = "tco_step8_holdout_v2"
PUBLIC = ROOT / "results" / "tco_step8_holdout_v1"
PRIVATE = ROOT / "reports" / STUDY
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
RELEASE = PUBLIC / "launch_rows.json"
METHODS = ("step8", "effective_mean", "final10")
SEEDS = (7, 77)
READOUTS = ("native", "supplied")
METRICS = ("accuracy_mm", "completeness_mm")
CONTRASTS = (("step8", "final10"), ("effective_mean", "final10"), ("effective_mean", "step8"))
LIMIT_S = 210
LIMIT_BYTES = int(8.75 * 2**30)
RESOURCES = {
    "occupied_seconds": ("Occupied seconds", 1),
    "cold_seconds": ("Cold process seconds", 1),
    "scene_seconds": ("Warm native seconds", 1),
    "peak_allocated": ("Peak live GiB", 2**30),
    "peak_reserved": ("Peak reserved GiB", 2**30),
    "supplied_scene_seconds": ("Supplied diagnostic seconds", 1),
    "supplied_peak_allocated": ("Supplied diagnostic live GiB", 2**30),
    "supplied_peak_reserved": ("Supplied diagnostic reserved GiB", 2**30),
    "allocation_retries": ("Allocation retries", 1),
    "oom_count": ("CUDA OOM events", 1),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def registry():
    roster = read(PUBLIC / "input_roster.json")
    sites = [room["slug"] for room in roster["fresh"]]
    office = roster["office"]["slug"]
    require(len(set(sites + [office])) == 5, "Expected four fresh sites plus historical Office")
    return roster, sites, office


def verify_release(release, sites):
    require(release["registration_sha256"] == sha(MANIFEST), "Run release does not match registration")
    rows = release["rows"]
    require(len(rows) == 40 and len({row["id"] for row in rows}) == 40,
            "Expected exactly 40 distinct standalone and shared invocations")
    require(all(row["status"] in ("completed", "timeout", "oom", "late", "error", "provisioning", "interrupted")
                for row in rows),
            "Scoring requires all 40 terminal")
    require(all(row["phase"] in ("quality", "resource") for row in rows), "Invalid launch phase")
    quality = Counter((row["slug"], row["seed"]) for row in rows if row["phase"] == "quality")
    resource = Counter((row["slug"], row["seed"], row["method"]) for row in rows if row["phase"] == "resource")
    require(quality == Counter(product(sites, SEEDS)), "Unexpected quality roster")
    require(resource == Counter(product(sites, SEEDS, METHODS)), "Unexpected standalone resource roster")


def score_release():
    import score_tco_fixed_camera as scorer

    roster, sites, office = registry()
    release = read(RELEASE)
    verify_release(release, [*sites, office])
    launch_rows = release["rows"]
    tasks = release["tasks"]
    expected = set(product(sites + [office], SEEDS, METHODS))
    identities = [(task["job"]["slug"], task["job"]["seed"], task["job"]["method"]) for task in tasks]
    require(len(set(identities)) == len(identities) and set(identities) <= expected,
            "Invalid released scoring job identities")
    completion = {(row["slug"], row["seed"]) for row in launch_rows
                  if row["phase"] == "quality" and row["status"] == "completed"}
    require(set(identities) == {(*block, method) for block in completion for method in METHODS},
            "Expected exactly three heads for every completed quality trajectory")
    packet_root = Path(roster["packet_root"])
    if tasks:
        with patch.multiple(scorer, PRIVATE=PRIVATE, PUBLIC=PUBLIC, STUDY=STUDY,
                            PREP=packet_root, FRESH_PREP=packet_root):
            scorer.launch(tasks, independent=False)
    observations = []
    for task in tasks:
        job = task["job"]
        score_path = PRIVATE / "scores" / "first" / f'{job["id"]}.json'
        value = read(score_path)
        require(value["receipt_sha256"] == task["receipt_sha256"], "Scoring receipt differs from escrow")
        result = dict(id=job["id"], slug=job["slug"], seed=job["seed"], method=job["method"],
                      score_sha256=sha(score_path), receipt_sha256=value["receipt_sha256"])
        for part in value["rows"]:
            readout = part["readout"]
            if readout in READOUTS:
                result[readout] = {key: part[key] for key in (*METRICS, "valid_points", "emitted_points",
                                                              "protocol", "input_sha256", "reference_sha256")}
        require("native" in result, "Required native endpoint is absent")
        observations.append(result)
    seal(PUBLIC / "scored_heads.json", dict(launch_rows_sha256=sha(RELEASE), rows=observations))


def delta(candidate, comparator):
    return {"mm": candidate - comparator, "percent": 100 * (candidate / comparator - 1)}


def summarize_quality(observations, sites, office):
    all_sites = sites + [office]
    indexed = {(row["slug"], row["seed"], row["method"]): row for row in observations}
    require(len(indexed) == len(observations), "Duplicate score")
    details = {}
    for readout, metric in product(READOUTS, METRICS):
        panels = {}
        for site in all_sites:
            seed_values = {}
            for seed in SEEDS:
                heads = [indexed.get((site, seed, method), {}).get(readout) for method in METHODS]
                available = [head for head in heads if head is not None]
                support_keys = ("valid_points", "emitted_points", "protocol", "input_sha256", "reference_sha256")
                require(all(all(head[key] == available[0][key] for key in support_keys)
                            for head in available), f"Scoring support differs at {site} seed {seed}")
                values = {method: head[metric] for method, head in zip(METHODS, heads) if head is not None}
                require(all(isfinite(value) and value > 0 for value in values.values()),
                        f"Invalid {site} seed {seed} distance")
                seed_values[str(seed)] = values
            block = {"seed_values": seed_values, "complete": all(len(vals) == 3 for vals in seed_values.values())}
            if block["complete"]:
                pools = {method: [values[method] for values in seed_values.values()] for method in METHODS}
                block["means"] = {method: mean(values) for method, values in pools.items()}
                block["seed_gaps"] = {method: {"mm": abs(a - b), "percent": 100 * abs(a - b) / mean((a, b))}
                                      for method, (a, b) in pools.items()}
                block["effects"] = {}
                for lhs, rhs in CONTRASTS:
                    effects = [delta(values[lhs], values[rhs]) for values in seed_values.values()]
                    block["effects"][f"{lhs}/{rhs}"] = {key: mean(item[key] for item in effects)
                                                        for key in ("mm", "percent")}
            panels[site] = block
        complete = [panels[site] for site in sites if panels[site]["complete"]]
        endpoint = dict(sites=panels, fresh_n=len(complete))
        if complete:
            endpoint["fresh_means"] = {method: mean(site["means"][method] for site in complete)
                                       for method in METHODS}
            endpoint["seed_gaps"] = {
                method: {key: mean(site["seed_gaps"][method][key] for site in complete)
                         for key in ("mm", "percent")} for method in METHODS
            }
            endpoint["fresh_effects"] = {}
            for lhs, rhs in CONTRASTS:
                contrast = f"{lhs}/{rhs}"
                effects = [site["effects"][contrast] for site in complete]
                pct = [effect["percent"] for effect in effects]
                loo = [mean(pct[:i] + pct[i + 1:]) for i in range(len(pct))] if len(pct) > 1 else []
                endpoint["fresh_effects"][contrast] = dict(
                    mm=mean(effect["mm"] for effect in effects), percent=mean(pct),
                    favorable=sum(value < 0 for value in pct), above_five=sum(value > 5 for value in pct),
                    below_minus_five=sum(value < -5 for value in pct),
                    loo_percent_range=[min(loo), max(loo)] if loo else None,
                    ceiling_pass=(mean(pct) <= 5) if len(complete) == 4 else None,
                )
        details[f"{readout} {metric}"] = endpoint
    return details


def summarize_cost(rows):
    pairs = {(row["slug"], row["seed"], row["method"]): row for row in rows}
    require(len(pairs) == len(rows), "Duplicate standalone resource attempt")
    summary = {}
    for (key, (label, divisor)) in RESOURCES.items():
        methods = {}
        for method in METHODS:
            values = [row[key] / divisor for row in rows if row["method"] == method
                      and row["status"] == "completed" and row.get(key) is not None]
            methods[method] = dict(n=len(values), median=median(values) if values else None,
                                   max=max(values) if values else None)
        matched = {}
        for lhs, rhs in CONTRASTS:
            differences, ratios = [], []
            for (slug, seed, method), left in pairs.items():
                right = pairs.get((slug, seed, rhs), {})
                if (method == lhs and left["status"] == right.get("status") == "completed"
                        and left.get(key) is not None and right.get(key) is not None):
                    differences.append((left[key] - right[key]) / divisor)
                    if right[key] > 0:
                        ratios.append(100 * (left[key] / right[key] - 1))
            matched[f"{lhs}/{rhs}"] = dict(n=len(differences), median=median(differences) if differences else None,
                                          range=[min(differences), max(differences)] if differences else None,
                                          percent=median(ratios) if ratios else None)
        summary[label] = dict(methods=methods, matched=matched)
    caps = {}
    for method in METHODS:
        block = [row for row in rows if row["method"] == method]
        def within_cap(row):
            peaks = [row[key] for key in ("peak_allocated", "supplied_peak_allocated")
                     if row.get(key) is not None]
            occupied = row.get("occupied_seconds")
            return (row["status"] == "completed" and occupied is not None and 0 < occupied <= LIMIT_S
                    and row.get("peak_allocated") is not None and 0 < max(peaks) <= LIMIT_BYTES)
        caps[method] = dict(completed=sum(row["status"] == "completed" for row in block),
                            both_limits=sum(within_cap(row) for row in block), scheduled=10)
    order = {method: Counter() for method in METHODS}
    for slug, seed in dict.fromkeys((row["slug"], row["seed"]) for row in rows):
        block = [row["method"] for row in rows if (row["slug"], row["seed"]) == (slug, seed)]
        for position, method in enumerate(block, start=1):
            order[method][str(position)] += 1
    return dict(metrics=summary, caps=caps, order={method: dict(counts) for method, counts in order.items()})


def csv_write(path, rows):
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def write_report(details, costs, sites, office, observations, rows):
    lines = ["# Step-8 readout holdout", "",
             f"{len(observations)}/30 quality heads scored from up to 10 shared optimizer trajectories. "
             f"{sum(item['completed'] for item in costs['caps'].values())}/30 standalone runs completed. "
             "Lower directed distances are better. The four fresh sites receive equal weight, and Office is reported separately.", "",
             "The first standalone step-8 invocation under the original registration ended in a receipt-bookkeeping "
             "error after training. No scores were opened. The original receipt and registration were retained, and "
             "the full 40-run panel was registered again with the same inputs, seeds, order and limits before running "
             "the corrected worker. Counts below refer to that corrected registration.", ""]
    primary = [details[f"native {metric}"] for metric in METRICS]
    for lhs, rhs in CONTRASTS:
        contrast = f"{lhs}/{rhs}"
        effects = [endpoint.get("fresh_effects", {}).get(contrast, {}) for endpoint in primary]
        if any(effect.get("ceiling_pass") is None for effect in effects):
            lines.append(f"- **{contrast}** has incomplete fresh-site coverage for judging both native ceilings.")
        else:
            result = "met both" if all(effect["ceiling_pass"] for effect in effects) else "exceeded at least one"
            lines.append(f"- **{contrast}** changed native accuracy by {effects[0]['percent']:+.2f}% "
                         f"and completeness by {effects[1]['percent']:+.2f}%. It {result} of the +5% ceilings.")
    lines.extend(["", "The evaluator fits a per-readout Umeyama similarity transform on fixed masked correspondences, "
             "then applies point-to-point rigid ICP with a 0.1 m correspondence limit. The distances describe aligned "
             "surface geometry. Supplied cameras are a secondary diagnostic.", "",
             "| Readout and endpoint | Site | Step 8 mm | Mean 6–10 mm | PackedStorage10 mm | "
             "Step 8 vs 10 % | Mean vs 10 % | Mean vs 8 % |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label, item in details.items():
        for site in [*sites, None, office]:
            block = (item["sites"][site] if site is not None else
                     dict(means=item.get("fresh_means", {}), effects=item.get("fresh_effects", {})))
            name = f"Fresh mean ({item['fresh_n']}/4)" if site is None else f"Office ({site})" if site == office else site
            values = [fmt(block.get("means", {}).get(method)) for method in METHODS]
            effects = [fmt(block.get("effects", {}).get(f"{a}/{b}", {}).get("percent"), 2) for a, b in CONTRASTS]
            lines.append("| " + " | ".join((label, name, *values, *effects)) + " |")
    lines.extend(["", "## Paired fresh-site effects", "",
                  "Deltas average seed-level pairs, then sites. The ceiling is evaluated separately for each endpoint. "
                  "Positive deltas indicate worsening. Site counts describe heterogeneity within the panel.", "",
                  "| Endpoint | Contrast | Δ mm | Δ % | Favorable | Sites > +5% | Sites < −5% | Leave-one-site-out % | +5% ceiling |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"])
    for label, item in details.items():
        for a, b in CONTRASTS:
            contrast = f"{a}/{b}"
            effect = item.get("fresh_effects", {}).get(contrast, {})
            spread = effect.get("loo_percent_range")
            ceiling = {None: "Incomplete", True: "Pass", False: "Exceeds"}[effect.get("ceiling_pass")]
            cells = [label, contrast, fmt(effect.get("mm")), fmt(effect.get("percent"), 2),
                     str(effect.get("favorable", "—")), str(effect.get("above_five", "—")),
                     str(effect.get("below_minus_five", "—")),
                     " to ".join(fmt(p, 2) for p in spread) if spread else "—", ceiling]
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Seed sensitivity", "",
                  "Mean absolute seed-to-seed gap within a site, divided by the corresponding two-seed mean for the "
                  "percentage. These runs do not estimate within-seed rerun variation.", "",
                  "| Endpoint | Cohort | Step 8 mm (%) | Mean 6–10 mm (%) | PackedStorage10 mm (%) |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for label, item in details.items():
        for name, gaps in (("Fresh", item.get("seed_gaps", {})), ("Office", item["sites"][office].get("seed_gaps", {}))):
            cells = [f"{fmt(gaps[method]['mm'])} ({fmt(gaps[method]['percent'], 2)}%)" if method in gaps else "—"
                     for method in METHODS]
            lines.append("| " + " | ".join((label, name, *cells)) + " |")
    lines.extend(["", "## Standalone local RTX 3080 resources", "",
                  "Occupied wall time covers process setup, both readouts, output I/O and teardown. Native and "
                  "supplied diagnostic timings and peaks are reported separately where captured. The 8.75 GiB limit "
                  "uses peak live allocator bytes.", "",
                  "| Metric | Step 8 median / max (n) | Mean 6–10 median / max (n) | PackedStorage10 median / max (n) | "
                  "Step 8 vs 10 median Δ (%) | Mean vs 10 median Δ (%) | Mean vs 8 median Δ (%) |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label, values in costs["metrics"].items():
        method_cells = [f"{fmt(item['median'])} / {fmt(item['max'])} ({item['n']})" for item in values["methods"].values()]
        paired_cells = [f"{fmt(item['median'])} ({fmt(item['percent'], 2)}%; n={item['n']})"
                        for item in values["matched"].values()]
        lines.append("| " + " | ".join((label, *method_cells, *paired_cells)) + " |")
    lines.append("")
    for method, item in costs["caps"].items():
        lines.append(f"- {method} met both the 210 s and 8.75 GiB limits in "
                     f"{item['both_limits']}/{item['scheduled']} scheduled runs.")
    lines.extend(["", "| Standalone method | First | Second | Third |",
                  "| --- | ---: | ---: | ---: |"])
    for method, counts in costs["order"].items():
        lines.append(f"| {method} | {counts.get('1', 0)} | {counts.get('2', 0)} | {counts.get('3', 0)} |")
    lines.extend(["", "The four fresh sites and two fixed seeds support a descriptive comparison. "
                  "Office is a historical challenge case and contributes no weight to the fresh-site means. "
                  "The CSVs include seed-level distances and all standalone terminal rows.", ""])
    (PUBLIC / "report.md").write_text("\n".join(lines), encoding="utf-8")
    quality_rows = []
    for item in observations:
        base = {key: value for key, value in item.items() if key not in READOUTS}
        for readout in READOUTS:
            if readout in item:
                endpoint = item[readout]
                quality_rows.append(dict(base, readout=readout, **endpoint))
    csv_write(PUBLIC / "quality.csv", quality_rows)
    csv_write(PUBLIC / "cost.csv", rows)


def report_release():
    _, sites, office = registry()
    scored = read(PUBLIC / "scored_heads.json")
    require(scored["launch_rows_sha256"] == sha(RELEASE), "Scored heads predate a changed run release")
    launch = read(RELEASE)
    resources = [row for row in launch["rows"] if row["phase"] == "resource"]
    require(len(resources) == 30, "Expected 30 standalone resource outcomes")
    details = summarize_quality(scored["rows"], sites, office)
    costs = summarize_cost(resources)
    seal(PUBLIC / "summary.json", dict(launch_rows_sha256=sha(RELEASE), fresh_sites=sites, office=office,
                                      endpoints=details, resource=costs))
    write_report(details, costs, sites, office, scored["rows"], resources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "report", "all"))
    stage = parser.parse_args().stage
    if stage in ("score", "all"):
        score_release()
    if stage in ("report", "all"):
        report_release()


if __name__ == "__main__":
    main()
