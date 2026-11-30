"""Synthesize published ten-update results without opening references or running models."""
import argparse
import json
from pathlib import Path
from statistics import mean

from report_tco_fixed_camera_cache import DRAWS, comparison

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/tco_frontier_v1"
FRESH = ROOT / "results/tco_ten_fresh_fixed_v1"
OUTPUT = ROOT / "results/tco_ten_phase1"
ERRORS = ("accuracy_mm", "completeness_mm")
ARMS = ("Cache10", "Narrow", "PackedDirect10", "PackedStorage10")
COHORTS = (
    ("primary_3080", "Original RTX 3080"),
    ("extended_3080", "Longer-deadline RTX 3080"),
    ("mixed_device_original_allowance", "Original + RTX 3090 Office"),
    ("mixed_device_and_extended_allowance", "Longer deadline + RTX 3090 Office1017"),
)
RESOURCE_FIELDS = ("scene_seconds", "cold_seconds", "peak_allocated_bytes", "peak_reserved_bytes")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def relative(ratio):
    return f"{100 * (ratio - 1):+.2f}%"


def effect(metric):
    if metric is None:
        return "—"
    return f'{relative(metric["ratio"])} ({relative(metric["upper_95"])})'


def distance(metric):
    if metric is None:
        return "—"
    return f'{metric["equal_room_control"]:.2f} → {metric["equal_room_candidate"]:.2f}'


def ratio_text(metric):
    if metric is None:
        return "—"
    return f'{metric["ratio"]:.3f} ({metric["upper_95"]:.3f})'


def display_site(site):
    if site.startswith("arkitscenes/arkit/"):
        visit, video = site.removeprefix("arkitscenes/arkit/").split("/")
        return f"ARKitScenes {visit}, video {video}"
    if site.startswith("hypersim/hypersim/"):
        scene, camera = site.removeprefix("hypersim/hypersim/").split("/")
        return f"Hypersim {scene}, {camera}"
    return site


def extended_upper(result):
    """Use the existing paired room/seed bootstrap on the observed extended pairs."""
    rooms = {}
    index = {}
    for block in result["blocks"]:
        room = f'{block["dataset"]}/{block["room"]}'
        seed = block["seed"]
        rooms.setdefault(room, []).append(seed)
        index[room, "PackedStorage10", seed] = {**block["match"], **block["packed"]}
        index[room, "Full10", seed] = {**block["match"], **block["full"]}
    metrics = comparison(index, rooms, "PackedStorage10", "Full10", ERRORS, draws=DRAWS)["metrics"]
    for field in ERRORS:
        assert abs(metrics[field]["ratio"] - result["equal_room_ratios"][field]) < 1e-12
    return tuple(metrics[field]["upper_95"] for field in ERRORS)


def archived_results(lines, pareto, sensitivity, resources):
    lines.extend([
        "## Exposed development rooms", "",
        "All four methods below use supplied cameras and their own final scale. PackedStorage10 stores "
        "frozen projections in BF16 and reuses source-view depth activations. Full10 and PackedStorage10 "
        "update the same 384 LoRA tensors. The original RTX 3080 delivered 12/15 Full10 and 15/15 "
        "PackedStorage10 cases. The resource and quality estimates here use the same 12 delivered pairs.",
        "",
        "| Method | Accuracy change (95% upper) | Completeness change (95% upper) | Warm speedup | Peak live saving |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        row = pareto["optimized"][arm]
        acc, comp, elapsed, live = row["primary_ratios"]
        upper_acc, upper_comp, *_ = row["one_sided_95_upper_ratios"]
        lines.append(f"| {arm} | {relative(acc)} ({relative(upper_acc)}) | "
                     f"{relative(comp)} ({relative(upper_comp)}) | {1/elapsed:.2f}× | {100*(1-live):.2f}% |")
    lines.extend([
        "",
        "PackedStorage10 alone met both +5% error point limits, 1.25× speed and 20% peak live saving. "
        "Its completeness upper bound was +5.05%, above the +5% allowance. Chess completeness error "
        "rose 8.30% and Electro accuracy error rose 6.68%.",
        "",
        "| Archived PackedStorage10 resource subset | Pairs | Warm speedup | Cold time saved | Live peak saved | Reserved peak saved |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for key, count, label in (
        ("available", "matched_pairs", "All delivered pairs"),
        ("retry_free", "retry_free_pairs", "Retry-free, ETH3D only"),
    ):
        metrics = resources[key]["metrics"]
        warm, cold, live, reserved = (metrics[field]["ratio"] for field in (
            "scene_seconds", "cold_seconds", "peak_allocated_bytes", "peak_reserved_bytes"))
        lines.append(f"| {label} | {resources[count]} | {1/warm:.2f}× | {100*(1-cold):.2f}% | "
                     f"{100*(1-live):.2f}% | {100*(1-reserved):.2f}% |")
    lines.extend([
        "",
        "Warm time starts with a CPU-resident model and ends with a CPU surface. Cold time includes "
        "checkpoint loading. Original total occupied time including failed attempts was 175.47 min "
        "for Full10 and 14.27 min for PackedStorage10 across 15 scheduled cases.",
        "",
        "| Archived geometry cohort | Paired blocks | Accuracy, Full → Packed (mm) | Accuracy change (95% upper) | Completeness, Full → Packed (mm) | Completeness change (95% upper) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    points = []
    for key, label in COHORTS:
        result = sensitivity[key]
        cells = [label, f'{result["paired_blocks"]}/15']
        ratios = result["equal_room_ratios"]
        bounds = (None, None)
        if key == "primary_3080":
            bounds = pareto["optimized"]["PackedStorage10"]["one_sided_95_upper_ratios"][:2]
        elif key == "extended_3080":
            bounds = extended_upper(result)
        for field, upper in zip(ERRORS, bounds):
            averages = [mean(room[field][arm] for room in result["rooms"].values()) for arm in ("full", "packed")]
            change = relative(ratios[field])
            if upper is not None:
                change += f" ({relative(upper)})"
            cells.extend((f"{averages[0]:.2f} → {averages[1]:.2f}", change))
        lines.append("| " + " | ".join(cells) + " |")
        points.append((f'{label} ({result["paired_blocks"]}/15)', tuple(ratios[field] for field in ERRORS), bounds))
    lines.extend([
        "",
        "Longer-deadline RTX 3080 adds the matched Fire117 and Office117 runs from the registered "
        "3,600 s archive snapshot. The original 1,200 s results retain their missing Full10 cases. "
        "The longer-deadline bounds use the same paired room/seed bootstrap and describe the observed "
        "14-pair snapshot. The RTX 3090 sensitivity contributes Office Full10 geometry only. "
        "[Original development](../tco_frontier_v1/ORIGINAL_DEVELOPMENT.md) · "
        "[Four-arm comparison](../tco_frontier_v1/four_arm_pareto/README.md) · "
        "[Recovered triplets and absolute room medians](../tco_frontier_v1/ten_recovered_sensitivity/REPORT.md)", "",
        "### Outlier controls", "",
        "- Chess completeness moved **20.15 → 20.39 → 21.82 mm** from Full10 to PackedDirect10 to "
        "PackedStorage10. Most of the median increase appears after adding storage to the packed path. "
        "At seed 117, holding supplied cameras and either arm’s final multiplier fixed left "
        "incremental storage regressions of +13.40% and +8.08%. Seed effects varied.",
        "- Electro accuracy moved **86.91 → 91.54 → 92.71 mm**. The packing step crossed +5%. "
        "At seed 17, the +6.88% packing gap reversed when the supplied cameras and either arm’s "
        "final multiplier were shared (−3.89% and −5.17%). The upstream numerical mechanism remains unresolved.",
        "- Courtyard improved relative to supplied Full10. Holding the supplied cameras fixed, "
        "the shared starting multiplier improved PackedStorage10 from **375.33/286.73 mm** to "
        "**340.70/250.35 mm**. Office latency coincided with allocator retries and low free memory. "
        "Passive samples leave the operation-level stall mechanism unresolved.",
        "", "[Matched outlier controls and limitations](../tco_frontier_v1/ten_outlier_controls/REPORT.md)", "",
    ])
    return points


def fresh_site_table(lines, cohorts):
    lines.extend(["### Fresh supplied-camera results by site", "",
        "Each row uses the median over the matched seeds at that site. The dataset tables above give "
        "the one-sided 95% upper bounds.", "",
        "| Site | Seeds matched | Accuracy, Full → Packed (mm) | Completeness, Full → Packed (mm) | Warm speedup | Live peak saved |",
        "|---|---:|---:|---:|---:|---:|"])
    for key in ("arkit", "hypersim"):
        score = cohorts[key]["scores"]["supplied"]
        registered_per_site = score["registered_pairs"] // cohorts[key]["registered_sites"]
        for site, seeds in sorted(score["observed_seeds"].items()):
            cells = [display_site(site), f"{len(seeds)}/{registered_per_site}"]
            metrics = score["per_room"].get(site)
            if metrics:
                for field in ERRORS:
                    metric = metrics[field]
                    cells.append(f'{metric["control"]:.2f} → {metric["candidate"]:.2f} ({relative(metric["ratio"])})')
                cells.append(f'{1 / metrics["scene_seconds"]["ratio"]:.2f}×')
                cells.append(f'{100 * (1 - metrics["peak_allocated_bytes"]["ratio"]):.2f}%')
            else:
                cells.extend(["—"] * 4)
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")


def fresh_results(lines, publication, diagnostics=False):
    lines.extend(["## Fresh datasets", ""])
    if publication is None:
        lines.extend(["This edition contains archived results. ARKitScenes Validation and Hypersim test "
                      "results are pending publication of the sealed paired scores and cohort verdicts.", ""])
        return []
    points = []
    if publication["two_dataset_pass"]:
        lines.extend(["Both fresh cohorts met the registered quality and resource criteria.", ""])
    else:
        lines.extend(["The study did not establish a pass on both fresh cohorts.", ""])
    explanations = {
        "pass": "Met both quality bounds and both resource point criteria.",
        "point_miss": "At least one registered point estimate missed its criterion.",
        "inconclusive": "The point estimates met the criteria. At least one quality upper bound exceeded +5%.",
        "incomplete": "The frozen test requires complete paired scores and independent rescoring.",
    }
    for key in ("arkit", "hypersim"):
        cohort = publication["cohorts"][key]
        exposure = cohort["exposure"]
        supplied = cohort["scores"]["supplied"]
        metrics = supplied["metrics"]
        state = cohort["verdict"]
        verdict = state.replace("_", " ").capitalize()
        gates = ", ".join(f'{field.replace("_", " ")} {value.replace("_", " ")}'
                          for field, value in cohort["gates"].items())
        lines.extend([
            f'### {exposure["name"]}', "",
            f'**{verdict}.** {explanations[state]} {cohort["registered_sites"]} registered sites, '
            f'seeds 7, 77 and 777. Reference surface source is {exposure["reference"]}. {exposure["scope"]}', "",
            f"Gate decisions were {gates}.", "",
            "| Readout | Scored pairs | Sites represented | Accuracy, Full → Packed (mm) | Change (95% upper) | Completeness, Full → Packed (mm) | Change (95% upper) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for endpoint in ("supplied", "native"):
            score = cohort["scores"][endpoint]
            a, c = (score["metrics"].get(field) for field in ERRORS)
            sites = sum(bool(seeds) for seeds in score["observed_seeds"].values())
            lines.append(f'| {endpoint.capitalize()} | {score["observed_pairs"]}/{score["registered_pairs"]} | '
                         f'{sites}/{cohort["registered_sites"]} | '
                         f"{distance(a)} | {effect(a)} | {distance(c)} | {effect(c)} |")
        lines.extend(["", "| Resource | Supplied Packed/Full (95% upper) | Native Packed/Full (95% upper) |",
                      "|---|---:|---:|"])
        native = cohort["scores"]["native"]["metrics"]
        for field, label in (
            ("scene_seconds", "Warm scene seconds"),
            ("cold_seconds", "Cold scene seconds"),
            ("peak_allocated_bytes", "Peak live bytes"),
            ("peak_reserved_bytes", "Peak reserved bytes"),
        ):
            lines.append(f"| {label} | {ratio_text(metrics.get(field))} | {ratio_text(native.get(field))} |")
        retry_cells = []
        for endpoint in ("supplied", "native"):
            retry = cohort["retry_free_warm"][endpoint]
            retry_cells.append(
                f'{retry["equal_site_ratio"]:.3f} ({retry["paired_seeds"]} pairs, {retry["sites"]} sites)'
                if retry["paired_seeds"] else "—")
        lines.append(f"| Warm seconds, retry-free matched pairs | {' | '.join(retry_cells)} |")
        occupancy = cohort["scores"]["occupied"]["metrics"].get("occupied_seconds")
        lines.append(f"| Matched completed case occupied seconds | {ratio_text(occupancy)} | — |")
        warm, live = metrics.get("scene_seconds"), metrics.get("peak_allocated_bytes")
        if warm and live:
            lines.extend(["", f'Supplied point estimates give {1/warm["ratio"]:.2f}× warm speedup '
                          f'and {100*(1-live["ratio"]):+.2f}% peak live saving.'])
        if not cohort["retry_free_warm"]["supplied"]["paired_seeds"]:
            lines.extend(["", "There were zero matched supplied pairs without CUDA allocator retries."])
        upper_misses = [field.removesuffix("_mm") for field in ERRORS
                        if field in metrics and metrics[field]["upper_95"] > 1.05]
        if upper_misses:
            lines.extend(["", f'The observed supplied upper bound exceeded +5% for {" and ".join(upper_misses)}.'])
        lines.extend(["", "| Method | Delivered in 600 s | Occupied minutes across registered cases |", "|---|---:|---:|"])
        for arm in ("Full10", "PackedStorage10"):
            cost = cohort["cost"][arm]
            lines.append(f'| {arm} | {cost["delivered_within_deadline"]}/{cost["registered"]} | '
                         f'{cost["occupied_seconds"]/60:.2f} |')
        flags = [flag for flag in cohort["outliers"] if flag["seed"] is None and flag["endpoint"] == "supplied"]
        if flags:
            by_site = {}
            for flag in flags:
                field = flag["field"].removesuffix("_mm").replace("_", " ")
                by_site.setdefault(flag["room"], []).append(f'{field} {relative(flag["ratio"])}')
            flagged = [f'{display_site(site)} ({", ".join(values)})' for site, values in by_site.items()]
            lines.extend(["", "Supplied site-level flags include " + " and ".join(flagged) + "."])
        lines.append("")
        if all(field in metrics for field in ERRORS):
            label = f'{exposure["name"]}, supplied ({supplied["observed_pairs"]}/{supplied["registered_pairs"]})'
            points.append((label, tuple(metrics[field]["ratio"] for field in ERRORS),
                           tuple(metrics[field]["upper_95"] for field in ERRORS)))
    fresh_site_table(lines, publication["cohorts"])
    links = ("[Fresh verdict and per-dataset results](../tco_ten_fresh_fixed_v1/fresh_verdict.md) · "
             "[Full joined score table](../tco_ten_fresh_fixed_v1/fresh_rows.json) · "
             "[Terminal and occupied-time receipts](../tco_ten_fresh_fixed_v1/sealed_model_predictions.json) · "
             "[Independent numerical audit](../../scripts/verify_tco_ten_phase1_fresh.py)")
    if diagnostics:
        links += " · [Fresh outlier diagnostics](../tco_ten_fresh_fixed_v1/OUTLIERS.md)"
    lines.extend([
        "Each dataset has its own decision. The supplied-camera quality gate uses the point estimates "
        "and one-sided 95% upper bounds against +5%. The resource gate requires ratios below 1 for warm "
        "time and peak live allocation. Native cameras are secondary. The delivery count includes only "
        "sealed completions within each case’s one 600 s occupied opportunity. "
        "Unscored and unmatched cases do not enter metric ratios.", "", links, "",
    ])
    if diagnostics:
        lines.extend(["### Fresh outlier controls", "",
            "Removing ARKitScenes 382319 shifts the observed supplied averages to **+0.93% accuracy error** "
            "and **+0.38% completeness error**. At ARKitScenes 382321 seed 7, the accuracy gap changed with "
            "the common depth multiplier, while the completeness gap persisted under both common multipliers. "
            "The tested Hypersim gaps also persisted under both common multipliers, localizing those differences "
            "to the saved depth and its supplied readout. The upstream numerical mechanism remains unresolved. "
            "[Matched site and crossed readout controls](../tco_ten_fresh_fixed_v1/OUTLIERS.md)", ""])
    return points


def add_deadline_sensitivity(lines):
    from score_tco_ten_fresh_rtx3090_recovery import SOURCE, PREDICTIONS, occupied_delivery

    cases = {case["id"]: case for case in read(PREDICTIONS)["cases"]}
    delivery = occupied_delivery(read(SOURCE)["jobs"], cases)
    names = {"arkit": "ARKitScenes Validation", "hypersim": "Hypersim test"}
    lines.extend(["### Retrospective RTX 3080 delivery at 210 s", "",
                  "The original registration gave each case one 600 s occupied opportunity. The 210 s "
                  "column applies a shorter threshold after the fact to that same sealed ledger.", "",
                  "| Dataset | Method | Delivered within 210 s | Delivered within 600 s |",
                  "|---|---|---:|---:|"])
    for key, arms in delivery.items():
        for arm, counts in arms.items():
            lines.append(f'| {names[key]} | {arm} | {counts["210"]}/18 | {counts["600"]}/18 |')
    lines.append("")


def add_recovery_sensitivity(lines):
    from score_tco_ten_fresh_rtx3090_recovery import RECOVERY_GPU, bind_gpu

    points = []
    names = {"arkit": "ARKitScenes Validation", "hypersim": "Hypersim test"}
    ledgers = [(gpu, path) for gpu in RECOVERY_GPU.values()
               for path in sorted(gpu.public.glob("*/sensitivity.json"))]
    for profile, path in ledgers:
        evidence = read(path)
        gpu = bind_gpu(profile, evidence["gpu"], evidence.get("compute_capability"))
        if evidence["hardware_namespace"] != gpu.namespace:
            raise ValueError(f"Recovery hardware differs from the publication path {path}")
        block_rows = evidence["recovery_blocks"]
        occupied = [block["remote_occupied_seconds"] for block in block_rows if block["remote_state"] == "completed"]
        lines.extend([f"### Supplemental {gpu.label} geometry", "",
            "These sensitivities extend the matched geometry pairs using only eligible Full10 recoveries. "
            "Each recovery had a prospective 210 s deadline and a 20 GiB allocator cap. The original RTX 3080 "
            "study and its decisions retain all five timeouts.", ""])
        if occupied:
            lines.extend([f"The {gpu.label} delivered {len(occupied)}/{len(block_rows)} selected Full10 cases "
                          f"in {min(occupied):.2f}–{max(occupied):.2f} occupied seconds per case.", ""])
        lines.extend([
            f"| Dataset | Readout | RTX 3080 pairs → with {gpu.label} recovery | Accuracy change | Completeness change |",
            "|---|---|---:|---:|---:|"])
        for key, endpoints in evidence["cohorts"].items():
            for name in ("supplied", "native"):
                groups = endpoints[name]
                base, recovered = groups["original"], groups["augmented"]
                ratios = tuple(recovered["errors"][field]["ratio"] for field in ERRORS)
                before, after = base["paired_blocks"], recovered["paired_blocks"]
                lines.append(f"| {names[key]} | {name.capitalize()} | {before}/18 → {after}/18 | "
                             f"{relative(ratios[0])} | {relative(ratios[1])} |")
                if name == "supplied" and before < after:
                    points.append((f"{names[key]} + {gpu.label} ({after}/18)", ratios, (None, None)))
        lines.extend(["",
            f"[Recovery coverage, absolute errors and {gpu.label} resources]"
            f"(../tco_ten_fresh_fixed_v1/{gpu.public.name}/{path.parent.name}/README.md)", ""])
        operations = path.with_name("operations.json")
        if operations.is_file():
            run = read(operations)
            quote = run["quote_usd_per_hour"]
            elapsed = run["elapsed_to_verified_stop_upper_bound_seconds"]
            cost = run["estimated_quote_cost_usd"]
            if (run["gpu"] != gpu.device or run["provider_observed_state"] != "stopped"
                    or run["observed_running_rate_usd_per_hour"] != 0
                    or run["persistent_storage_present"]):
                raise ValueError(f"Unexpected provider operations evidence {operations}")
            lines.extend([
                f"The provider confirmed stopped state, zero running rate and no persistent storage at "
                f"{run['provider_stop_verified_utc']}. The {elapsed} s interval from paid start "
                f"gives an estimated upper bound of USD {cost:.5f} at the quote of USD {quote['gpu']:.2f}/h "
                f"for the GPU and USD {quote['temporary_disk']:.3f}/h for the temporary disk. Actual billing was pending. "
                f"[Operations receipt](../tco_ten_fresh_fixed_v1/{gpu.public.name}/{path.parent.name}/operations.json)", "",
            ])
    return points


def plot_quality(points, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(10.5, 1.9 + .53 * len(points)))
    colors = ("#126478", "#973d40")
    for i, (_, ratios, bounds) in enumerate(points):
        for offset, color, ratio, upper in zip((-.13, .13), colors, ratios, bounds):
            x = 100 * (ratio - 1)
            y = i + offset
            ax.scatter(x, y, s=48, color=color, zorder=3)
            if upper is not None:
                end = 100 * (upper - 1)
                ax.hlines(y, x, end, color=color, linewidth=2, zorder=2)
                ax.vlines(end, y - .055, y + .055, color=color)
    ax.axvline(0, color="#525866", linewidth=.9, zorder=0)
    ax.axvline(5, color="#525866", linewidth=.9, linestyle="--", zorder=0)
    ax.set_yticks(range(len(points)))
    ax.set_yticklabels([label for label, _, _ in points])
    ax.set_ylim(len(points) - .6, -.4)
    ax.set_xlabel("Change in surface error vs. matched Full10 (%)")
    ax.set_title("PackedStorage10 with supplied cameras", loc="left", pad=14)
    ax.grid(axis="x", color="#e7e9ed", zorder=0)
    ax.legend(handles=[Line2D([], [], color=color, marker="o", label=label)
                       for color, label in zip(colors, ("Accuracy", "Completeness"))],
              loc="lower center", bbox_to_anchor=(.5, -0.37), ncol=2, frameon=False)
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def plot_resources(resources, publication, path):
    from matplotlib import pyplot as plt

    groups = [("Original RTX 3080 (12 pairs)", resources["available"]["metrics"]),
              ("Retry-free ETH3D (6 pairs)", resources["retry_free"]["metrics"])]
    if publication:
        for key in ("arkit", "hypersim"):
            cohort = publication["cohorts"][key]
            score = cohort["scores"]["supplied"]
            if score["observed_pairs"]:
                groups.append((f'{cohort["exposure"]["name"]} ({score["observed_pairs"]} pairs)',
                               score["metrics"]))
    fig, ax = plt.subplots(figsize=(9.6, 1.95 + .60 * len(groups)))
    markers = ("o", "v", "s", "D")
    labels = ("Warm time", "Cold time", "Peak live", "Peak reserved")
    colors = ("#126478", "#3552a1", "#973d40", "#845839")
    for j, (field, marker, label, color) in enumerate(zip(RESOURCE_FIELDS, markers, labels, colors)):
        rendered = [(metrics[field]["ratio"], i + (j - 1.5) * .12, metrics[field].get("upper_95"))
                    for i, (_, metrics) in enumerate(groups) if field in metrics]
        if rendered:
            x, y, _ = zip(*rendered)
            ax.scatter(x, y, s=48, marker=marker, label=label, color=color, zorder=3)
            for point, offset, upper in rendered:
                if upper is not None:
                    ax.hlines(offset, point, upper, color=color, linewidth=1.5, zorder=2)
                    ax.vlines(upper, offset - .035, offset + .035, color=color)
    ax.axvline(1, color="#525866", linewidth=.9)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([label for label, _ in groups])
    ax.set_ylim(len(groups) - .6, -.4)
    ax.set_xlabel("PackedStorage10 / matched Full10 ratio")
    ax.set_title("Time and peak memory with supplied cameras on RTX 3080", loc="left", pad=14)
    ax.grid(axis="x", color="#e7e9ed")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.44), ncol=4, frameon=False)
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pareto = read(ARCHIVE / "four_arm_pareto/comparison.json")
    sensitivity = read(ARCHIVE / "ten_recovered_sensitivity/checked.json")
    resources = read(ARCHIVE / "cold_resources_original.json")["comparisons"]["PackedStorage10 versus Full10"]["groups"]["all"]
    fresh_path = FRESH / "fresh_verdict.json"
    publication = read(fresh_path) if fresh_path.exists() and not args.archive_only else None
    lines = [
        "# Phase 1 · ten-update reconstruction" + (" · archive edition" if publication is None else ""),
        "",
        "Accuracy measures reconstructed surface to reference distance. Completeness measures reference "
        "to reconstructed surface distance. Both report millimetres after registered similarity alignment "
        "and rigid ICP. Relative effects average ratios of matched-seed medians across sites. Absolute "
        "summaries average site medians in millimetres.", "",
        "![PackedStorage10 error changes by cohort](surface_error.png)", "",
        "The solid reference line is parity, and the dashed line marks +5%. Marks extending rightward "
        "show the one-sided 95% upper bounds where estimated.", "",
        "![Time and peak memory ratios on matched RTX 3080 pairs](resources.png)", "",
        "Time uses seconds and memory uses bytes before ratio formation. Ratios below 1 favor PackedStorage10. "
        "Lines end at the one-sided 95% upper bound.", "",
    ]
    points = archived_results(lines, pareto, sensitivity, resources)
    points.extend(fresh_results(lines, publication, diagnostics=(FRESH / "OUTLIERS.md").exists()))
    if publication:
        add_deadline_sensitivity(lines)
        points.extend(add_recovery_sensitivity(lines))
    lines.extend(["Reproduce with `python -B scripts/report_tco_ten_phase1.py`. "
                  "Use `--archive-only` to reproduce this report from exposed development data.", ""])
    plot_quality(points, args.output / "surface_error.png")
    plot_resources(resources, publication, args.output / "resources.png")
    with (args.output / "README.md").open("w", encoding="utf-8", newline="\n") as report:
        report.write("\n".join(lines))


if __name__ == "__main__":
    main()
