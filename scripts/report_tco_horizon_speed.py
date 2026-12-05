"""Compare the selected 10- and 40-step warm timings on identical windows."""
import argparse
from collections import Counter, defaultdict
from math import exp, log
from statistics import mean, median

from report_tco_kitti_speed_gap import LABELS, ROOT, STUDY, load, read, row


FORTY = ROOT / "results" / "tco_six120_forty_v1"
PROFILE = ROOT / "results" / "tco_kitti_update_profile_v1"
OUTPUT = PROFILE / "HORIZON_SPEED.md"
ARMS = ("NativeTCO40", "PackedStorage40")
COMPLETE = ("argoverse2", "kitti", "sun3d", "tum_rgbd")
IDENTITY = ("slug", "site_group", "input_sha256", "input_file_sha256", "reference_sha256", "seed")


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def matched():
    ten, _, _, _ = load(STUDY)
    completion = read(FORTY / "completion_only/public/attempts_and_selection.json")["datasets"]
    data, skipped, selection, packed_passes = {}, {}, Counter(), Counter()
    for dataset, controls in ten.items():
        by_slug = {pair[0]["slug"]: pair for pair in controls}
        evidence = read(FORTY / "public" / f"{dataset}.json")
        phases = {phase: evidence[phase]["attempts"] for phase in ("first", "retry")}
        optional = completion[dataset]["completion"]
        if optional is not None:
            phases["completion"] = optional["attempts"]
        for phase, items in phases.items():
            for item in items:
                if item["deployment"] == "PackedStorage40":
                    checked(item["status"] == "completed" and item["completed_adam_updates"] == 40
                            and item["depth_storage_path_counts"] == {"compressed": 40}
                            and item["allocation_retries"] == item["oom_count"] == 0,
                            f"Unexpected PackedStorage40 path at {item['id']}")
                    packed_passes[phase] += 1
        resource = {(phase, item["slug"], item["deployment"]): item
                    for phase, items in phases.items() for item in items}
        data[dataset], skipped[dataset] = [], []
        for slug, decision in completion[dataset]["selections"].items():
            phase = decision["through_completion"]["resources_pass"]
            if phase is None:
                skipped[dataset].append(slug)
                continue
            baseline, packed10 = by_slug[slug]
            native40, packed40 = (resource[phase, slug, arm] for arm in ARMS)
            joined = (baseline, packed10, native40, packed40)
            checked(all(all(record[field] == baseline[field] for field in IDENTITY) for record in joined),
                    f"Input or seed changed at {slug}")
            checked(decision["through_completion"]["geometry_pass"] == phase, f"Score pass changed at {slug}")
            checked(all(record["status"] == "completed" and record["score_status"] == "scored"
                        and record["completed_adam_updates"] == 40 and record["readout_update"] == 40
                        and record["steps"] == 40 and record["cap_mib"] == 8960
                        and record["adam_state_counts"] == {"prefix_40": 192, "suffix_40": 192}
                        and record["camera_head_calls"] == 42 and record["policy_arm"] == "Full10"
                        and record["pass_name"] == phase and record["scene_seconds"] > 0
                        for record in (native40, packed40)), f"40-update receipt changed at {slug}")
            checked(native40["source_permutations_sha256"] == packed40["source_permutations_sha256"]
                    and native40["depth_backward"] == "ordinary" and not native40["direct_parameter_restore"]
                    and native40["depth_storage_path_counts"] == {} and packed40["depth_backward"] == "source_storage"
                    and packed40["direct_parameter_restore"] and packed40["depth_storage_path_counts"] == {"compressed": 40},
                    f"Native or packed update path changed at {slug}")
            selected = native40["recording"] if "recording" in native40 else slug
            data[dataset].append((joined, selected))
            selection[(dataset, phase)] += 1
    checked(sum(map(len, data.values())) == 99 and sum(len(data[k]) for k in COMPLETE) == 80,
            "Expected the 99-window panel and the 80-window complete-cohort subset")
    checked({key: len(values) for key, values in skipped.items() if values} == {"arkitscenes": 15, "scenenn": 6},
            "Unexpected unpaired cohorts")
    checked(packed_passes == {"first": 120, "retry": 69, "completion": 28}, "Packed launch counts changed")
    return data, skipped, selection, packed_passes


def clustered(records, effect):
    sites = defaultdict(lambda: defaultdict(list))
    for group, recording in records:
        sites[group[0]["site_group"]][recording].append(effect(group))
    return mean(mean(mean(windows) for windows in recordings.values()) for recordings in sites.values())


def savings(groups, position):
    return 100 * (1 - exp(mean(clustered(group, lambda r: log(
        r[position + 1]["scene_seconds"] / r[position]["scene_seconds"])) for group in groups)))


def per_update_target(native, packed, horizon, target):
    """Solve for a uniform reduction in each packed scene's warm clock."""
    low, high = 0., min(packed) / horizon
    for _ in range(60):
        middle = (low + high) / 2
        ratio = exp(mean(log((p - horizon * middle) / n) for n, p in zip(native, packed)))
        if ratio > target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def format_row(name, groups):
    records = [pair for group in groups for pair, _ in group]
    columns = [[r["scene_seconds"] for r in records_at_arm] for records_at_arm in zip(*records)]
    n10, p10, n40, p40 = columns
    first = savings(groups, 0)
    final = savings(groups, 2)
    return row(name, len(records), f"{median(n10):.2f} → {median(n40):.2f}",
               f"{median(p10):.2f} → {median(p40):.2f}",
               f"{median(b-a for a,b in zip(n10,n40)):+.2f} / {median(b-a for a,b in zip(p10,p40)):+.2f}",
               f"{median(a-b for a,b in zip(n10,p10)):.2f} → {median(a-b for a,b in zip(n40,p40)):.2f}",
               f"{first:.2f}% → {final:.2f}%", f"{final-first:+.2f} pp",
               f"{sum(b<a for a,b in zip(n10,n40))} / {sum(b<a for a,b in zip(p10,p40))}")


def profile_lines():
    rows = read(PROFILE / "rows.json")["rows"]
    clean = {(r["window_ordinal"], r["steps"], r["method"]): r for r in rows if r["profile"] == "clean"}
    out = [
        "## Fresh clean KITTI check", "",
        "Three identical drives ran all three horizons in the local profile. Clean warm clocks include "
        "initial and final work, adapter setup, flag restoration and native readout. The steady stream "
        "column uses the separate light traces and excludes updates 1, 3 and the final update.", "",
        row("Updates", "Native / Packed warm median s", "Median paired saving s", "Paired warm savings",
            "Native / Packed steady stream median ms/update", "Extra packed saving to match 10-step percentage"),
        row(*(["---"] * 6)),
    ]
    for horizon in (10, 20, 40):
        pairs = [(clean[w, horizon, "NativeTCO"], clean[w, horizon, "PackedStorage"]) for w in (1, 2, 3)]
        checked(all(a["input_file_sha256"] == b["input_file_sha256"] == clean[i, 10, "NativeTCO"]["input_file_sha256"]
                    and a["seed"] == b["seed"] == clean[i, 10, "NativeTCO"]["seed"]
                    and a["completed_adam_updates"] == b["completed_adam_updates"] == horizon
                    and not (a["allocation_retries"] or b["allocation_retries"])
                    for i, (a, b) in enumerate(pairs, 1)), "KITTI clean profile identity or scope changed")
        a, b = ([r["scene_seconds"] for r in column] for column in zip(*pairs))
        ratio = exp(mean(log(y/x) for x,y in zip(a,b)))
        if horizon == 10:
            target_ratio = ratio
            target = "Reference"
        else:
            need = per_update_target(a, b, horizon, target_ratio)
            target = f"{need*1000:.2f} ms/update ({need*horizon:.3f} s/scene)"
        steady = defaultdict(list)
        for record in rows:
            if record["profile"] == "trace" and record["steps"] == horizon:
                trace = read(PROFILE / record["trace_path"])
                steady[record["method"]].append(mean(sum(update["stream_seconds"].values()) * 1000
                    for update in trace["updates"] if update["update"] not in (1, 3, horizon)))
        out.append(row(horizon, f"{median(a):.2f} / {median(b):.2f}",
                       f"{median(x-y for x,y in zip(a,b)):.2f}",
                       f"{100*(1-ratio):.2f}%",
                       f"{median(steady['NativeTCO']):.1f} / {median(steady['PackedStorage']):.1f}", target))
    return out + ["",
        "The percentage advantage fell as the scene did more updates. The steady light traces give "
        "similar stream times in both arms. The profiling report separately measures parameter flag "
        "restoration as a once-per-scene saving. The last column is a planning target. It holds "
        "each native clock fixed and applies the same additional per-update saving to packed time "
        "on each drive until the paired warm ratio matches the 10-step value. "
        "[KITTI clean and traced clocks](README.md)", ""]


def report():
    data, skipped, selection, packed_passes = matched()
    out = [
        "# Speed at 10 and 40 updates on identical windows", "",
        "Warm time is the native-output `scene_seconds` receipt clock. Each row tracks the same five-view "
        "input and seed across both horizons. The table reports arm medians and medians of per-window "
        "differences separately. Percentage savings use within-window PackedStorage/NativeTCO ratios on "
        "a log scale. Windows receive equal weight within recordings, recordings within sites, sites within "
        "datasets and datasets within the aggregate. Pooled medians and counts are window-weighted.", "",
        row("Cohort", "Pairs", "Native 10 → 40 s", "Packed 10 → 40 s",
            "Paired growth s, Native / Packed", "Median paired saving s, 10 → 40",
            "Weighted warm saving, 10 → 40", "Change", "40 faster, Native / Packed"),
        row(*(["---"] * 9)),
    ]
    for dataset in LABELS:
        out.append(format_row(LABELS[dataset], [data[dataset]]))
    out.extend([format_row("Four complete cohorts", [data[d] for d in COMPLETE]),
                format_row("All shared selected windows", list(data.values())), "",
                "## Allocation retries and selection", "",
                row("Dataset", "Native runs with retries at 10 → 40 (total retries)",
                    "40 selected first / retry / completion-only", "40 without selected pair"),
                row(*(["---"] * 4))])
    for dataset, records in data.items():
        retries = [[r[i]["allocation_retries"] for r, _ in records] for i in range(4)]
        checked(not any(retries[1] + retries[3]), f"Unexpected packed allocator retry at {dataset}")
        cells = [f"{sum(n > 0 for n in rs)} ({sum(rs)})" for rs in (retries[0], retries[2])]
        passes = " / ".join(str(selection[dataset, phase]) for phase in ("first", "retry", "completion"))
        out.append(row(LABELS[dataset], " → ".join(cells), passes, len(skipped[dataset])))
    records = [r for group in data.values() for r, _ in group]
    shorter = [r for r in records if r[2]["scene_seconds"] < r[0]["scene_seconds"]]
    extreme = max(shorter, key=lambda r: r[0]["scene_seconds"] - r[2]["scene_seconds"])
    out.extend(["",
        f"All {sum(packed_passes.values())} PackedStorage40 launches recorded zero allocation retries or OOMs "
        f"and compressed all {40*sum(packed_passes.values()):,} depth backward passes. This covers 120 first "
        "attempts, 69 retries and 28 completion-only launches, including windows whose native pair timed out. "
        "PackedStorage10 also had zero retries in the matched panel.", "",
        f"NativeTCO40 was faster than NativeTCO10 "
        f"in {len(shorter)} windows. The largest reversal was `{extreme[0]['slug']}`, "
        f"{extreme[0]['scene_seconds']:.2f} → {extreme[2]['scene_seconds']:.2f} s with "
        f"{extreme[0]['allocation_retries']} → {extreme[2]['allocation_retries']} retries. "
        "The count of retries records no duration, and the separate attempts cannot distinguish "
        "allocator stalls from launch, host scheduling or other session effects. "
        "[SUN3D 10-step recovery](../tco_six120_v1/public/recovery/sun3d.json) · "
        "[SUN3D 40-step retry](../tco_six120_forty_v1/public/sun3d.json)", "",
        "The denominator starts at 120 windows. The 40-step selection contributes 99 completed, scored pairs, "
        "leaving 15 ARKitScenes and 6 SceneNN windows outside the timing comparison. The 80-window "
        "subset uses four datasets with all 20 windows covered. It still includes 40 reversed-order "
        "retry pairs from Argoverse 2 and SUN3D. All figures describe selected successful runs. "
        "They exclude time spent on failed attempts. Both primary studies used a 210-second occupied budget, "
        "with distinct recovery schedules. [Ten-update selected passes](../tco_six120_v1/independent_completion_sensitivity.json) · "
        "[Forty-update attempt and selection ledger](../tco_six120_forty_v1/completion_only/public/attempts_and_selection.json) · "
        "[Completion-only coverage](../tco_six120_forty_v1/completion_only/public/report.md)", ""])
    return "\n".join(out + profile_lines() + ["## Reproduce", "",
        "The CPU reducer requires only Python's standard library.", "", "```powershell",
        "python -X utf8 scripts/report_tco_horizon_speed.py --write", "```", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = report()
    if args.write:
        OUTPUT.write_text(output, encoding="utf-8", newline="\n")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
