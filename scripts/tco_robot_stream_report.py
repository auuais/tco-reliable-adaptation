"""Reduce a completed four-block replay and optional offline geometry receipts."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from tco_robot_stream import sha_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_fraction(baseline, candidate):
    return 1 - candidate / baseline


def reduce_timing(attempt):
    windows = attempt / "windows"
    blocks = [read(windows / f"block_{index}.json") for index in range(4)]
    complete, terminal = read(windows / "complete.json"), read(attempt / "terminal.json")
    if terminal["exit_code"] != 0 or not terminal["stopped_verified"]:
        raise ValueError("Incomplete GPU replay")
    if [block["policy"] for block in blocks] != ["serial", "lookahead_1", "lookahead_1", "serial"]:
        raise ValueError("Unexpected replay order")
    for block in blocks:
        rows = block["windows"]
        block["total_prep_seconds"] = sum(row["prep_seconds"] for row in rows)
        # Recompute from the shared clock offsets, including early receipts whose
        # overlap field was calculated while converting each row to that clock.
        for index, row in enumerate(rows):
            prior = rows[index - 1] if index else None
            row["prep_overlapping_previous_service_seconds"] = 0.0 if prior is None else max(
                0.0, min(row["prep_completed"], prior["map_cpu_ready"]) - max(row["prep_started"], prior["service_started"]))
        block["total_prep_overlapping_service_seconds"] = sum(row["prep_overlapping_previous_service_seconds"] for row in rows)
        block["total_prep_fraction_of_makespan"] = block["total_prep_seconds"] / block["makespan_seconds"]
        for row in rows:
            row["service_start_through_h2d_upper_bound_seconds"] = row["h2d_completed"] - row["service_started"]
            row["map_ready_to_consumer_return_seconds"] = row["consumer_returned"] - row["map_cpu_ready"]
    pairs = []
    for serial, lookahead in ((blocks[0], blocks[1]), (blocks[3], blocks[2])):
        matches = list(zip(serial["windows"], lookahead["windows"], strict=True))
        interval = [paired_fraction(a["inter_map_seconds"], b["inter_map_seconds"]) for a, b in matches[1:]]
        pairs.append(dict(serial=serial["block"], lookahead=lookahead["block"],
                          makespan_reduction=paired_fraction(serial["makespan_seconds"], lookahead["makespan_seconds"]),
                          drain_included_reduction=paired_fraction(serial["pipeline_drained_seconds"], lookahead["pipeline_drained_seconds"]),
                          per_interval_reductions=interval,
                          per_packet_source_to_map_delta_seconds=[b["source_to_map_seconds"] - a["source_to_map_seconds"]
                                                                  for a, b in matches]))
    median_makespan = median([pair["makespan_reduction"] for pair in pairs])
    median_interval = median(value for pair in pairs for value in pair["per_interval_reductions"])
    return dict(plan=read(windows / "plan.json"), terminal=terminal, start=read(attempt / "start.json"),
                startup=read(windows / "startup.json"), validation=complete, blocks=blocks, pairs=pairs,
                paired_median_makespan_reduction=median_makespan, paired_median_interval_reduction=median_interval,
                eligible_on_prep_bound=max(complete["serial_hideable_prep_fraction"]) >= 0.05)


def reduce_geometry(path, baseline_path):
    rows = read(path)["rows"]
    baseline = read(baseline_path)["groups"]
    stimuli = dict(zip(("kitti__2011_09_26_drive_0061", "office__seq-02", "courtyard"),
                       ("drive0061", "office", "courtyard"), strict=True))
    result = []
    for slug, stimulus in stimuli.items():
        groups = {policy: [row for row in rows if row["slug"] == slug and row["policy"] == policy]
                  for policy in ("serial", "lookahead_1")}
        tco = next((row for row in baseline if row["mode"] == "resident" and row["arm"] == "TCO10"
                    and row["stimulus"] == stimulus and row["accuracy_mm"] and row["completeness_mm"]), None)
        item = dict(slug=slug, rows=groups, tco10_resident_count=0 if tco is None else len(tco["accuracy_mm"]))
        for field in ("accuracy_mm", "completeness_mm"):
            means = {policy: mean([row[field] for row in subset]) for policy, subset in groups.items()}
            item[field] = dict(means=means, lookahead_over_serial=means["lookahead_1"] / means["serial"],
                               lookahead_over_tco10=None if tco is None else means["lookahead_1"] / mean(tco[field]))
        result.append(item)
    return dict(rows=result, scores_sha256=sha_file(path), resident_baseline_sha256=sha_file(baseline_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if (args.scores is None) != (args.baseline is None):
        parser.error("Provide scores and native baseline together")
    if (args.attempt is None) == (args.scores is None):
        parser.error("Provide a timing attempt or offline geometry inputs")
    result = reduce_timing(args.attempt) if args.attempt is not None else reduce_geometry(args.scores, args.baseline)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
