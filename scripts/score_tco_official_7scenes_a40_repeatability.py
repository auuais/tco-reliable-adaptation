"""Score and tabulate same-seed exact-arm A40 repeatability runs."""

import argparse
import json
from pathlib import Path
import time

from score_tco_official_7scenes import DATA_ROOT, FRAME_MAP, REPO, source, upstream_program, write_json
from score_tco_official_7scenes_a40 import INPUT_AUDIT, PILOT_SEQUENCES, RESULTS as BENCHMARK, read
from score_tco_official_7scenes_a40_diagnostic import (
    ERRORS, POSTHOC_SEQUENCE, RESULTS as DIAGNOSTIC, available,
)


STUDY = "tco_official_7scenes_a40_repeatability_v1"
INBOX = REPO / "reports" / STUDY
RESULTS = REPO / "results" / STUDY
SEQUENCES = *PILOT_SEQUENCES, POSTHOC_SEQUENCE
METHODS = "TCO10", "PackedStorage10"
IDENTITIES = ("frames", "seed", "input_file_sha256", "ground_truth_sha256", "lora_initial_sha256",
              "lora_rng_sha256", "view_permutations")


def job_settings(method, repeat=None):
    packed = method == "PackedStorage10"
    settings = dict(execution_profile="common_retained_taps" if repeat else "strict_native",
                    projection_bf16=packed, source_tape=packed, restore_direct=packed,
                    instrumented=False, gradient_replay=False)
    if repeat:
        settings.update(repeat_index=repeat, selection_scope="posthoc_repeatability_confirmation")
    return settings


def paired_evidence(rows, controls):
    bench = read(BENCHMARK / "measurements.json")["measurements"]
    diagnostic = read(DIAGNOSTIC / "summary.json")["measurements"]
    original = {(r["sequence"], r["arm"]): r for r in bench if r["attempt"] == "attempt01" and r["steps"] == 10}
    exact_repeat = {(r["sequence"], r["arm"]): r for r in diagnostic}
    extra = {(r["sequence"], r["arm"]): r for r in rows}
    by_sequence = {}
    for seq in SEQUENCES:
        reps = [dict(index=0, source="benchmark", arms=[original[seq, arm] for arm in METHODS]),
                dict(index=1, source="diagnostic_exact_repeat", arms=[exact_repeat[seq, f"Repeat{arm}"] for arm in METHODS])]
        reps.extend(dict(index=i, source="supplement", arms=[extra[seq, f"Repeat{i}{arm}"] for arm in METHODS])
                    for i in (2, 3))
        completed = [r for rep in reps for r in rep["arms"] if "metrics" in r]
        completed.extend(row for row in controls if row["sequence"] == seq and "metrics" in row)
        if completed and any(r[key] != completed[0][key] for r in completed for key in IDENTITIES):
            raise ValueError(f"Same-seed comparison changed registered inputs or adapter initialization: {seq}")
        for rep in reps:
            a, b = rep["arms"]
            if "metrics" in a and "metrics" in b:
                rep["packed_minus_tco_mm"] = {metric: 1000 * (b["metrics"][metric] - a["metrics"][metric])
                                               for metric in ERRORS}
        by_sequence[seq] = reps
    return by_sequence


def summarize(pairs):
    summary = {}
    for seq, reps in pairs.items():
        by_metric = {}
        for key, label in ERRORS.items():
            scores = [[1000 * rep["arms"][i]["metrics"][key] for rep in reps if "metrics" in rep["arms"][i]]
                      for i in (0, 1)]
            differences = [rep["packed_minus_tco_mm"][key] for rep in reps if "packed_minus_tco_mm" in rep]
            by_metric[label] = dict(
                tco_range_mm=[min(scores[0]), max(scores[0])] if scores[0] else None,
                packed_range_mm=[min(scores[1]), max(scores[1])] if scores[1] else None,
                packed_minus_tco_range_mm=[min(differences), max(differences)] if differences else None,
                paired_repetitions=len(differences), packed_higher=sum(x > 0 for x in differences),
                packed_lower=sum(x < 0 for x in differences), ties=sum(x == 0 for x in differences),
            )
        summary[seq] = by_metric
    return summary


def report(pairs, summary, controls):
    lines = ["# Same-seed repeatability on three A40 recordings", "",
             "This follow-up uses three selected recordings. Office seq-06 was selected after the full 10-update "
             "benchmark showed the largest absolute increases there. Each pair uses ten updates, seed 42 and the "
             "same input packet, adapter initialization and sampled views. Replication 0 is the original benchmark, "
             "replication 1 is the exact-arm diagnostic repeat, and replications 2–3 are the supplementary pairs. "
             "These small samples describe observed variability and do not estimate population uncertainty.", "",
             "| Recording | Replication | TCO accuracy, mm | Packed accuracy, mm | Packed minus TCO | "
             "TCO completeness, mm | Packed completeness, mm | Packed minus TCO |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seq, reps in pairs.items():
        for rep in reps:
            values = []
            for key in ERRORS:
                values.extend(f"{1000 * row['metrics'][key]:.2f}" if "metrics" in row else "—" for row in rep["arms"])
                values.append(f"{rep['packed_minus_tco_mm'][key]:+.2f}" if "packed_minus_tco_mm" in rep else "—")
            lines.append(f"| {seq} | {rep['index']} | {' | '.join(values)} |")
    lines.extend(["", "## Observed ranges and directions", "",
                  "| Recording | Error | TCO range, mm | Packed range, mm | Paired delta range, mm | "
                  "Packed higher / lower / tie | Scored pairs |", "|---|---|---:|---:|---:|---:|---:|"])
    for seq, metrics in summary.items():
        for key, values in metrics.items():
            spans = ["–".join(f"{x:.2f}" for x in values[name]) if values[name] else "—"
                     for name in ("tco_range_mm", "packed_range_mm", "packed_minus_tco_range_mm")]
            signs = " / ".join(str(values[name]) for name in ("packed_higher", "packed_lower", "ties"))
            lines.append(f"| {seq} | {key.capitalize()} | {' | '.join(spans)} | {signs} | {values['paired_repetitions']} |")
    if controls:
        lines.extend(["", "## Separate strict upstream TCO10 reference runs", "",
                      "| Recording | Status | Accuracy, mm | Completeness, mm |", "|---|---|---:|---:|"])
        for row in controls:
            metrics = [f"{1000 * row['metrics'][k]:.2f}" if "metrics" in row else "—" for k in ERRORS]
            lines.append(f"| {row['sequence']} | {row['status']} | {' | '.join(metrics)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, default=INBOX)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--gt", type=Path, default=DATA_ROOT)
    parser.add_argument("--poll-seconds", type=float, default=0)
    parser.add_argument("--wait-for-strict", action="store_true")
    args = parser.parse_args()
    if args.results.resolve() in {BENCHMARK, DIAGNOSTIC} or args.poll_seconds < 0:
        parser.error("Use a separate repeatability results directory and a nonnegative poll interval")
    frames = json.loads(source(FRAME_MAP, "96d67ff42975ede49091af6cc32c990554e48582"))
    pins = {r["sequence"]: r for r in read(INPUT_AUDIT)["sequences"]}
    program, cache, previous = upstream_program(), {}, None
    while True:
        rows = [available(args, program, seq, frames[seq], pins[seq], f"Repeat{i}{method}", cache,
                          registered_job=job_settings(method, i))
                for seq in SEQUENCES for i in (2, 3) for method in METHODS]
        strict = [available(args, program, seq, frames[seq], pins[seq], "StrictTCO10", cache,
                            registered_job=job_settings("TCO10"), lane=Path("strict")) for seq in SEQUENCES]
        strict_report = strict if args.wait_for_strict else [r for r in strict if r["status"] != "pending"]
        pairs = paired_evidence(rows, strict_report)
        summaries = summarize(pairs)
        result = dict(summary=summaries, replications=pairs, strict_references=strict_report,
                      supplementary_scored=sum("metrics" in row for row in rows), supplementary_expected=len(rows))
        if result != previous:
            write_json(args.results / "repeatability.json", result)
            path = args.results / "repeatability.md"
            temp = path.with_suffix(".tmp")
            temp.write_text(report(pairs, summaries, strict_report), encoding="utf-8")
            temp.replace(path)
            print(f"Supplementary scored {result['supplementary_scored']}/{len(rows)}", flush=True)
            previous = result
        terminal = all(r["status"] != "pending" for r in rows + strict_report)
        if not args.poll_seconds or terminal:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
