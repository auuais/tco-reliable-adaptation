"""Score the isolated 7-Scenes A40 projection × activation-storage diagnostic."""

import argparse
import json
from pathlib import Path
import time

from score_tco_official_7scenes import (
    DATA_ROOT, FRAME_MAP, REPO, REVISION, file_sha256, np, score, source, upstream_program, write_json,
)
from score_tco_official_7scenes_a40 import INPUT_AUDIT, RESULTS as BENCHMARK, PILOT_SEQUENCES, read, verify_receipt


STUDY = "tco_official_7scenes_a40_diagnostic_v1"
INBOX = REPO / "reports" / STUDY
RESULTS = REPO / "results" / STUDY
FACTORIAL = {
    "ProjectionFP32_TapeNative": (False, False), "ProjectionBF16_TapeNative": (True, False),
    "ProjectionFP32_TapeSource": (False, True), "ProjectionBF16_TapeSource": (True, True),
}
ARMS = {**FACTORIAL, "RepeatTCO10": (False, False), "RepeatPackedStorage10": (True, True),
        **{f"Instrumented_{name}": cell for name, cell in FACTORIAL.items()}}
POSTHOC_SEQUENCE = "office/seq-06"
INSTRUMENTED_ENDPOINTS = ("Instrumented_ProjectionFP32_TapeNative", "Instrumented_ProjectionBF16_TapeSource")
POSTHOC_ARMS = ("RepeatTCO10", "ProjectionBF16_TapeNative", "RepeatPackedStorage10",
                "ProjectionFP32_TapeSource", *INSTRUMENTED_ENDPOINTS)
ERRORS = {"Acc-mean": "accuracy", "Comp-mean": "completeness"}


def available(args, program, seq, frames, pins, arm, cache, *, registered_job=None, lane=Path()):
    case = lane / "cases/10" / seq / arm / "attempt01"
    directory = args.inbox / case
    terminal_path = directory / "terminal.json"
    if not terminal_path.is_file():
        return dict(sequence=seq, arm=arm, status="pending")
    terminal_sha = file_sha256(terminal_path)
    if directory in cache and cache[directory]["terminal_sha256"] == terminal_sha:
        return cache[directory]
    terminal, job = read(terminal_path), read(directory / "job.json")
    if registered_job is None:
        projection, tape = ARMS[arm]
        registered_job = dict(execution_profile="common_retained_taps", projection_bf16=projection,
                              source_tape=tape, instrumented=arm.startswith("Instrumented_"),
                              restore_direct=arm != "RepeatTCO10", gradient_replay=False)
        if seq == POSTHOC_SEQUENCE:
            registered_job["selection_scope"] = "posthoc_largest_10_step_error_increase"
    expected = dict(sequence=seq, arm=arm, frames=frames, steps=10, seed=42, device_profile="a40",
                    input_file_sha256=pins["model_sha256"], **registered_job)
    if any(job.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unregistered diagnostic configuration: {directory}")
    row = dict(expected, diagnostic_role=job.get("diagnostic_role"),
               status=terminal["status"], terminal_sha256=terminal_sha)
    if row["status"] == "completed":
        complete, receipt, prediction, pred_sha = verify_receipt(directory, terminal, job, 10, frames, arm,
                                                                 source_tape=expected["source_tape"],
                                                                 restore_direct=expected["restore_direct"])
        gt = args.gt / f"{seq}.npz"
        if file_sha256(gt) != pins["gt_sha256"]:
            raise ValueError(f"Ground truth differs from registered input: {gt}")
        path = args.results / lane / "scores" / seq / f"{arm}.json"
        provenance = dict(row, completion_receipt_sha256=receipt, predictions_sha256=pred_sha,
                          ground_truth_sha256=pins["gt_sha256"], upstream_revision=REVISION,
                          distance_unit="m", view_permutations=complete["view_permutations"],
                          lora_initial_sha256=complete["lora_initial_sha256"],
                          lora_rng_sha256=complete["lora_rng_sha256"])
        if expected["instrumented"]:
            for stem, extension in (("trajectory", "json"), ("camera_depth", "npz"), ("first_adam", "npz")):
                key = f"{stem}_sha256"
                if file_sha256(directory / f"{stem}.{extension}") != complete[key]:
                    raise ValueError(f"Diagnostic operand or trajectory hash mismatch: {directory}")
                provenance[key] = complete[key]
        if path.exists():
            published = read(path)
            if any(published.get(key) != value for key, value in provenance.items()):
                raise ValueError(f"Published diagnostic score provenance changed: {path}")
            metrics = published["metrics"]
        else:
            with np.load(prediction, allow_pickle=False) as pred, np.load(gt, allow_pickle=False) as ref:
                if ref["ind"].tolist() != frames or ("ind" in pred and pred["ind"].tolist() != frames):
                    raise ValueError(f"Unexpected diagnostic frame order: {directory}")
                metrics, registration = score(pred["pred_pts"], ref["pointclouds"], ref["valid_mask"], frames, program)
            write_json(path, dict(provenance, metrics=metrics, registration=registration))
            print(f"Diagnostic scored {seq} {arm}: {metrics['Acc-mean']:.6f} / {metrics['Comp-mean']:.6f} m", flush=True)
        row.update(provenance, metrics=metrics, score_sha256=file_sha256(path),
                   score_file=path.relative_to(args.results).as_posix())
    cache[directory] = row
    return row


def comparisons(rows, original):
    results = {}
    identity = ("frames", "input_file_sha256", "ground_truth_sha256", "lora_initial_sha256",
                "lora_rng_sha256", "view_permutations")
    for seq in PILOT_SEQUENCES:
        records = {r["arm"]: r for r in rows if r["sequence"] == seq and "metrics" in r}
        prior = {r["arm"]: r for r in original if r["sequence"] == seq and r["steps"] == 10
                 and r["attempt"] == "attempt01" and "metrics" in r}
        present = [*records.values(), *prior.values()]
        if present and any(row[key] != present[0][key] for row in present for key in identity):
            raise ValueError(f"Diagnostic and benchmark changed a matched input or adapter RNG for {seq}")
        values = {}
        for metric, name in ERRORS.items():
            estimates = {arm: 1000 * r["metrics"][metric] for arm, r in records.items()}
            repeats = {arm: estimates[f"Repeat{arm}"] - 1000 * prior[arm]["metrics"][metric]
                       for arm in ("TCO10", "PackedStorage10") if f"Repeat{arm}" in estimates and arm in prior}
            instrument_effect = {arm: estimates[f"Instrumented_{arm}"] - estimates[arm]
                                 for arm in FACTORIAL if arm in estimates and f"Instrumented_{arm}" in estimates}
            endpoints = {arm: estimates[arm] - estimates[repeat] for arm, repeat in
                         (("ProjectionFP32_TapeNative", "RepeatTCO10"),
                          ("ProjectionBF16_TapeSource", "RepeatPackedStorage10"))
                         if arm in estimates and repeat in estimates}
            row = dict(means_mm=estimates, repeat_minus_original_mm=repeats,
                       instrumented_minus_clean_mm=instrument_effect, factorial_minus_exact_repeat_mm=endpoints)
            if FACTORIAL.keys() <= estimates.keys():
                a, b, c, d = [estimates[arm] for arm in FACTORIAL]
                effects = dict(projection_native_tape=b-a, projection_source_tape=d-c,
                               source_tape_fp32=c-a, source_tape_bf16=d-b,
                               interaction=(d-c)-(b-a), both_vs_fp32_native=d-a)
                restore_confounded = len({records[arm]["restore_direct"] for arm in FACTORIAL}) > 1
                row.update(factor_effects_mm=effects, restore_policy_varies=restore_confounded)
                if len(repeats) == 2:
                    window = max(map(abs, repeats.values()))
                    row["max_abs_repeat_difference_mm"] = window
                    row["attribution"] = {
                        factor: ("ambiguous" if restore_confounded or abs(effects[left]) <= window
                                 or abs(effects[right]) <= window or effects[left] * effects[right] <= 0
                                 else "same direction at both levels and larger than observed repeat drift")
                        for factor, (left, right) in {
                            "projection": ("projection_native_tape", "projection_source_tape"),
                            "source_tape": ("source_tape_fp32", "source_tape_bf16"),
                        }.items()
                    }
            values[name] = row
        results[seq] = values
    return results


def posthoc_checks(rows, original):
    identity = ("frames", "input_file_sha256", "ground_truth_sha256", "lora_initial_sha256",
                "lora_rng_sha256", "view_permutations")
    repeats = {row["arm"]: row for row in rows if "metrics" in row}
    prior = {row["arm"]: row for row in original if row["sequence"] == POSTHOC_SEQUENCE and row["steps"] == 10
             and row["attempt"] == "attempt01" and "metrics" in row}
    present = [*repeats.values(), *prior.values()]
    if present and any(row[key] != present[0][key] for row in present for key in identity):
        raise ValueError("The Office seq-06 diagnostic changed matched inputs or adapter RNG")
    return {name: {arm: 1000 * (repeats[f"Repeat{arm}"]["metrics"][metric] - prior[arm]["metrics"][metric])
                   for arm in ("TCO10", "PackedStorage10") if f"Repeat{arm}" in repeats and arm in prior}
            for metric, name in ERRORS.items()}


def report(summary):
    lines = ["# A40 projection and activation-storage diagnostic", "",
             f"Scored {summary['pilot_scored']} of {summary['pilot_expected']} planned pilot cases and "
             f"{summary['posthoc_scored']} of {summary['posthoc_expected']} post-hoc cases. The factorial crosses "
             "FP32 versus BF16 frozen projections with native versus source-view activation storage at 10 updates. "
             "Exact-arm repeats estimate observed within-arm drift. Instrumented cases are scored separately from "
             "the uninstrumented factorial. Office seq-06 was selected after observing the full 10-update panel "
             "and is reported as a separate post-hoc check. Ground truth entered CPU scoring "
             "after prediction export.", "",
             "| Recording | Metric | BF16 effect, native tape | BF16 effect, source tape | Source effect, FP32 | "
             "Source effect, BF16 | Interaction | Largest absolute repeat drift |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    assessments = []
    for seq, group in summary["comparisons"].items():
        for metric, entry in group.items():
            if effects := entry.get("factor_effects_mm"):
                values = " | ".join(f"{effects[key]:+.2f}" for key in ("projection_native_tape", "projection_source_tape",
                                      "source_tape_fp32", "source_tape_bf16", "interaction"))
                repeat = entry.get("max_abs_repeat_difference_mm")
                repeat_value = "—" if repeat is None else f"{repeat:.2f}"
                lines.append(f"| {seq} | {metric.capitalize()}, mm | {values} | {repeat_value} |")
                if "attribution" in entry:
                    explanation = ". ".join(f"{k.replace('_', ' ').capitalize()} {v}"
                                             for k, v in entry["attribution"].items())
                    assessments.append(f"- {seq}, {metric}. {explanation}.")
    lines.extend(["", "Positive effects increase error. Repeat differences are an empirical reference from these "
                  "runs. All factorial cells use direct parameter restoration. The exact TCO repeat uses native "
                  "restoration, so the difference between that repeat and the FP32/native factorial cell also "
                  "includes the restoration policy. This two-recording diagnostic cannot establish seed or "
                  "recording generality."])
    if assessments:
        lines.extend(["", *assessments])
    lines.extend(["", "## Scored outcomes", "", "| Recording | Diagnostic arm | Accuracy, mm | Completeness, mm |",
                  "|---|---|---:|---:|"])
    for row in summary["measurements"]:
        if "metrics" in row and row["sequence"] != POSTHOC_SEQUENCE:
            a, c = 1000 * row["metrics"]["Acc-mean"], 1000 * row["metrics"]["Comp-mean"]
            lines.append(f"| {row['sequence']} | {row['arm']} | {a:.2f} | {c:.2f} |")
    lines.extend(["", "## Post-hoc Office seq-06", "",
                  "The selection followed the complete 10-update panel. The native-restoration TCO repeat "
                  "and instrumented runs differ from the direct-restoration clean factor cases. Comparisons "
                  "across those settings include those differences.", "",
                  "| Diagnostic arm | Status | Accuracy, mm | Completeness, mm |",
                  "|---|---|---:|---:|"])
    for row in summary["measurements"]:
        if row["sequence"] == POSTHOC_SEQUENCE:
            values = [f"{1000 * row['metrics'][key]:.2f}" if "metrics" in row else "—" for key in ERRORS]
            lines.append(f"| {row['arm']} | {row['status']} | {' | '.join(values)} |")
    for metric, repeats in summary["posthoc_repeat_minus_original_mm"].items():
        if repeats:
            values = ", ".join(f"{arm} {change:+.2f} mm" for arm, change in repeats.items())
            lines.extend(["", f"{metric.capitalize()} repeat minus original. {values}."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, default=INBOX)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--gt", type=Path, default=DATA_ROOT)
    parser.add_argument("--poll-seconds", type=float, default=0)
    args = parser.parse_args()
    if args.results.resolve() == BENCHMARK or args.poll_seconds < 0:
        parser.error("Use a separate diagnostic results directory and a nonnegative poll interval")
    frames = json.loads(source(FRAME_MAP, "96d67ff42975ede49091af6cc32c990554e48582"))
    pins = {r["sequence"]: r for r in read(INPUT_AUDIT)["sequences"]}
    original = read(BENCHMARK / "measurements.json")["measurements"]
    program, cache, previous = upstream_program(), {}, None
    while True:
        pilots = [available(args, program, seq, frames[seq], pins[seq], arm, cache)
                  for seq in PILOT_SEQUENCES for arm in ARMS]
        posthoc = [available(args, program, POSTHOC_SEQUENCE, frames[POSTHOC_SEQUENCE], pins[POSTHOC_SEQUENCE], arm, cache)
                   for arm in POSTHOC_ARMS]
        rows = pilots + posthoc
        summary = dict(scored=sum("metrics" in row for row in rows), expected=len(rows), measurements=rows,
                       pilot_scored=sum("metrics" in row for row in pilots), pilot_expected=len(pilots),
                       posthoc_scored=sum("metrics" in row for row in posthoc), posthoc_expected=len(posthoc),
                       comparisons=comparisons(rows, original), posthoc_repeat_minus_original_mm=posthoc_checks(posthoc, original))
        if summary != previous:
            write_json(args.results / "summary.json", summary)
            output = args.results / "diagnostic.md"
            temp = output.with_suffix(".tmp")
            temp.write_text(report(summary), encoding="utf-8")
            temp.replace(output)
            print(f"Diagnostic {summary['scored']}/{summary['expected']}", flush=True)
            previous = summary
        if not args.poll_seconds or all(row["status"] != "pending" for row in rows):
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
