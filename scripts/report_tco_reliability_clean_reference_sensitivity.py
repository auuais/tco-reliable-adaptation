"""Compare noisy-training/clean-projection outcomes with two observed clean runs."""

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "results/tco_camera_reliability_v1"
REGISTRATION = ROOT / "docs/TCO_CAMERA_RELIABILITY_CLEAN_REFERENCE.md"
ENDPOINTS = ("accuracy_mm", "completeness_mm")
READOUTS = {"supplied": "noisy_train_clean_projection", "focal": "noisy_train_clean_focal"}


def load(path):
    payload = path.read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def compare(candidate, controls):
    noisy = candidate["valid_points"]
    if any(control["valid_points"] != noisy for control in controls.values()):
        raise ValueError("Different scoring support")
    results = {}
    for key in ENDPOINTS:
        values = {name: control[key] for name, control in controls.items()}
        observed = candidate[key]
        if not all(isfinite(v) and v > 0 for v in (observed, *values.values())):
            raise ValueError("Nonpositive or nonfinite error")
        deltas = {name: observed - value for name, value in values.items()}
        if observed < min(values.values()):
            direction = "lower_than_both"
        elif observed > max(values.values()):
            direction = "higher_than_both"
        elif min(values.values()) < observed < max(values.values()):
            direction = "reverses_by_reference"
        else:
            direction = "ties_a_reference"
        results[key] = dict(noisy_mm=observed, clean_mm=values, delta_mm=deltas,
                            delta_percent={name: 100 * d / values[name] for name, d in deltas.items()},
                            direction=direction)
    return results


def summarize(rows):
    summary = {}
    for endpoint in ENDPOINTS:
        values = [row["metrics"][endpoint] for row in rows]
        directions = {label: sum(v["direction"] == label for v in values) for label in
                      ("lower_than_both", "higher_than_both", "reverses_by_reference", "ties_a_reference")}
        summary[endpoint] = dict(
            mean_delta_mm={which: mean(v["delta_mm"][which] for v in values) for which in ("archive", "repeat")},
            mean_delta_percent={which: mean(v["delta_percent"][which] for v in values)
                                for which in ("archive", "repeat")},
            directions=directions,
            outside_observed_clean_range=directions["lower_than_both"] + directions["higher_than_both"],
        )
    joint = {direction: sum(all(m["direction"] == direction for m in row["metrics"].values()) for row in rows)
             for direction in ("lower_than_both", "higher_than_both")}
    return dict(count=len(rows), endpoints=summary, both_endpoints_same_direction=joint)


def study(root):
    protocol, protocol_digest = load(root / "policy_noise_protocol.json")
    noise = root / "noise"
    _, repeat_protocol_digest = load(noise / "clean_repeat_protocol.json")
    windows = [window["id"] for window in protocol["noise"]["windows"]]
    conditions = list(protocol["noise"]["grid"])
    if len(set(windows)) != 4 or len(set(conditions)) != 6:
        raise ValueError("Expected a 4 × 6 grid")
    rows, status = [], []
    for window in windows:
        replay = noise / "repeat_cells" / f"{window}.json"
        clean, clean_digest = load(replay) if replay.is_file() else (None, None)
        for condition in conditions:
            path = noise / "cells" / f"{window}__{condition}.json"
            if not path.is_file() or clean is None:
                status.append(dict(window=window, condition=condition, supplied=(
                    "noisy score pending" if not path.is_file() else "repeat score pending"), focal="pending"))
                continue
            perturbed, perturbed_digest = load(path)
            if (perturbed["id"], perturbed["readout"], clean["id"]) != (window, condition, window):
                raise ValueError(f"Cell differs from registration: {path}")
            provenance = perturbed["provenance"]
            if provenance[1]["receipt_sha256"] != clean["archive_receipt"]["receipt_sha256"] or len(provenance) != 3:
                raise ValueError(f"Noisy cell prediction pair differs: {path}")
            cell_status = dict(window=window, condition=condition)
            for label, score_key in READOUTS.items():
                rotation = noise / "clean_reference_sensitivity" / "rotation_focal_cells" / f"{window}__{condition}.json"
                extra_digest = None
                if score_key in perturbed["scores"]:
                    candidate = perturbed["scores"][score_key]
                elif label == "focal" and rotation.is_file():
                    extra, extra_digest = load(rotation)
                    if (extra["perturbed_score_sha256"] != perturbed_digest
                            or (extra["id"], extra["readout"]) != (window, condition)
                            or extra["model"]["receipt_sha256"] != provenance[2]["receipt_sha256"]):
                        raise ValueError(f"Secondary focal readout references a different cell: {rotation}")
                    candidate = extra["score"]
                else:
                    cell_status[label] = "original endpoint not released"
                    continue
                controls = {name: clean["scores"][label][name] for name in ("archive", "repeat")}
                metrics = compare(candidate, controls)
                rows.append(dict(window=window, condition=condition, readout=label, metrics=metrics,
                                 clean_repeat_score_sha256=clean_digest, perturbed_score_sha256=perturbed_digest,
                                 secondary_rotation_focal_sha256=extra_digest))
                cell_status[label] = "scored"
            status.append(cell_status)
    totals, by_condition = {}, {}
    for label in READOUTS:
        collection = [row for row in rows if row["readout"] == label]
        if collection:
            totals[label] = summarize(collection)
        by_condition[label] = {}
        for condition in conditions:
            matching = [row for row in collection if row["condition"] == condition]
            if matching:
                by_condition[label][condition] = summarize(matching)
    return dict(analysis="Secondary descriptive comparison of observed clean-reference sensitivity.",
                registered_cells=len(windows) * len(conditions), policy_noise_protocol_sha256=protocol_digest,
                secondary_registration_sha256=hashlib.sha256(REGISTRATION.read_bytes()).hexdigest(),
                clean_repeat_protocol_sha256=repeat_protocol_digest, equal_weight="One weight per measured cell.",
                range_definition="Outside means strictly below both or strictly above both observed clean scores. "
                                 "Two clean observations do not estimate a confidence band or measurement-error distribution.",
                totals=totals, by_condition=by_condition, rows=rows, statuses=status)


def human(result):
    lines = ["# Sensitivity to the clean adaptation reference", "",
             "This is a secondary descriptive analysis. It compares each actual noisy-training result with two "
             "clean adaptations of the same window, archived and repeated, using clean final cameras in all three. "
             "The analysis weights each available cell equally. It reports positive deltas for increased errors.",
             "", "An outcome falls outside the observed range when it is strictly above both clean errors or below "
             "both. Two clean observations cannot establish a confidence band or characterize run-to-run variation.",
             "", "## Results", "",
             "| Final camera | Endpoint | Paired / registered | Mean Δ vs archive (%) | Mean Δ vs repeat (%) | Lower than both | Higher than both | Outside range | Direction reverses |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, data in result["totals"].items():
        for endpoint, row in data["endpoints"].items():
            pct, directions = row["mean_delta_percent"], row["directions"]
            label = "Supplied rig" if name == "supplied" else "Supplied focal only"
            metric = "Accuracy" if endpoint == "accuracy_mm" else "Completeness"
            lines.append(f"| {label} | {metric} | {data['count']}/{result['registered_cells']} | "
                         f"{pct['archive']:+.2f} | {pct['repeat']:+.2f} | "
                         f"{directions['lower_than_both']} | {directions['higher_than_both']} | "
                         f"{row['outside_observed_clean_range']} | {directions['reverses_by_reference']} |")
    lines.extend(["", "| Final camera | Both endpoints lower than both clean runs | Both endpoints higher than both clean runs |",
                  "| --- | ---: | ---: |"])
    for name, data in result["totals"].items():
        joint = data["both_endpoints_same_direction"]
        label = "Supplied rig" if name == "supplied" else "Supplied focal only"
        lines.append(f"| {label} | {joint['lower_than_both']}/{data['count']} | "
                     f"{joint['higher_than_both']}/{data['count']} |")
    lines.extend(["", "## By perturbation", "",
                  "Mean paired accuracy / completeness error change, in percent.", "",
                  "| Condition | Readout | Completed | vs archive | vs repeat |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for name, groups in result["by_condition"].items():
        for condition, data in groups.items():
            label = "Supplied rig" if name == "supplied" else "Supplied focal only"
            formatted = [" / ".join(f"{data['endpoints'][key]['mean_delta_percent'][which]:+.2f}"
                                    for key in ENDPOINTS) for which in ("archive", "repeat")]
            lines.append(f"| {condition} | {label} | {data['count']}/4 | " + " | ".join(formatted) + " |")
    lines.extend(["", "The supplied rig uses the clean intrinsics and poses. The focal-only readout supplies "
                  "clean focal lengths while retaining the adapted pose and principal point. The original crossed "
                  "scorer emits focal-only outcomes for focal perturbations. Any added rotation focal-only "
                  "readouts are separately marked in the score receipts.",
                  "", "Per-cell error deltas in millimetres and percent, joint endpoint counts, perturbation "
                  "subgroups, and pending outcomes are in [results.json](results.json)."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PUBLIC)
    args = parser.parse_args()
    result = study(args.root)
    output = args.root / "noise" / "clean_reference_sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    (output / "README.md").write_text(human(result), encoding="utf-8")
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
