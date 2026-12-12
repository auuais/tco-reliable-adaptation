"""Publish coverage and paired results for the cached focal-aspect replay."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from uuid import uuid4

from score_tco_camera_reliability_aspect_transfer import (
    ENDPOINTS, PUBLIC, REGISTRATION, SCORES, WORK, receipt_key,
)
from tco_final_ln_protocol import read, seal, sha


PANELS = {"earlier_low": "Earlier 7-Scenes, 224 × 294", "fresh_standard": "Fresh 7-Scenes, 392 × 518",
          "heldout": "Presealed ARKitScenes / Hypersim", "fresh_standard_anchor": "Duplicate A40 anchor"}


def pair(row, label):
    return [row["scores"][label][key] for key in ENDPOINTS]


def gain(row, base):
    return [100 * (1 - new / original) for new, original in zip(pair(row, "aspect_repair"), pair(row, base))]


def mean_pair(values):
    return list(map(mean, zip(*values)))


def compare(rows, base):
    paired = [gain(row, base) for row in rows]
    return dict(gain_percent=mean_pair(paired),
                both_improved=sum(min(each) > 0 for each in paired),
                either_worse_over_5_percent=sum(min(each) < -5 for each in paired))


def summarize(rows, group_key):
    groups = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    labels = SCORES[:-1]
    comparisons = {name: compare(rows, name) for name in labels}
    macro = {name: mean_pair(compare(values, name)["gain_percent"] for values in groups.values())
             for name in labels}
    mean_mm = {name: mean_pair(pair(row, name) for row in rows) for name in SCORES}
    group_mm = {name: mean_pair(mean_pair(pair(row, name) for row in values) for values in groups.values())
                for name in SCORES}
    aspect = mean_mm["aspect_repair"]
    gate = dict(beats_native=all(a < b for a, b in zip(aspect, mean_mm["native"])),
                beats_frozen_supplied=all(a < b for a, b in zip(aspect, mean_mm["frozen_supplied"])),
                within_5_percent_supplied_focal=all(a <= 1.05 * b for a, b in zip(aspect, mean_mm["supplied_focal"])))
    return dict(count=len(rows), mean_mm=mean_mm, group_balanced_mm=group_mm, comparisons=comparisons,
                group_balanced_gain_percent=macro, gate=gate)


def display(values):
    return " / ".join(f"{0.0 if abs(value) < .005 else value:.2f}" for value in values)


def report(result):
    lines = ["# Cached focal-aspect transfer", "",
             "Every comparison uses the same cached adapted depth and native pose when varying the focal. "
             "The repair modifies horizontal focal according to the known aspect and retains adapted vertical focal. "
             "There were zero model forwards and zero incremental GPU or cloud costs. "
             "Accuracy is listed before completeness. Positive paired gain means lower error.", "",
             "## Coverage and outcomes", "",
             "| Panel | Paired / registered | Aspect mean error (mm) | Gain vs native (%) | Gain vs supplied focal (%) | Gain vs frozen/supplied (%) | Both improve vs frozen | Either >5% worse vs frozen |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for panel, label in PANELS.items():
        coverage = result["coverage"][panel]
        if panel == "fresh_standard_anchor" and not coverage["paired"]:
            continue
        count = f"{coverage['paired']}/{coverage['registered']}"
        summary = result["panels"].get(panel)
        if summary is None:
            lines.append(f"| {label} | {count} | — | — | — | — | — | — |")
            continue
        comparisons = summary["comparisons"]
        frozen = comparisons["frozen_supplied"]
        lines.append(f"| {label} | {count} | {display(summary['mean_mm']['aspect_repair'])} | "
                     f"{display(comparisons['native']['gain_percent'])} | "
                     f"{display(comparisons['supplied_focal']['gain_percent'])} | {display(frozen['gain_percent'])} | "
                     f"{frozen['both_improved']}/{summary['count']} | {frozen['either_worse_over_5_percent']}/{summary['count']} |")
    coverage = result["coverage"]["heldout"]
    lines.extend(["", f"Publisher camera metadata defined the aspect on {coverage['metadata_eligible']}/6 held-out sites. "
                  "The earlier 7-Scenes results are exposed replication. The fresh standard-raster panel shares source "
                  "frames with the low-raster development panel. Stairs/04 at stride 20 had previously measured "
                  "standard-raster native and supplied-focal results. Clean policy sites enter when both cached "
                  "predictions are available."])
    if result["heldout_datasets"]:
        lines.extend(["", "| Held-out dataset | Scored / registered | Gain vs native (%) | Gain vs supplied focal (%) | Gain vs frozen/supplied (%) |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for dataset, summary in result["heldout_datasets"].items():
            comparisons = summary["comparisons"]
            gains = [display(comparisons[name]["gain_percent"]) for name in ("native", "supplied_focal", "frozen_supplied")]
            lines.append(f"| {dataset} | {summary['count']}/3 | " + " | ".join(gains) + " |")
    lines.extend(["", "All four readout scores below are in millimetres.", "",
                  "## Per-window errors", "",
                  "| Panel | Window | Adapted GPU | Frozen/supplied | Native | Supplied focal | Aspect repair |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
    for row in result["rows"]:
        lines.append(f"| {PANELS[row['panel']]} | {row['id']} | {row['adapted']['gpu']} | "
                     + " | ".join(display(pair(row, name)) for name in SCORES) + " |")
    lines.extend(["", "## Advancement criteria", "",
                  "| Panel | Lower mean error on both vs native | Lower mean error on both vs frozen/supplied | Within 5% of supplied focal on both |",
                  "| --- | --- | --- | --- |"])
    for panel, summary in result["panels"].items():
        if panel == "fresh_standard_anchor":
            continue
        gate = summary["gate"]
        verdict = ["Yes" if gate[key] else "No" for key in
                   ("beats_native", "beats_frozen_supplied", "within_5_percent_supplied_focal")]
        lines.append(f"| {PANELS[panel]} | " + " | ".join(verdict) + " |")
    standard = result["panels"].get("fresh_standard")
    if standard:
        raw = standard["mean_mm"]
        delta = [aspect - native for aspect, native in zip(raw["aspect_repair"], raw["native"])]
        paired = standard["comparisons"]["native"]["gain_percent"]
        lines.extend(["", "The gate compares the mean absolute errors in mm. At the standard raster, "
                      f"aspect minus native mean error was {delta[0]:+.4f} / {delta[1]:+.4f} mm. "
                      f"The mean paired relative gain was {display(paired)}%. "
                      "The standard-raster differences between the focal readouts are small."])
    lines.extend(["", "Hardware subsets, balanced means, the registered three-part gate, attempt statuses and "
                  "source hashes are in [results.json](results.json).",
                  "[Additive study registration](../../../docs/TCO_CAMERA_RELIABILITY_ASPECT_TRANSFER.md)"])
    return "\n".join(lines) + "\n"


def publish(status, tasks):
    output = PUBLIC / "aspect_transfer"
    rows = []
    for task in tasks:
        path = WORK / "scores" / receipt_key(task)
        if not path.is_file():
            continue
        value = read(path)
        saved = value["task"]
        rows.append(dict(id=saved["window"]["id"], dataset=saved["window"].get("dataset", "7scenes"),
                         panel=saved["panel"], source=saved["source"], window=saved["window"], aspect=saved["aspect"],
                         controls={name: item["sha256"] for name, item in saved["controls"].items()},
                         score_receipt_sha256=sha(path), **value["result"]))
    coverage, panels, hardware = {}, {}, {}
    for panel in PANELS:
        entries = [row for row in status if row["panel"] == panel]
        scored = [row for row in rows if row["panel"] == panel]
        coverage[panel] = dict(registered=(1 if panel == "fresh_standard_anchor" else len(entries)),
                               paired=len(scored), metadata_eligible=sum(row.get("metadata_eligible", True) for row in entries))
        if scored:
            def group_key(row):
                return row["dataset"] if panel == "heldout" else row["window"]["recording"]

            panels[panel] = summarize(scored, group_key)
            devices = sorted({row["adapted"]["gpu"] for row in scored})
            hardware[panel] = {device: summarize([row for row in scored if row["adapted"]["gpu"] == device], group_key)
                               for device in devices}
    datasets = {}
    for dataset in sorted({row["dataset"] for row in rows if row["panel"] == "heldout"}):
        matched = [row for row in rows if row["panel"] == "heldout" and row["dataset"] == dataset]
        datasets[dataset] = summarize(matched, lambda row: row["window"]["site_group"])
    result = dict(registration_sha256=sha(REGISTRATION),
                  report_sha256=sha(Path(__file__)), rows=rows, statuses=status, coverage=coverage, panels=panels,
                  hardware=hardware, heldout_datasets=datasets, new_model_forwards=0, incremental_rental_compute_usd=0)
    stamp = str(len(rows)) + "_" + sha(REGISTRATION)[:8]
    output.mkdir(parents=True, exist_ok=True)
    snapshot = WORK / "batches" / (stamp + ".json")
    if not snapshot.is_file() or read(snapshot) != result:
        destination = snapshot if not snapshot.is_file() else snapshot.with_suffix(f".{uuid4().hex[:6]}.json")
        seal(destination, result)
    temporary = output / "results.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output / "results.json")
    (output / "README.md").write_text(report(result), encoding="utf-8")
