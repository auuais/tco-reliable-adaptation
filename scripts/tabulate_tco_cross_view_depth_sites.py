"""Generate the site appendix from all 16 validated, locked receipt pairs."""
import argparse
from collections import Counter
import os
from pathlib import Path
from urllib.parse import quote

from report_tco_cross_view_depth_policy import (
    ALWAYS, FROZEN, METRICS, PUBLIC, ROOT, digest, gain, read, verified_rows,
)


REGISTRATION = ROOT / "manifests/tco_cross_view_depth_policy_v1.json"
DEFAULT_APPENDIX = PUBLIC / "SITES.md"
DATASETS = {"hypersim": "Hypersim", "arkitscenes": "ARKitScenes"}


def evidence_link(label, target, output):
    relative = os.path.relpath(target, output.parent).replace(os.sep, "/")
    return f"[{label}]({quote(relative, safe='/')})"


def complete_rows():
    registration = read(REGISTRATION)
    paths = {key: ROOT / registration[field] for key, field in (
        ("plan", "plan"), ("sites", "source_manifest"), ("threshold", "threshold"), ("roster", "packets"),
    )}
    packet_receipt = read(paths["roster"])
    if Counter(r["dataset"] for r in packet_receipt["rooms"]) != registration["sites"]:
        raise ValueError("Packet roster does not contain the full registered 12 + 4 sites")
    missing = [f"{folder}/{r['slug']}.json" for r in packet_receipt["rooms"] for folder in ("decisions", "cells")
               if not (PUBLIC / folder / (r["slug"] + ".json")).is_file()]
    if missing:
        raise ValueError(f"Appendix requires all locked receipts. Missing {len(missing)}, including {missing[0]}")
    if packet_receipt["source_lock_sha256"] != digest(paths["sites"]):
        raise ValueError("Packet roster is detached from the source lock")
    roster, rows = verified_rows()
    if len(rows) != len(roster):
        raise ValueError("Appendix requires paired scores for all registered sites")
    source_lock = read(paths["sites"])
    windows = [(dataset, window) for dataset in DATASETS for window in source_lock[dataset]["windows"]]
    lock_digests = {f"{key}_sha256": digest(path) for key, path in dict(paths, registration=REGISTRATION).items()}
    for packet, row, (dataset, window) in zip(roster, rows, windows, strict=True):
        if dataset == "hypersim":
            room = f"hypersim/{window['scene']}/{window['trajectory']}"
            group = window["group"]
        else:
            room = f"arkit/{window['visit']}/{window['video']}"
            group = window["site_group"]
        decision = read(PUBLIC / "decisions" / (row["slug"] + ".json"))
        expected = dict(lock_digests, slug=packet["slug"], dataset=dataset, site_group=group,
                        frame_ids=window["frames"], raster_hw=registration["raster_hw"],
                        input_sha256=packet["input_sha256"], input_file_sha256=packet["input_file_sha256"])
        if (packet["room"] != room or packet["frames"] != window["frames"]
                or any(record.get(key) != value for record in (row, decision) for key, value in expected.items())
                or row["reference_file_sha256"] != packet["reference_file_sha256"]):
            raise ValueError(f"Site receipts do not match the locked inputs for {room}")
    return paths, roster, rows


def depth_display(signal):
    depth = signal["depth"]
    if depth is None:
        return "Skipped by camera rule"
    if depth["score"] is None:
        return depth["reason"].replace("_", " ").capitalize()
    return f"{depth['score']:.4%}"


def appendix(output, paths, roster, rows):
    source_links = [evidence_link(label, paths[key], output) for key, label in (
        ("plan", "registered plan"), ("sites", "locked source windows"), ("roster", "packet hashes"),
        ("threshold", "development cutoff"),
    )]
    parts = [
        "# Locked site results",
        "",
        "The table follows the source lock across 12 Hypersim scene prefixes and four ARKitScenes visits. "
        "Frame identifiers are publisher indices for Hypersim and trajectory timestamps in milliseconds for ARKitScenes.",
        "",
        "Each endpoint lists FrozenSupplied → TCO40SuppliedFocal error in mm, followed by the paired reduction "
        "in parentheses. Positive reductions indicate lower error with TCO40SuppliedFocal. The reduction compares "
        "both fixed outputs on every site regardless of the policy choice.",
        "",
        "Evidence from the " + ", ".join(source_links[:-1]) + " and " + source_links[-1] + ".",
        "",
        "| Site | Dataset | Five frame IDs | Camera rule | Depth score | Final choice | Accuracy mm (Δ%) | Completeness mm (Δ%) | Evidence |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for packet, row in zip(roster, rows, strict=True):
        signal = row["signal"]
        slug = row["slug"]
        file = slug + ".json"
        links = " · ".join(evidence_link(label, PUBLIC / folder / file, output)
                           for label, folder in (("decision", "decisions"), ("score", "cells")))
        camera = "Adapt" if signal["camera_adapt"] else "Skip"
        choice = ALWAYS if signal["adapt"] else FROZEN
        changes = gain(row, ALWAYS, FROZEN)
        errors = [
            f"{row['candidates'][FROZEN][metric]:.3f} → {row['candidates'][ALWAYS][metric]:.3f} ({change:+.2f}%)"
            for metric, change in zip(METRICS, changes, strict=True)
        ]
        columns = (f"`{packet['room']}`", DATASETS[row["dataset"]], ", ".join(map(str, packet["frames"])),
                   camera, depth_display(signal), choice, *errors, links)
        parts.append("| " + " | ".join(columns) + " |")
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_APPENDIX)
    args = parser.parse_args()
    try:
        paths, roster, rows = complete_rows()
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    output = args.output.resolve()
    output.write_text(appendix(output, paths, roster, rows), encoding="utf-8", newline="\n")
    print(f"Wrote {len(rows)} locked sites to {output}")


if __name__ == "__main__":
    main()