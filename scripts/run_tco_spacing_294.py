"""Run the separately registered 224×294 matched-spacing sensitivity panel."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import run_tco_spacing_3080 as primary
from tco_final_ln_protocol import ROOT, read, sha
from tco_six120_protocol import require


STUDY = "tco_matched_spacing_294_v1"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
SCRATCH = Path("E:/ResearchData/TCO/runs/five_view_spacing_3080_294_v1")
WORKER = "scripts/run_tco_spacing_294_worker.py"
WORKERS = dict.fromkeys(primary.WORKERS, WORKER)


def build_jobs(record, windows):
    with patch.object(primary, "WORKERS", WORKERS):
        return primary.build_jobs(record, windows)


def verify_record(record):
    original = read(primary.REGISTER)
    match = ("recordings", "center_frame", "spacing_frames", "seed", "learning_rate", "arms",
             "occupied_limit_seconds", "teardown_reserve_seconds", "runtime")
    require(record["study"] == STUDY and record["raster_hw"] == [224, 294] and
            all(record[key] == original[key] for key in match), "Sensitivity must match the sealed primary design")
    input_manifest = ROOT / record["input_manifest"]
    windows = read(input_manifest)["windows"]
    primary_windows = read(ROOT / original["input_manifest"])["windows"]
    keys = ("id", "recording", "frame_ids", "stride_frames")
    require([{key: window[key] for key in keys} for window in windows] ==
            [{key: window[key] for key in keys} for window in primary_windows], "Sensitivity changed a primary window")
    return input_manifest, build_jobs(record, windows)


def verify_trigger():
    record = read(primary.REGISTER)
    _, jobs = primary.verify_record(record)
    rows = primary.status_rows(jobs)
    for row in rows:
        attempts = row["attempts"]
        require(attempts and row["status"] != "active" and attempts[-1]["stopped"] and
                (row["status"] != "infrastructure_error" or len(attempts) == 2),
                "Primary panel must have terminal receipts before launching sensitivity")
    successful = {(row["recording"], row["spacing"]) for row in rows
                  if row["method"] == "TCO40" and row["status"] == "completed"}
    count = sum(all((recording, spacing) in successful for spacing in ("short", "long"))
                for recording in record["recordings"])
    require(count < 4, "All four native-raster TCO40 short–long pairs are available")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "precheck", "run", "status"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    record = read(REGISTER)
    input_manifest, jobs = verify_record(record)
    if args.action == "plan":
        print(json.dumps(jobs, indent=2))
        return
    if args.action == "precheck":
        for job in jobs:
            path = SCRATCH / "inputs" / "model" / (job["slug"] + ".npz")
            require(sha(path) == job["input_file_sha256"], f"Sensitivity model packet changed: {path}")
        with patch.object(primary, "REGISTER", REGISTER), patch.object(primary.local.gpu, "MANIFEST", REGISTER):
            print(json.dumps(primary.verify_runtime(record), indent=2))
        return
    if args.action == "run":
        matched_pairs = verify_trigger()
        primary.require_published(Path(__file__).resolve(), ROOT / WORKER)
        print(f"Primary delivered {matched_pairs}/4 TCO40 short–long pairs. Starting sensitivity.", flush=True)
    with patch.multiple(primary, STUDY=STUDY, REGISTER=REGISTER, SCRATCH=SCRATCH,
                        PACKETS=SCRATCH / "inputs", WORKERS=WORKERS):
        if args.action == "run":
            primary.run(record, jobs, input_manifest, args.limit)
        else:
            rows = primary.status_rows(jobs)
            for row in rows:
                print(row["recording"], row["spacing"], row["method"], row["status"])
            print(dict(Counter(row["status"] for row in rows)))


if __name__ == "__main__":
    main()
