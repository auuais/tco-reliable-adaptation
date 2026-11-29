"""Seal image-only choices before measuring their effect on archived surface errors."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from report_tco_fixed_camera_cache import ERRORS, add, comparison, room_key
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_completion import SOURCES, first
from tco_frontier_score_snapshot import snapshot


DESIGN = ROOT / "manifests/tco_frontier_photometric_scale_v1.json"
ALGORITHM = ROOT / "scripts/tco_photometric_scale_vote.py"
FIXTURE = ROOT / "scripts/test_tco_photometric_scale_vote.py"
PUBLIC = first.PUBLIC / "photometric_scale"
CHOICES = PUBLIC / "choices.json"
TIMING = PUBLIC / "cpu_times.json"
VERDICT = PUBLIC / "scores.json"
ARMS = ("Full10", "PackedStorage10")
READOUTS = {"starting": "shared_s0", "final": "supplied"}


def jobs(arm):
    manifest = SOURCES[arm][0]
    entries = [j for j in read(manifest)["jobs"] if j["phase"] == "clean" and j["arm"] == arm]
    keys = {(j["room"], j["seed"]) for j in entries}
    if len(entries) != 15 or keys != {(r, s) for r in first.ROOMS for s in first.SEEDS}:
        raise ValueError("Expected all 15 registered room-seed combinations")
    return sorted(entries, key=lambda j: (j["dataset"], j["room"], j["seed"]))


def choose_one(job):
    import numpy as np
    from tco_photometric_scale_vote import choose_scale

    case = SOURCES[job["arm"]][1] / "cases" / job["id"]
    receipts = sorted(case.glob("attempt*/terminal.json"))
    if not receipts:
        raise ValueError("Original run lacks a terminal status: " + job["id"])
    terminal = read(receipts[-1])
    if terminal["id"] != job["id"] or not terminal["stopped"] or read(receipts[-1].parent / "job.json") != job:
        raise ValueError("Unmatched original job or terminal evidence")
    row = {k: job[k] for k in ("id", "arm", "seed", "room", "dataset", "frames", "input_sha256", "input_file_sha256")}
    row.update(status=terminal["status"], terminal_sha256=sha(receipts[-1]))
    if terminal["status"] != "completed":
        if terminal["status"] != "timeout" or len(receipts) != 2 or any(read(r)["status"] != "timeout" for r in receipts):
            raise ValueError("Unexpected original failure or retry status")
        return row, None

    model = receipts[-1].parent / "model"
    record = read(model / "complete.json")
    packet = first.PACKETS / "model" / (job["slug"] + ".npz")
    prediction = model / "prediction.npz"
    if (sha(packet) != job["input_file_sha256"] or sha(model / "complete.json") != terminal["complete_sha256"]
            or sha(prediction) != record["predictions_sha256"] or any(record.get(k) != v for k, v in job.items())
            or record["completed_adam_updates"] != 10):
        raise ValueError("Prediction, packet or model receipt changed")
    with np.load(packet, allow_pickle=False) as data, np.load(prediction, allow_pickle=False) as archive:
        images, extrinsics, intrinsics = (data[k] for k in ("images", "extrs", "intrs"))
        depth = archive["depth"]
    if depth.shape != (1, 5, *images.shape[-2:], 1):
        raise ValueError("Raw depth and input image grid differ")
    final = float(record["final_predicted_scale"]["scale"])
    starting = float(record["initial_scale"]["scale"])
    tick = perf_counter()
    vote = choose_scale(images, depth[0, ..., 0], extrinsics, intrinsics, final, starting)
    elapsed = perf_counter() - tick
    if vote["selected"] not in READOUTS:
        raise ValueError("Unknown output scale")
    row.update(model_receipt_sha256=terminal["complete_sha256"], predictions_sha256=record["predictions_sha256"],
               readouts_sha256=record["readouts_sha256"], final_scale=final, starting_scale=starting, vote=vote)
    return row, elapsed


def choose():
    committed(DESIGN, ALGORITHM, FIXTURE, Path(__file__), *[SOURCES[arm][0] for arm in ARMS])
    rows, times = [], {}
    for arm in ARMS:
        for job in jobs(arm):
            row, elapsed = choose_one(job)
            rows.append(row)
            if elapsed is not None:
                times[job["id"]] = elapsed
    if len(rows) != 30 or len(times) != 27:
        raise ValueError("The original 30 slots must retain all three missing ordinary reconstructions")
    seal(CHOICES, dict(study=DESIGN.stem, design_sha256=sha(DESIGN), selector_sha256=sha(ALGORITHM),
                       fixture_sha256=sha(FIXTURE), runner_sha256=sha(Path(__file__)), rows=rows, rental_compute_usd=0))
    if not TIMING.exists():
        seal(TIMING, dict(choices_sha256=sha(CHOICES), cpu_seconds_by_case=times, median_seconds=median(times.values()),
                          scope="Local CPU selector only, after arrays were loaded. Excludes input decoding, model and "
                                "final point cloud. These are descriptive archive times, not end-to-end deployment measurements."))
    print("Sealed", len(times), "RGB choices and", len(rows) - len(times), "missing original outputs")


def score():
    committed(CHOICES, DESIGN, ALGORITHM, FIXTURE, Path(__file__))
    sealed = read(CHOICES)
    if any(sealed[key] != sha(path) for key, path in (("design_sha256", DESIGN), ("selector_sha256", ALGORITHM),
                                                      ("runner_sha256", Path(__file__)), ("fixture_sha256", FIXTURE))):
        raise ValueError("The registered vote or committed choices changed")
    baseline = read(first.PUBLIC / "depth_storage/replication_deadline_availability.json")
    index, snapshots, cases = {}, {}, []
    for arm in ARMS:
        registry, _, folder, _ = SOURCES[arm]
        source_sha = baseline["control_sha256" if arm == "Full10" else "candidate_sha256"]
        release, snapshots[arm] = snapshot(folder / "gpu_rows.json", source_sha)
        if release["registration_sha256"] != sha(registry):
            raise ValueError("Unexpected score registration")
        by_id = {}
        for raw in release["rows"]:
            if raw["arm"] == arm and raw["readout"] in READOUTS.values() and raw["status"] == "completed":
                endpoints = by_id.setdefault(raw["id"], {})
                if raw["readout"] in endpoints:
                    raise ValueError("Duplicate scored endpoint")
                endpoints[raw["readout"]] = raw
        decisions = {r["id"]: r for r in sealed["rows"] if r["arm"] == arm}
        if set(decisions) != {j["id"] for j in jobs(arm)} or set(by_id) != {k for k,r in decisions.items() if r["status"] == "completed"}:
            raise ValueError("Choice or score coverage changed")
        for identifier, row in decisions.items():
            if row["status"] != "completed":
                cases.append(dict(id=identifier, status=row["status"]))
                continue
            endpoints = by_id[identifier]
            chosen = row["vote"]["selected"]
            for label, branch in (("final", "final"), ("starting", "starting"), ("vote", chosen)):
                raw = endpoints[READOUTS[branch]]
                if any(raw[k] != row[k] for k in ("id", "seed", "room", "dataset", "frames", "input_sha256",
                                                  "model_receipt_sha256", "predictions_sha256", "readouts_sha256")):
                    raise ValueError("The selected readout does not match the sealed prediction")
                add(index, raw, label)
            cases.append(dict(id=identifier, status=row["status"], selected=chosen,
                              errors_mm={branch: {m: endpoints[name][m] for m in ERRORS} for branch, name in READOUTS.items()},
                              score_sha256=endpoints["supplied"]["score_sha256"]))
    matched = baseline["per_room_observed_seeds"]
    all_compound = {room: list(first.SEEDS) for room in matched}
    def compare(sites, left, right):
        result = comparison(index, sites, left, right, ERRORS)
        if not result["complete_coverage"]:
            raise ValueError("Unexpected missing paired readout")
        return result
    compound = compare(all_compound, "PackedStorage10/vote", "PackedStorage10/final")
    standard = compare(matched, "Full10/vote", "Full10/final")
    head_to_head = compare(matched, "PackedStorage10/vote", "Full10/vote")
    final_only = compare(matched, "PackedStorage10/final", "Full10/final")
    for metric in ERRORS:
        if final_only["metrics"][metric] != baseline["conditional_estimates"]["supplied"]["metrics"][metric]:
            raise ValueError("Failed to reproduce the original final-scale comparison")
    switches = {arm: sum(r["vote"]["selected"] == "starting" for r in sealed["rows"]
                         if r["arm"] == arm and r["status"] == "completed") for arm in ARMS}
    own = [compound["metrics"][m]["ratio"] for m in ERRORS]
    advance = switches["PackedStorage10"] > 0 and max(own) <= 1 and min(own) <= .99 and all(
        head_to_head["metrics"][m]["ratio"] <= 1.05 for m in ERRORS)
    return dict(study=DESIGN.stem, choices_sha256=sha(CHOICES), score_snapshots=snapshots, switches=switches,
                cases=cases, compound_vs_own_final=compound, standard_vs_own_final=standard, both_use_vote=head_to_head,
                both_use_final=final_only, advances_to_more_exposed_validation=advance, rental_compute_usd=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("choose", "score", "verify"))
    args = parser.parse_args()
    if args.action == "choose":
        choose()
    else:
        result = score()
        if args.action == "verify":
            if read(VERDICT) != result:
                raise ValueError("Published result diverges from committed choices")
        else:
            seal(VERDICT, result)
        print("Starting-scale votes:", result["switches"], "advance:", result["advances_to_more_exposed_validation"])
