"""Test whether the shape of a camera trajectory identifies the better metric depth scale."""
import argparse
from pathlib import Path
from statistics import mean, median

import numpy as np

from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_stage1_gpu import PACKETS, PUBLIC, ROOMS, SEEDS
from tco_frontier_components import camera_centres


DESIGN = ROOT / "manifests/tco_frontier_scale_choice_v1.json"
STORAGE = ROOT / "manifests/tco_frontier_depth_storage_v1.json"
INVENTORY = ROOT / "results/tco_fixed_camera_cache10_v1/archive_inventory.json"
CHOICES = PUBLIC / "scale_choice/choices.json"
SCORES = PUBLIC / "courtyard_scale.json"
METRICS = ("accuracy_mm", "completeness_mm")


def distances(poses):
    i, j = np.triu_indices(5, 1)
    centres = camera_centres(poses.astype(np.float64))
    return np.linalg.norm(centres[i] - centres[j], axis=1)


def estimate(supplied, own):
    if not np.all(np.isfinite(own) & np.isfinite(supplied) & (own > 1e-6) & (supplied > 1e-6)):
        return None
    scale = float(np.median(supplied / own))
    residual = float(np.abs(np.log(scale * own / supplied)).mean())
    return dict(multiplier=scale, log_residual=residual)


def selection(start, final):
    return "starting" if start and final and start["log_residual"] + 1e-7 < final["log_residual"] else "final"


def frozen_pose(room, inputs):
    zero = [r for r in inputs if r["room"] == room and r["arm"] == "ZERO" and r["registry"].startswith("historical")]
    if len(zero) != 3 or any(r["steps"] != 0 or r["status"] != "completed" for r in zero):
        raise ValueError("Missing historical frozen rig")
    poses = []
    hashes = sorted({r["source_file_sha256"] for r in zero})
    for digest in hashes:
        file = PACKETS.parent / "sources" / (digest + ".npz")
        if sha(file) != digest:
            raise ValueError("Changed historical frozen rig")
        with np.load(file, allow_pickle=False) as data:
            poses.append(data["extrinsics"][0])
    if any(not np.array_equal(p, poses[0]) for p in poses[1:]):
        raise ValueError("Frozen rigs disagree across seeds")
    return poses[0], hashes, zero


def choose():
    committed(DESIGN, STORAGE, INVENTORY, Path(__file__))
    source = read(INVENTORY)
    jobs = read(STORAGE)["jobs"]
    result = []
    for name in ROOMS:
        room, = [r for r in source["rooms"] if r["room"] == name]
        packet = PACKETS / "model" / (room["slug"] + ".npz")
        if sha(packet) != room["model_file_sha256"]:
            raise ValueError("Different supplied camera packet")
        with np.load(packet, allow_pickle=False) as data:
            supplied = distances(data["extrs"])
        initial, frozen_files, original = frozen_pose(name, source["rows"])
        start = estimate(supplied, distances(initial))
        for seed in SEEDS:
            job, = [j for j in jobs if (j["room"], j["seed"], j["arm"]) == (name, seed, "PackedStorage10")]
            directory = ROOT / "reports/tco_frontier_v1/depth_storage/cases" / job["id"] / "attempt01/model"
            record = read(directory / "complete.json")
            prediction = directory / "prediction.npz"
            if (any(record.get(k) != v for k, v in job.items()) or sha(prediction) != record["predictions_sha256"]
                    or any(z["input_sha256"] != job["input_sha256"] or z["frames"] != job["frames"] for z in original)
                    or job["input_file_sha256"] != sha(packet) or record["completed_adam_updates"] != 10):
                raise ValueError("Unmatched frames or adapted model")
            with np.load(prediction, allow_pickle=False) as data:
                final = estimate(supplied, distances(data["extrinsics"][0]))
            for e, k in ((start, "initial_scale"), (final, "final_predicted_scale")):
                if e and not np.isclose(e["multiplier"], record[k]["scale"], rtol=1e-5, atol=1e-7):
                    raise ValueError("Pose-only reconstruction of a measured multiplier disagreed")
            result.append(dict(room=name, seed=seed, id=job["id"], selected=selection(start, final),
                               start=start, final=final, frozen_files=frozen_files, input_sha256=job["input_sha256"],
                               prediction_sha256=sha(prediction), readouts_sha256=record["readouts_sha256"]))
    seal(CHOICES, dict(protocol_sha256=sha(DESIGN), code_sha256=sha(Path(__file__)), rows=result))


def evaluate():
    committed(CHOICES, SCORES, DESIGN, Path(__file__))
    publication = read(CHOICES)
    if publication["protocol_sha256"] != sha(DESIGN) or publication["code_sha256"] != sha(Path(__file__)):
        raise ValueError("Scale choices changed after selection")
    scores = read(SCORES)["comparisons"]
    rooms = {}
    rules = ("selected", "starting", "final")
    for room in ROOMS:
        cases = [r for r in publication["rows"] if r["room"] == room]
        if sorted(r["seed"] for r in cases) != sorted(SEEDS):
            raise ValueError("Incomplete three-seed choices")
        rows = []
        for r in cases:
            raw, = [x for x in scores[room]["rows"] if x["seed"] == r["seed"]]
            if raw["case"] != r["id"] or raw["readouts_sha256"] != r["readouts_sha256"]:
                raise ValueError("Different saved depth readouts")
            rows.append(dict(seed=r["seed"], choice=r["selected"], selected=raw[r["selected"]],
                             starting=raw["starting"], final=raw["final"]))
        mm = {rule:{k:median(r[rule][k] for r in rows) for k in METRICS} for rule in rules}
        mm["frozen"] = scores[room]["median_mm"]["frozen"]
        rooms[room] = dict(rows=rows, median_mm=mm, n_starting=sum(r["choice"] == "starting" for r in rows))
    ratios = {rule:{control:{k:mean(r["median_mm"][rule][k] / r["median_mm"][control][k] for r in rooms.values())
                              for k in METRICS} for control in ("final", "frozen")} for rule in rules}
    court = rooms["courtyard"]["median_mm"]
    count = sum(r["n_starting"] for r in rooms.values())
    advance = count > 0 and all(ratios["selected"]["final"][k] < 1 and court["selected"][k] < court["final"][k] for k in METRICS)
    record = dict(rooms=rooms, equal_room_ratios=ratios, times_starting_used=count, total_cases=15,
                  follow_up_in_other_development_scenes=advance, choices_sha256=sha(CHOICES), scores_sha256=sha(SCORES),
                  scope="Exposed development diagnostic; neither fresh verification nor a time/memory measurement.", rental_compute_usd=0)
    seal(CHOICES.parent / "scores.json", record)
    print("starting chosen", count, "/15; selected/final", ratios["selected"]["final"], "advance", advance)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("choose", "score"))
    if p.parse_args().action == "choose":
        choose()
    else:
        evaluate()
