"""Recover the two synchronized output-branch timings from the 15 original runs."""
from statistics import mean, median

from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_stage1_gpu import PUBLIC, ROOMS, SEEDS


def report():
    choices = PUBLIC / "scale_choice/choices.json"
    worker = ROOT / "scripts/run_tco_fixed_camera.py"
    registry = ROOT / "manifests/tco_frontier_depth_storage_v1.json"
    if read(registry)["pins"]["scripts/run_tco_fixed_camera.py"] != sha(worker):
        raise ValueError("Timing boundaries in the original worker changed")
    rooms = {}
    for room in ROOMS:
        cases = [r for r in read(choices)["rows"] if r["room"] == room]
        if sorted(c["seed"] for c in cases) != sorted(SEEDS):
            raise ValueError("Missing room or seed")
        rows = []
        for c in sorted(cases, key=lambda r:r["seed"]):
            folder = ROOT / "reports/tco_frontier_v1/depth_storage/cases" / c["id"] / "attempt01"
            file = folder / "model/complete.json"
            r, t = read(file), read(folder / "terminal.json")
            if (t["status"] != "completed" or t["complete_sha256"] != sha(file) or r["id"] != c["id"]
                    or r["readouts_sha256"] != c["readouts_sha256"] or r["predictions_sha256"] != c["prediction_sha256"]
                    or r["completed_adam_updates"] != 10 or r["arm"] != "PackedStorage10" or r["seed"] != c["seed"]
                    or r["diagnostic_camera_calls"] != 0 or r["provided_renderer_calls"] != 0 or r["camera_head_calls"] != 12):
                raise ValueError("Changed or inapplicable branch-timing receipt")
            shared = r["shared_model_seconds"]
            final, starting = r["supplied_readout_seconds"], r["diagnostic_seconds"]
            if min(shared, final, starting) <= 0 or abs(shared + final - r["supplied_scene_seconds"]) > 1e-8:
                raise ValueError("Inconsistent branch timings")
            rows.append(dict(seed=r["seed"], id=c["id"], receipt_sha256=sha(file), common_seconds=shared,
                             final_branch_ms=1000*final, starting_diagnostic_branch_ms=1000*starting,
                             final_scene_seconds=r["supplied_scene_seconds"], starting_scene_estimate_seconds=shared+starting,
                             paired_ms_saved=1000*(final-starting)))
        summary={k:median(r[k] for r in rows) for k in ("final_branch_ms","starting_diagnostic_branch_ms",
                 "final_scene_seconds","starting_scene_estimate_seconds","paired_ms_saved")}
        summary["estimated_time_ratio"]=summary["starting_scene_estimate_seconds"]/summary["final_scene_seconds"]
        rooms[room] = dict(rows=rows, median=summary)
    return dict(rooms=rooms, equal_room_estimated_time_ratio=mean(r["median"]["estimated_time_ratio"] for r in rooms.values()),
                original_worker_sha256=sha(worker), original_registration_sha256=sha(registry),
                linked_scale_cases_sha256=sha(choices), rental_compute_usd=0,
                interpretation="Final-scale elapsed time is the registered supplied-camera deployment timer. Starting-scale elapsed time is reconstructed from the same common scene time and the synchronized diagnostic branch of the same process. For this arm, that branch computes the starting multiplier, references the already-built native cloud, and reconstructs and copies the supplied-camera starting-scale cloud. It always follows the native and final-scale outputs. The fixed order and allocator state can affect the milliseconds; no standalone deployment advantage follows from this comparison. Model checkpoint loading and reference scoring are outside both scene timers.")


if __name__ == "__main__":
    result = report()
    seal(PUBLIC / "scale_choice/timing.json", result)
    print(result["rooms"]["courtyard"]["median"], result["equal_room_estimated_time_ratio"])
