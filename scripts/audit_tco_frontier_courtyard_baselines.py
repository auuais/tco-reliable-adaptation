"""Trace the Courtyard depth multiplier to camera baselines using only saved poses."""
import argparse
from itertools import combinations
from statistics import median

import numpy as np

from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_stage1_gpu import PACKETS, PUBLIC, SEEDS


PAIRS = list(combinations(range(5), 2))


def lengths(extrinsics):
    poses = np.asarray(extrinsics, dtype=np.float64).reshape(5, *extrinsics.shape[-2:])
    centres = -(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, 3:4])[:, :, 0]
    values = np.asarray([np.linalg.norm(centres[i] - centres[j]) for i, j in PAIRS])
    if not np.all(np.isfinite(values) & (values > 1e-6)):
        raise ValueError("This trace requires all ten observable baselines")
    return values


def load_model(directory, packet, frames):
    receipt = read(directory / "complete.json")
    prediction = directory / "prediction.npz"
    if (receipt["predictions_sha256"] != sha(prediction) or receipt["input_file_sha256"] != sha(packet)
            or receipt["frames"] != frames or receipt["room"] != "courtyard"):
        raise ValueError("Different Courtyard model or view order")
    with np.load(prediction, allow_pickle=False) as output:
        poses = output["extrinsics"]
    return receipt, lengths(poses)


def summarize(result, final, supplied, initial):
    initial_scale = median(supplied / initial)
    final_scale = median(supplied / final)
    if (result["completed_adam_updates"] != 10 or abs(initial_scale - result["initial_scale"]["scale"]) > 1e-4
            or abs(final_scale - result["final_predicted_scale"]["scale"]) > 1e-4):
        raise ValueError("Saved camera separations do not reproduce both logged multipliers")
    omit = {}
    for view, frame in enumerate(result["frames"]):
        keep = [view not in pair for pair in PAIRS]
        omit[str(frame)] = median((supplied / final)[keep]) / median((supplied / initial)[keep])
    return dict(seed=result["seed"], prediction_sha256=result["predictions_sha256"],
                start_multiplier=initial_scale, final_multiplier=final_scale,
                final_to_initial_multiplier=final_scale / initial_scale,
                grown_predicted_baselines=int(np.count_nonzero(final > initial)),
                final_to_initial_multiplier_omitting_frame=omit,
                predicted_baseline_change_pct=(100 * (final / initial - 1)).tolist())


def run(all_controls=False):
    packet = PACKETS / "model/courtyard.npz"
    frames = [0, 5, 10, 15, 20]
    with np.load(packet, allow_pickle=False) as data:
        supplied = lengths(data["extrs"])
    frozen_dir = ROOT / "reports/tco_fixed_camera_cache10_v1/cases/courtyard_7_ZERO/attempt01/model"
    frozen, initial = load_model(frozen_dir, packet, frames)
    trace = read(PUBLIC / "courtyard_scale.json")["comparisons"]["courtyard"]["rows"]
    observations = []
    for seed in SEEDS:
        row, = [item for item in trace if item["seed"] == seed]
        directory = ROOT / "reports/tco_frontier_v1/depth_storage/cases" / row["case"] / "attempt01/model"
        result, final = load_model(directory, packet, frames)
        if result["seed"] != seed or result["arm"] != "PackedStorage10" or result["readouts_sha256"] != row["readouts_sha256"]:
            raise ValueError("A different optimized run was selected")
        observations.append(summarize(result, final, supplied, initial))
    output = dict(
        purpose="Retrospective development trace on five identical Courtyard frames. Pose arrays alone reproduce the gauge. Dropping a camera here recomputes the gauge on six existing pairs and does not rerun the model or score a new method.",
        frame_pairs=[[frames[i], frames[j]] for i, j in PAIRS], supplied_baselines_m=supplied.tolist(),
        frozen_predicted_baselines_model_units=initial.tolist(), frozen_prediction_sha256=frozen["predictions_sha256"],
        source_scale_replay_sha256=sha(PUBLIC / "courtyard_scale.json"), rows=observations,
        scale_definition="Median of ten supplied/model camera-centre distance ratios computed independently in each reconstruction.",
        rental_compute_usd=0)
    seal(PUBLIC / "courtyard_baselines.json", output)
    # Freeze the two controls which had completed when this development question arose.
    controls = []
    for seed in (17, 117):
        directory = ROOT / f"reports/tco_frontier_v1/stage1_gpu/cases/g_courtyard_{seed}_Full10/attempt01/model"
        result, final = load_model(directory, packet, frames)
        if result["seed"] != seed or result["arm"] != "Full10":
            raise ValueError("A different ordinary run was selected")
        controls.append(summarize(result, final, supplied, initial))
    seal(PUBLIC / "courtyard_baseline_controls.json", dict(arm="Full10", rows=controls,
         candidate_trace_sha256=sha(PUBLIC / "courtyard_baselines.json"),
         coverage="First two completed ordinary seeds at audit time. The complete registered geometry comparison runs separately."))
    if all_controls:
        result, final = load_model(ROOT / "reports/tco_frontier_v1/stage1_gpu/cases/g_courtyard_1017_Full10/attempt01/model",
                                   packet, frames)
        if result["seed"] != 1017 or result["arm"] != "Full10":
            raise ValueError("A different third ordinary run was selected")
        controls.append(summarize(result, final, supplied, initial))
        seal(PUBLIC / "courtyard_baseline_controls_all.json", dict(arm="Full10", rows=controls,
             original_two_seed_trace_sha256=sha(PUBLIC / "courtyard_baseline_controls.json"),
             matched_surfaces_sha256=sha(PUBLIC / "scale_choice/courtyard_standard_surfaces.json")))
    for name, rows in (("PackedStorage10", observations), ("Full10", controls)):
        for row in rows:
            print(name, row["seed"], round(row["final_to_initial_multiplier"], 5),
                  [round(v, 1) for v in row["predicted_baseline_change_pct"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-controls", action="store_true")
    run(parser.parse_args().all_controls)
