"""Freeze, replay and evaluate the trajectory-scale intervention on all ten transfer pairs."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import run_tco_packed_depth_consensus as replay
from tco_packed_loo_trajectory_scale import replace_scale, scale

ROOT, read, seal, sha = replay.ROOT, replay.read, replay.seal, replay.sha
STUDY = "tco_packed_loo_trajectory_scale_v1"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = ROOT / "reports" / STUDY
PROTOCOL = PUBLIC / "protocol.json"
MODEL_SEAL = PUBLIC / "model_only.json"
METHOD = ROOT / "scripts/tco_packed_loo_trajectory_scale.py"
CONSENSUS_PROTOCOL = ROOT / "results/tco_packed_depth_consensus_v1/protocol.json"


def configure():
    replay.STUDY = STUDY
    replay.PUBLIC = PUBLIC
    replay.PRIVATE = PRIVATE
    replay.PROTOCOL = PROTOCOL
    replay.MODEL_SEAL = MODEL_SEAL
    replay.METHOD = METHOD


def pins():
    files = (Path(__file__).resolve(), CONSENSUS_PROTOCOL)
    return {**replay.pinned(), **{file.relative_to(ROOT).as_posix(): sha(file) for file in files}}


def freeze():
    reference = read(CONSENSUS_PROTOCOL)
    seal(PROTOCOL, dict(study=STUDY, frozen_utc=datetime.now(timezone.utc).isoformat(), roster=reference["roster"],
         pins=pins(), rationale="Exploratory mechanism-driven candidate after the paired scalar swaps identified a major final-multiplier contribution on Pumpkin and Red Kitchen. Ordinary pairwise median ratios weight each baseline equally; through-origin least squares weights squared predicted baseline lengths.",
         candidate="Compute supplied and Packed predicted camera centres independently from their world-to-camera matrices. For each omitted camera, fit one positive through-origin least squares slope mapping the six predicted distances among the remaining four cameras to their corresponding supplied distances. Take the median of the five slopes. Use the ordinary multiplier if a slope is undefined, nonfinite, or nonpositive. No other parameter, clip, or scene-dependent rule.",
         study_type="Retrospective second method screen on the full pre-existing paired roster. Candidate motivated by already observed swap results. Single seed per scene.",
         inference_inputs="Supplied camera poses and intrinsics, PackedStorage10 predicted camera centres and own depth. Replay rescales the standard supplied point map around its existing camera centres, algebraically equivalent to substituting the multiplier before unprojection. No Full10 or reference files enter generation.",
         metric=reference["metric"], success_rule=reference["success_rule"],
         timing="Single-thread CPU wall time for the five scalar fits and all-pixel FP32 ray rescale on in-memory arrays. Excludes model inference, I/O, reference scoring and the original supplied-map reconstruction. Scalar fitting time retained separately.",
         rental_compute_usd=0))
    print(sha(PROTOCOL), flush=True)


def predict():
    rows = []
    for cohort, job, archived, packets, stem, *_ in replay.sources():
        model = replay.load_npz(packets / "model" / (job["slug"] + ".npz"), job["input_file_sha256"])
        replay.verify_model(model, job)
        directory = ROOT / "reports" / stem / "cases" / archived["attempt_path"] / "model"
        receipt_path = directory / "complete.json"
        if sha(receipt_path) != archived["receipt_sha256"]:
            raise ValueError(f"Changed model receipt for {job['id']}")
        receipt = read(receipt_path)
        prediction = replay.load_npz(directory / "prediction.npz", archived["predictions_sha256"])
        maps = replay.load_npz(directory / "readouts.npz", archived["readouts_sha256"])
        if (replay.signature(prediction) != receipt["output_sha256"] or
                replay.signature(maps) != receipt["readouts_array_sha256"]):
            raise ValueError(f"Decoded model result changed for {job['id']}")
        points = maps["canonical_supplied"]
        ordinary_scale = receipt["final_predicted_scale"]["scale"]
        start = perf_counter()
        candidate_scale, fits = scale(model["extrs"], prediction["extrinsics"][0], ordinary_scale)
        fit_seconds = perf_counter() - start
        refined = replace_scale(points, model["extrs"], ordinary_scale, candidate_scale)
        elapsed = perf_counter() - start
        target = PRIVATE / "predictions" / (job["id"] + ".npy")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if not replay.np.array_equal(replay.np.load(target, allow_pickle=False), refined):
                raise ValueError(f"Existing candidate differs for {job['id']}")
        else:
            replay.np.save(target, refined, allow_pickle=False)
        rows.append(dict(cohort=cohort, room=job["room"], id=job["id"], seal_sha256=sha(target),
                         valid_raster_points=int(points.size // 3), final_scale=ordinary_scale,
                         candidate_scale=candidate_scale, leave_one_out_scales=fits,
                         fallback=None in fits, source_readout_sha256=archived["readouts_sha256"],
                         elapsed_seconds=elapsed, scalar_fit_seconds=fit_seconds))
        print(job["id"], ordinary_scale, candidate_scale, round(elapsed, 5), flush=True)
    seal(MODEL_SEAL, dict(protocol_sha256=sha(PROTOCOL), rows=rows))


def score(rooms):
    if rooms:
        source_iterator, original_read = replay.sources, replay.read

        def filtered(path):
            value = original_read(path)
            if path == MODEL_SEAL:
                return dict(value, rows=[row for row in value["rows"] if row["room"] in rooms])
            return value

        all_rooms = {job["room"] for _, job, *_ in source_iterator()}
        if not set(rooms) <= all_rooms:
            raise ValueError("Unknown room")
        replay.sources = lambda: (entry for entry in source_iterator() if entry[1]["room"] in rooms)
        replay.read = filtered
    replay.score()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "predict", "score", "summarize"))
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--room", action="append")
    args = parser.parse_args()
    configure()
    if args.stage == "freeze":
        freeze()
        return
    if read(PROTOCOL)["pins"] != pins():
        raise ValueError("Code or archive changed after protocol freeze")
    if args.stage == "predict":
        predict()
    elif args.stage == "score":
        score(args.room)
    elif args.comparison is not None:
        replay.summarize(args.comparison)
    else:
        parser.error("summarize requires --comparison")


if __name__ == "__main__":
    main()
