"""Descriptive seed-7 portability replay of the already frozen trajectory scale."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
import sys

import run_tco_packed_loo_trajectory_scale as loo

replay = loo.replay
ROOT, read, seal, sha = replay.ROOT, replay.read, replay.seal, replay.sha
STUDY = "tco_packed_loo_external_seed7_v1"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = ROOT / "reports" / STUDY
PROTOCOL = PUBLIC / "protocol.json"
PREVIOUS_AMENDMENT = PUBLIC / "scorer_amendment.json"
AMENDMENT = PUBLIC / "scorer_amendment_02.json"
MODEL_SEAL = PUBLIC / "model_only.json"
SOURCE = "tco_ten_fresh_fixed_v1"
ORIGINAL = ROOT / "results" / SOURCE
REGISTER = ROOT / "manifests" / (SOURCE + ".json")
PREDICTIONS = ORIGINAL / "sealed_model_predictions.json"
SCORES = ORIGINAL / "fresh_rows.json"
RECOVERY = ORIGINAL / "cuda_recovery/0516ebb24052439e837c52b5649aab75/surface.json"
PACKETS = Path("E:/ResearchData/TCO/preparation/tco_frontier_v1")
ERRORS = replay.ERRORS


def sources():
    model_rows = read(PREDICTIONS)
    if model_rows["roster_sha256"] != sha(REGISTER):
        raise ValueError("Fresh model manifest does not match registration")
    by_id = {row["id"]: row for row in model_rows["cases"]}
    for job in read(REGISTER)["jobs"]:
        if job["seed"] == 7 and job["arm"] == "PackedStorage10":
            row = by_id[job["id"]]
            if row["status"] != "completed":
                raise ValueError(f"Missing predeclared Packed source {job['id']}")
            yield job["cohort"], job, dict(row, attempt_path=row["path"]), PACKETS, SOURCE, REGISTER, PREDICTIONS


def pins():
    files = (Path(__file__).resolve(), loo.PROTOCOL, loo.METHOD, Path(loo.__file__),
             Path(replay.__file__), replay.EVALUATOR, REGISTER, PREDICTIONS, SCORES, RECOVERY)
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in files}


def freeze():
    roster = [dict(cohort=c, id=j["id"], room=j["room"], frames=j["frames"], seed=j["seed"],
                   input_sha256=j["input_sha256"], reference_sha256=j["reference_sha256"],
                   receipt_sha256=r["receipt_sha256"], predictions_sha256=r["predictions_sha256"],
                   readouts_sha256=r["readouts_sha256"])
              for c, j, r, *_ in sources()]
    if len(roster) != 12 or any(sum(row["cohort"] == c for row in roster) != 6 for c in ("arkit", "hypersim")):
        raise ValueError("Expected the complete seed-seven roster of both external datasets")
    seal(PROTOCOL, dict(study=STUDY, frozen_utc=datetime.now(timezone.utc).isoformat(), pins=pins(), roster=roster,
         original_candidate_protocol_sha256=sha(loo.PROTOCOL),
         scope="Separate descriptive stress test of the unchanged LOO formula. The original ten-scene decision remains failed. Use all six site groups per dataset at seed 7.",
         controls="Use supplied-camera registered Packed and Full10 where available. Use bound A40 Full10 recovery for geometry only when the RTX 3080 control timed out, and record both labels. Preserve original reference support. Report equal-scene mean ratios, counts over 5% and good-scene harms over 2%.",
         scoring="Use the pinned native CPU Umeyama, 0.1 m ICP and two-direction distance used in the first LOO replay. Compare to the archived Packed score that was independently reproduced to within 0.02 mm in the original signed experiment.",
         rental_compute_usd=0))
    print(sha(PROTOCOL), flush=True)


def predict():
    for name, value in (("STUDY", STUDY), ("PUBLIC", PUBLIC), ("PRIVATE", PRIVATE),
                        ("PROTOCOL", PROTOCOL), ("MODEL_SEAL", MODEL_SEAL)):
        setattr(loo, name, value)
    replay.sources = sources
    loo.predict()


def controls():
    registration = read(REGISTER)
    scored, recovered = read(SCORES), read(RECOVERY)
    if (scored["roster_sha256"] != sha(REGISTER) or
        scored["predictions_sha256"] != sha(PREDICTIONS) or recovered["primary_prediction_seal_sha256"] != sha(PREDICTIONS)):
        raise ValueError("Fresh score provenance failed")
    all_rows = {row["id"]: row for row in scored["rows"]
                if row["seed"] == 7 and (row["readout"] == "supplied" or row["status"] != "completed")}
    recoveries = {row["id"]: row for row in recovered["rows"] if row["status"] == "completed"}
    full_jobs = {j["room"]: j for j in registration["jobs"] if j["seed"] == 7 and j["arm"] == "Full10"}
    source = {}
    for cohort, job, original, *_ in sources():
        packed = all_rows[job["id"]]
        discrepancy = packed.get("independent_rescore_max_abs_mm")
        if (packed["status"] != "completed" or packed["model_receipt_sha256"] != original["receipt_sha256"] or
                (discrepancy is not None and discrepancy > .02)):
            raise ValueError(f"Unqualified Packed score {job['id']}")
        full_job = full_jobs[job["room"]]
        full = all_rows[full_job["id"]]
        identity = ("frames", "seed", "input_sha256", "reference_sha256")
        if any(packed[k] != full[k] or packed[k] != job[k] for k in identity):
            raise ValueError(f"Source identity failed {job['id']}")
        if full["status"] == "completed":
            geometry, device, receipt = full, "RTX 3080", full["model_receipt_sha256"]
        elif full_job["id"] in recoveries:
            matched = recoveries[full_job["id"]]
            if any(matched[k] != job[k] for k in identity):
                raise ValueError(f"A40 recovery identity failed {job['id']}")
            geometry, device, receipt = matched["readouts"]["supplied"], recovered["gpu"], matched["model_receipt_sha256"]
        else:
            geometry, device, receipt = None, None, None
        if geometry and (geometry["valid_points"] != packed["valid_points"] or geometry["protocol"] != packed["protocol"]):
            raise ValueError(f"Comparison support failed {job['id']}")
        source[job["id"]] = dict(packed={k: packed[k] for k in ERRORS},
                                 full={k: geometry[k] for k in ERRORS} if geometry else None,
                                 local_full_status=full["status"], full_geometry_gpu=device, full_receipt_sha256=receipt,
                                 valid_reference_points=packed["valid_points"],
                                 independent_packed_rescore_max_abs_mm=discrepancy)
    return source


def score(index, count):
    sys.path.insert(0, str(ROOT / "third_party/TCO"))
    archive = controls()
    model_seal = read(MODEL_SEAL)
    if model_seal["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("Model inputs do not match external roster")
    for (_, job, original, packet_home, *_), outcome in list(zip(sources(), model_seal["rows"]))[index::count]:
        control = archive[job["id"]]
        pred_file = PRIVATE / "predictions" / (job["id"] + ".npy")
        if outcome["id"] != job["id"] or sha(pred_file) != outcome["seal_sha256"]:
            raise ValueError(f"Changed candidate prediction for {job['id']}")
        target = PUBLIC / "scene_scores" / (job["id"] + ".json")
        if target.exists():
            if read(target)["model_only_sha256"] != sha(MODEL_SEAL):
                raise ValueError("Stale candidate score")
            continue
        reference = replay.load_npz(packet_home / "reference" / (job["slug"] + ".npz"), job["reference_file_sha256"])
        truth, mask = reference["pointclouds"], reference["valid_mask"]
        if (replay.signature(dict(surface=truth, mask=mask)) != job["reference_sha256"] or
                int(mask.sum()) != control["valid_reference_points"]):
            raise ValueError(f"Reference support differs for {job['id']}")
        if control["independent_packed_rescore_max_abs_mm"] is None:
            baseline = ROOT / "reports" / SOURCE / "cases" / original["attempt_path"] / "model/readouts.npz"
            points = replay.load_npz(baseline, original["readouts_sha256"])["canonical_supplied"]
            reproduced = replay.metric(points, truth, mask, 7)
            discrepancy = max(abs(reproduced[key] - control["packed"][key]) for key in ERRORS)
            if discrepancy > .02:
                raise ValueError(f"Packed endpoint replay differed by {discrepancy:.6f} mm for {job['id']}")
            control["independent_packed_rescore_max_abs_mm"] = discrepancy
        result = replay.metric(replay.np.load(pred_file, allow_pickle=False), truth, mask, 7)
        seal(target, dict(outcome, **control, candidate=result, model_only_sha256=sha(MODEL_SEAL)))
        print(job["id"], result, flush=True)


def summarize():
    rows = [read(PUBLIC / "scene_scores" / (job["id"] + ".json")) for _, job, *_ in sources()]
    for row in rows:
        if row["model_only_sha256"] != sha(MODEL_SEAL):
            raise ValueError(f"Stale candidate score {row['id']}")
        for name, left, right in (("candidate_vs_packed", "candidate", "packed"),
                                  ("packed_vs_full", "packed", "full"), ("candidate_vs_full", "candidate", "full")):
            row[name] = ({key: 100 * (row[left][key] / row[right][key] - 1) for key in ERRORS}
                         if row[right] else None)
    summary = {}
    for cohort in ("arkit", "hypersim"):
        sites = [row for row in rows if row["cohort"] == cohort]
        compared = [row for row in sites if row["full"]]
        local = [row for row in compared if row["full_geometry_gpu"] == "RTX 3080"]
        flags = {name: [r["room"] for r in compared if max(r[name].values()) > 5]
                 for name in ("packed_vs_full", "candidate_vs_full")}

        def change(subset, name):
            return {key: mean(r[name][key] for r in subset) for key in ERRORS} if subset else None

        summary[cohort] = dict(sites=len(sites), full_pairs=len(compared), same_device_full_pairs=len(local),
                               candidate_vs_packed=change(sites, "candidate_vs_packed"),
                               packed_vs_full=change(compared, "packed_vs_full"),
                               candidate_vs_full=change(compared, "candidate_vs_full"),
                               candidate_vs_same_device_full=change(local, "candidate_vs_full"),
                               scene_flags_gt_5pct_vs_full=flags,
                               good_packed_scenes_harmed_gt_2pct=[r["room"] for r in compared
                                   if r["room"] not in flags["packed_vs_full"] and max(r["candidate_vs_packed"].values()) > 2])
    seal(PUBLIC / "results.json", dict(rows=rows, summary=summary, protocol_sha256=sha(PROTOCOL),
         model_only_sha256=sha(MODEL_SEAL), median_additional_cpu_seconds=median(r["elapsed_seconds"] for r in rows),
         rental_compute_usd=0))
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "amend", "predict", "score", "summarize"))
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
        return
    frozen = read(PROTOCOL)["pins"]
    code_key = Path(__file__).resolve().relative_to(ROOT).as_posix()
    updated = {**frozen, code_key: sha(__file__)}
    if args.stage == "amend":
        if (PUBLIC / "scene_scores").exists() or updated != pins() or sha(__file__) == frozen[code_key]:
            raise ValueError("A pre-score amendment may change only this scorer")
        seal(AMENDMENT, dict(protocol_sha256=sha(PROTOCOL), model_only_sha256=sha(MODEL_SEAL),
             previous_amendment_sha256=sha(PREVIOUS_AMENDMENT), scorer_sha256=sha(__file__),
             reason="The signed archive independently rescored two of the twelve Packed controls. Replay the same unchanged baseline for the other ten and retain the 0.02 mm check. The previous amendment recovers timeout-only Full10 ledger rows. Both issues were encountered while joining controls before opening references or scoring any candidate."))
        return
    active = frozen
    if AMENDMENT.exists():
        amendment = read(AMENDMENT)
        if (amendment["protocol_sha256"] != sha(PROTOCOL) or amendment["model_only_sha256"] != sha(MODEL_SEAL)
                or amendment["scorer_sha256"] != sha(__file__)
                or amendment["previous_amendment_sha256"] != sha(PREVIOUS_AMENDMENT)):
            raise ValueError("Amendment provenance failed")
        active = updated
    if active != pins():
        raise ValueError("External scoring or candidate inputs changed after freeze")
    if args.stage == "predict":
        predict()
    elif args.stage == "score":
        if not 0 <= args.worker < args.workers:
            parser.error("Worker index must be within worker count")
        score(args.worker, args.workers)
    else:
        summarize()


if __name__ == "__main__":
    main()
