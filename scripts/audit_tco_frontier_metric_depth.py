"""Compare supplied-rig axial depth to reference depth without fitting any transform."""
import argparse
from statistics import mean, median

import numpy as np

from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_depth_storage_stage import REGISTER as STORAGE
from tco_frontier_projection_stage import REGISTER as PROJECTION
from tco_frontier_stage1_gpu import LEDGER, PACKETS, PUBLIC


POLICY = ROOT / "manifests/tco_frontier_metric_depth_check_v1.json"
PRIVATE = ROOT / "reports/tco_frontier_v1"
ERRORS = ("mean_absolute_mm", "mean_absolute_relative")


def camera_depth(points, xy, pose, intrinsics):
    camera = points.astype(np.float64) @ pose[:3, :3].T + pose[:3, 3]
    pixels = camera @ intrinsics.T
    if not np.isfinite(pixels).all() or np.any(pixels[:, 2] == 0):
        raise ValueError("Reprojection undefined or nonfinite on registered support")
    disparity = pixels[:, :2] / pixels[:, 2:] - xy
    return camera[:, 2], float(np.quantile(np.linalg.norm(disparity, axis=1), .95))


def metric(points, reference, mask, poses, intrinsics):
    if (points.shape != reference.shape or points.shape[:-1] != mask.shape
            or mask.dtype != np.bool_ or mask.shape[0] != 5):
        raise ValueError("Different geometry or support")
    differences, factors, views = [], [], []
    for view in range(5):
        y, x = np.nonzero(mask[view])
        if not len(x):
            raise ValueError("Reference view has zero support")
        xy = np.column_stack((x, y))
        args = (xy, poses[view], intrinsics[view])
        pred, model_reproj = camera_depth(points[view, y, x], *args)
        truth, ref_reproj = camera_depth(reference[view, y, x], *args)
        if np.any(truth <= 0):
            raise ValueError("Reference includes nonpositive depth on scored support")
        views.append(dict(valid=len(x), truth_reprojection_p95_px=ref_reproj,
                          pred_reprojection_p95_px=model_reproj, nonpositive_pred=int((pred <= 0).sum())))
        differences.append(pred-truth)
        factors.append(pred/truth)
    if any(v["truth_reprojection_p95_px"] > 1.5 or v["pred_reprojection_p95_px"] > .1 for v in views):
        return dict(valid=False, reason="Reprojection exceeds the registered pixel tolerance", views=views)
    error = np.concatenate(differences)
    factor = np.concatenate(factors)
    return dict(valid=True, samples=len(error), views=views, mean_absolute_mm=float(np.abs(error).mean()) * 1000,
                mean_absolute_relative=float(np.abs(factor-1).mean()), signed_mean_mm=float(error.mean()) * 1000,
                median_depth_ratio=float(np.median(factor)))


def score(job, folder, packets):
    terminal = read(folder / "terminal.json")
    receipt_file = folder / "model/complete.json"
    if (read(folder / "job.json") != job or terminal["status"] != "completed"
            or sha(receipt_file) != terminal["complete_sha256"]):
        raise ValueError("Completed case differs from the locked job")
    receipt = read(receipt_file)
    model = packets / "model" / (job["slug"] + ".npz")
    truth = packets / "reference" / (job["slug"] + ".npz")
    readouts = folder / "model/readouts.npz"
    if (any(receipt.get(k) != val for k, val in job.items()) or receipt["completed_adam_updates"] != job["steps"]
            or sha(readouts) != receipt["readouts_sha256"] or sha(model) != job["input_file_sha256"]
            or sha(truth) != job["reference_file_sha256"]):
        raise ValueError("Prediction, reference or model receipt changed")
    with np.load(model, allow_pickle=False) as m, np.load(truth, allow_pickle=False) as t, np.load(readouts, allow_pickle=False) as p:
        try:
            observation = metric(p["canonical_supplied"], t["pointclouds"], t["valid_mask"], m["extrs"], m["intrs"])
        except ValueError as error:
            observation = dict(valid=False, reason=str(error))
    return dict(id=job["id"], arm=job["arm"], dataset=job["dataset"], room=job["room"], seed=job["seed"],
                input_sha256=job["input_file_sha256"], reference_sha256=job["reference_file_sha256"],
                readouts_sha256=receipt["readouts_sha256"], receipt_sha256=terminal["complete_sha256"], **observation)


def pairs(rows, arm):
    rooms = sorted({(r["dataset"], r["room"]) for r in rows})
    paired = []
    for dataset, room in rooms:
        cases = [r for r in rows if r["dataset"] == dataset and r["room"] == room]
        grouped = {name: {r["seed"]: r for r in cases if r["arm"] == name} for name in ("Full10", arm)}
        lhs, rhs = grouped[arm], grouped["Full10"]
        if not lhs or lhs.keys() != rhs.keys() or not all(r["valid"] for r in [*lhs.values(), *rhs.values()]):
            continue
        for seed in lhs:
            for key in ("input_sha256", "reference_sha256", "samples"):
                if lhs[seed][key] != rhs[seed][key]:
                    raise ValueError("Different geometry support for a paired comparison")
        candidate = {key: median(r[key] for r in lhs.values()) for key in ERRORS}
        control = {key: median(r[key] for r in rhs.values()) for key in ERRORS}
        paired.append(dict(dataset=dataset, room=room, candidate=candidate, control=control,
                           ratios={key: candidate[key]/control[key] for key in ERRORS}))
    summary = {k: mean(p["ratios"][k] for p in paired) for k in ERRORS} if len(paired) == len(rooms) else None
    return dict(registered_rooms=len(rooms), paired=paired, equal_room_ratios=summary)


def pilot():
    rows = []
    for family, plan, arm in (("stage1_gpu", LEDGER, "Full10"), ("projection", PROJECTION, "PackedDirect10"),
                              ("depth_storage", STORAGE, "PackedStorage10")):
        jobs = [j for j in read(plan)["jobs"] if j["arm"] == arm and j["seed"] == 17 and j["profile"] == "clean"]
        if len(jobs) != 5:
            raise ValueError("Expected the five registered seed-17 cases per arm")
        for job in jobs:
            attempts = sorted((PRIVATE / family / "cases" / job["id"]).glob("attempt[0-9][0-9]"))
            rows.append(score(job, attempts[-1], PACKETS))
    comparisons = {arm: pairs(rows, arm) for arm in ("PackedDirect10", "PackedStorage10")}
    result = dict(analysis="exposed_five_room_seed17", policy_sha256=sha(POLICY),
                  worker_sha256=sha(__file__), rows=rows, comparisons=comparisons, rental_compute_usd=0)
    seal(PUBLIC / "metric_depth" / "pilot.json", result)
    for arm, values in comparisons.items():
        print(arm, values["equal_room_ratios"])


def fresh(stage):
    from lock_tco_frontier_confirmation import PREP, committed
    if stage == "fresh-completion":
        from tco_frontier_completion_fresh import PUBLIC as destination, PRIVATE as folder, ROSTER, SEAL, locked
    else:
        from lock_tco_frontier_confirmation import PUBLIC as destination, PRIVATE as folder, ROSTER, locked
        from run_tco_frontier_confirmation import GLOBAL_SEAL as SEAL
    verdict = destination / "fresh_verdict.json"
    committed(verdict, SEAL, ROSTER)
    reg = locked()
    predictions = read(SEAL)
    arm = reg["selected"].split("/")[0]
    if predictions["roster_sha256"] != sha(ROSTER) or read(verdict)["candidate"] != reg["selected"]:
        raise ValueError("Mismatched fresh roster, verdict or predictions")
    cases = {case["id"]: case for case in predictions["cases"]}
    if set(cases) != {j["id"] for j in reg["jobs"]}:
        raise ValueError("Fresh prediction seal does not cover all jobs")
    rows = []
    for job in reg["jobs"]:
        if job["arm"] not in ("Full10", arm):
            continue
        cell = cases[job["id"]]
        attempt = folder / "cases" / cell["path"]
        if sha(attempt / "terminal.json") != cell["attempts"][-1]["terminal_sha256"]:
            raise ValueError("Archived final attempt changed")
        if cell["status"] == "completed":
            row = score(job, attempt, PREP)
            if row["receipt_sha256"] != cell["receipt_sha256"] or row["readouts_sha256"] != cell["readouts_sha256"]:
                raise ValueError("Fresh depth readout differs from the global seal")
        else:
            row = {k: job[k] for k in ("id", "dataset", "room", "arm", "seed")}
            row.update(valid=False, reason=cell["status"])
        rows.append(row)
    by_dataset = {name: pairs([r for r in rows if r["dataset"] == name], arm) for name in sorted({r["dataset"] for r in rows})}
    seal(destination / "metric_depth.json", dict(analysis=stage, policy_sha256=sha(POLICY), worker_sha256=sha(__file__),
         primary_verdict_sha256=sha(verdict), seal_sha256=sha(SEAL), rows=rows, comparisons=by_dataset, rental_compute_usd=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "fresh", "fresh-completion"))
    stage = parser.parse_args().stage
    if stage == "pilot":
        pilot()
    else:
        fresh(stage)
