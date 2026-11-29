"""Score the same Courtyard pixels from both contexts, with one alignment per reconstruction."""
import argparse
from pathlib import Path
import subprocess
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


BASE = ROOT / "results/tco_frontier_v1"
PRIVATE = ROOT / "reports/tco_frontier_v1"
PUBLIC = BASE / "connected_context"
OLD_REGISTER = ROOT / "manifests/tco_frontier_40step_jobs.json"
NEW_REGISTER = ROOT / "manifests/tco_frontier_connected_40step_jobs.json"
SELECTION = ROOT / "manifests/tco_view_bridge_selection_v1.json"
PACKET_RECEIPT = PUBLIC / "packets.json"
OLD_PACKETS = ROOT / "reports/tco_fixed_camera_cache10_v1/archive/packets"
ARMS = ("Full40", "PackedStorage40")
READOUTS = ("supplied", "native", "shared_s0")
ERRORS = ("accuracy_mm", "completeness_mm")


def compare(a, b):
    """Percent change of b relative to a for the two lower-is-better distances."""
    if a is None or b is None:
        return None
    return {k: 100.0 * (b[k] / a[k] - 1) for k in ERRORS}


def per_frame(distances, mask, frame_ids):
    counts = mask.reshape(len(frame_ids), -1).sum(axis=1).astype(int)
    if np.any(counts == 0) or len(distances) != counts.sum() or not np.isfinite(distances).all():
        raise ValueError("Unexpected point support during frame decomposition")
    groups = np.split(distances, np.cumsum(counts)[:-1])
    return {str(frame): 1000 * float(values.mean()) for frame, values in zip(frame_ids, groups)}


def joint_metric(points, surface, mask, frames, seed, decompose):
    """Released Umeyama and Open3D rigid ICP followed by exact directional nearest-neighbour distances."""
    import open3d as o3d
    from run_experiment import umeyama

    if (points.dtype != np.float32 or points.shape != surface.shape or mask.dtype != np.bool_ or
            points.shape[:-1] != mask.shape or len(points) != len(frames) or not np.isfinite(points).all()):
        raise ValueError("Invalid model geometry or reference support")
    scale, rotation, shift = umeyama(points[mask].T, surface[mask].T)
    projected = scale * np.einsum("nhwj,ij->nhwi", points, rotation) + shift.T
    vec = o3d.utility.Vector3dVector
    gt = o3d.geometry.PointCloud(vec(surface[mask]))
    pred = o3d.geometry.PointCloud(vec(projected[mask]))
    if hasattr(o3d.utility, "random"):
        o3d.utility.random.seed(seed)
    registration = o3d.pipelines.registration
    icp = registration.registration_icp(pred, gt, .1, np.eye(4), registration.TransformationEstimationPointToPoint())
    pred.transform(icp.transformation)
    distances = {"accuracy_mm": np.asarray(pred.compute_point_cloud_distance(gt)),
                 "completeness_mm": np.asarray(gt.compute_point_cloud_distance(pred))}
    result = dict(frames=frames, valid_pixels=int(mask.sum()), emitted_pixels=int(mask.size),
                  protocol="upstream paired Umeyama, Open3D point-to-point ICP at 0.1 m, bidirectional nearest surface",
                  similarity_scale=float(scale))
    counts = mask.reshape(len(frames), -1).sum(axis=1)
    if any(len(a) != counts.sum() or not np.isfinite(a).all() for a in distances.values()):
        raise ValueError("Nearest-neighbour query changed support")
    result.update({k: 1000 * float(a.mean()) for k, a in distances.items()})
    if decompose:
        pieces = {k: per_frame(v, mask, frames) for k, v in distances.items()}
        result["per_frame_against_common_union"] = {
            str(i): dict(valid_pixels=int(n), **{k: v[str(i)] for k, v in pieces.items()}) for i, n in zip(frames, counts)}
    return result


def validate_common(original, connected, selection):
    for key in ("images", "intrs", "extrs", "pointclouds", "valid_mask"):
        a = original[key][selection["original_shared_indices"]]
        b = connected[key][selection["shared_indices"]]
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes("C") != b.tobytes("C"):
            raise ValueError("Shared source or evaluation data differ: " + key)


def outcome(job, ctx, registration, snapshot_rows):
    folder = PRIVATE / ("forty_step" if ctx == "original" else "connected_context") / "cases" / job["id"] / "attempt01"
    start_path, terminal_path = folder / "start.json", folder / "terminal.json"
    if not terminal_path.exists():
        raise ValueError("Pending registered case: " + job["id"])
    start, terminal = read(start_path), read(terminal_path)
    limit = 3600 if ctx == "original" and job["seed"] == 17 else 600
    if (read(folder / "job.json") != job or terminal["attempt"] != 1 or terminal["id"] != job["id"]
            or start["id"] != job["id"] or not terminal["stopped"] or start["timeout_seconds"] != limit
            or start["worker_sha256"] != job["model_worker_sha256"] or start["registration_sha256"] != sha(registration)
            or start["image"] != IMAGE or not start["device"].startswith("NVIDIA GeForce RTX 3080,")
            or terminal["rental_compute_usd"] != 0 or start["rental_compute_usd"] != 0):
        raise ValueError("Invalid case start, limits or terminal identity for " + job["id"])
    if terminal["status"] not in ("completed","timeout","oom","error","failed","interrupted"):
        raise ValueError("Unrecognized terminal status")
    rec = dict(job=job, context=ctx, status=terminal["status"], watchdog_seconds=limit,
               start_sha256=sha(start_path), terminal_sha256=sha(terminal_path),
               occupied_wall_seconds=terminal["wall_seconds"], delivered_within_600s=(
                   terminal["status"]=="completed" and terminal["wall_seconds"]<=600), snapshot_checks={})
    if rec["status"] == "completed":
        receipt_path = folder / "model/complete.json"
        receipt = read(receipt_path)
        if (sha(receipt_path) != terminal["complete_sha256"] or receipt["completed_adam_updates"] != 40
                or receipt["active_counts"] != [384] * 40 or receipt["camera_head_calls"] != 42
                or receipt["cap_mib"] != 8960 or len(receipt["view_permutations"]) != 40
                or any(sorted(p) != list(range(5)) for p in receipt["view_permutations"])
                or receipt["runtime"] != read(registration)["runtime"]["worker_runtime"]):
            raise ValueError("Completed model differs from registered 40-update runtime")
        rec["receipt_sha256"] = terminal["complete_sha256"]
        if job["arm"]=="PackedStorage40":
            tape=receipt["depth_storage_tapes"]
            if (len(tape)!=40 or any(v["path"] not in ("compressed","zero","dense_fallback") or
                         (v["path"]=="compressed" and v["actual"]!=[v["forecast"]]) for v in tape)):
                raise ValueError("Packed storage audit missing")
    if ctx == "original":
        rows = [v for v in snapshot_rows if v["id"] == job["id"]]
        if (not rows or any(v["status"] != rec["status"] or v["attempts"][-1]["terminal_sha256"] != rec["terminal_sha256"] or
                            v.get("model_receipt_sha256") != rec.get("receipt_sha256") for v in rows)):
            raise ValueError("Private original and immutable public release disagree")
        if rec["status"] == "completed":
            rec["snapshot_checks"] = {v["readout"]: {k: v[k] for k in ERRORS} for v in rows}
            if set(rec["snapshot_checks"]) != set(READOUTS):
                raise ValueError("Incomplete signed original endpoint inventory")
    return rec


def plan(seed):
    import run_tco_frontier_connected_40step as connector
    from run_tco_two_track_a_local import committed

    committed(SELECTION, OLD_REGISTER, NEW_REGISTER, PACKET_RECEIPT, Path(__file__))
    new = connector.verify()
    design = read(SELECTION)
    old_jobs = {j["id"]: j for j in read(OLD_REGISTER)["jobs"]}
    new_jobs = [j for j in new["jobs"] if j["seed"] == seed]
    ids = {j["original_context_id"] for j in new_jobs}
    if len(ids) != 2 or {j["arm"] for j in new_jobs} != set(ARMS):
        raise ValueError("Missing matched arms")
    for result in sorted((BASE / "forty_step").glob("pairs_[0-9][0-9].json")):
        orig = read(result)
        if ids.issubset({v["id"] for v in orig["rows"]}):
            committed(result)
            if orig["registration_sha256"] != sha(OLD_REGISTER):
                raise ValueError("Original score source changed")
            break
    else:
        raise ValueError("Both original terminal outcomes must have an immutable scored release")
    tasks = []
    for j in new_jobs:
        tasks.append(outcome(old_jobs[j["original_context_id"]], "original", OLD_REGISTER, orig["rows"]))
        tasks.append(outcome(j, "connected", NEW_REGISTER, []))
    return dict(selection=design, selection_sha256=sha(SELECTION), packet_roster_sha256=sha(PACKET_RECEIPT),
                new_register_sha256=sha(NEW_REGISTER), original_register_sha256=sha(OLD_REGISTER),
                original_score_source=result.relative_to(ROOT).as_posix(), original_score_source_sha256=sha(result),
                scorer_sha256=sha(__file__), common_scorer_sha256=sha(ROOT / "scripts/score_tco_fixed_camera.py"),
                source_merger_sha256=sha(ROOT / "scripts/run_experiment.py"), image=IMAGE, tasks=tasks, seed=seed)


def score_inside():
    import torch
    import score_tco_fixed_camera as upstream

    if torch.cuda.is_available():
        raise RuntimeError("CPU-only scorer required")
    p = read("/plan.json")
    selection = p["selection"]
    decoded = {}
    for ctx, slug in (("original","courtyard"), ("connected","courtyard_bridge")):
        sources = {}
        j = next(a["job"] for a in p["tasks"] if a["context"] == ctx)
        for side, field in (("model","input_file_sha256"),("reference","reference_file_sha256")):
            source = Path("/") / ctx / "packets" / side / (slug + ".npz")
            if sha(source) != j[field]:
                raise ValueError("A source packet changed")
            with np.load(source, allow_pickle=False) as arrays:
                sources.update(dict(arrays))
        decoded[ctx] = sources
    validate_common(decoded["original"], decoded["connected"], selection)
    del decoded
    for t in p["tasks"]:
        ctx, j = t["context"], t["job"]
        path = Path("/scores") / (j["id"] + ".json")
        identity = dict(job_id=j["id"], status=t["status"], terminal_sha256=t["terminal_sha256"],
                        receipt_sha256=t.get("receipt_sha256"), selection_sha256=p["selection_sha256"],
                        scorer_sha256=p["scorer_sha256"])
        if path.is_file():
            if read(path)["identity"] != identity:
                raise ValueError("Existing score provenance differs")
            continue
        rows = []
        if t["status"] == "completed":
            indices = selection["original_shared_indices" if ctx == "original" else "shared_indices"]
            def dual_metric(points, images, surface, mask, seed):
                return dict(common_three=joint_metric(points[indices], surface[indices], mask[indices], selection["shared_frames"], seed, True),
                            full_five=joint_metric(points, surface, mask, j["frames"], seed, False))
            def routed_path(q):
                return {"/cases":Path("/")/ctx/"cases", "/prepared":Path("/")/ctx/"packets"}.get(q,Path(q))
            task = dict(job=j, path=j["id"]+"/attempt01", receipt_sha256=t["receipt_sha256"])
            with patch.multiple(upstream, Path=routed_path, metric=dual_metric):
                raw = upstream.score(task)
            if {v["readout"] for v in raw} != set(READOUTS):
                raise ValueError("Different readout inventory across the two windows")
            for v in raw:
                chosen = {k:v[k] for k in ("readout","common_three","full_five","scene_seconds","cold_seconds",
                         "peak_allocated_bytes","peak_reserved_bytes","model_receipt_sha256","predictions_sha256",
                         "readouts_sha256","view_permutations") if k in v}
                if ctx == "original":
                    discrepancy = max(abs(v["full_five"][k]-t["snapshot_checks"][v["readout"]][k]) for k in ERRORS)
                    if discrepancy > 1e-4:
                        raise ValueError("Original five-view positive control misses signed result")
                    chosen["original_full_five_max_abs_discrepancy_mm"] = discrepancy
                rows.append(chosen)
        seal(path, dict(identity=identity, rows=rows))


def summarize(p, scores):
    out, comparisons = {}, {}
    for t in p["tasks"]:
        j, ctx = t["job"], t["context"]
        evidence = scores[j["id"]]
        if evidence["identity"] != dict(job_id=j["id"], status=t["status"], terminal_sha256=t["terminal_sha256"],
                receipt_sha256=t.get("receipt_sha256"),selection_sha256=p["selection_sha256"],scorer_sha256=p["scorer_sha256"]):
            raise ValueError("Score and input plan diverged")
        records = evidence["rows"]
        if (t["status"] == "completed") != bool(records):
            raise ValueError("Missing successful readout or invented timeout geometry")
        out.setdefault(j["arm"], {})[ctx] = dict(id=j["id"], **{k:v for k,v in t.items()
              if k not in ("job","context","snapshot_checks")}, readouts={r["readout"]:dict(r) for r in records})
    for arm, contexts in out.items():
        original, connected = contexts["original"]["readouts"], contexts["connected"]["readouts"]
        comparisons[arm] = {}
        for key in READOUTS:
            if key not in original or key not in connected:
                comparisons[arm][key] = None
                continue
            a,b = original[key],connected[key]
            if a["view_permutations"] != b["view_permutations"]:
                raise ValueError("Source-index permutations differ across matched windows")
            comparisons[arm][key] = dict(source_permutations_equal=True,
                    common_three_change_percent=compare(a["common_three"],b["common_three"]),
                    full_five_change_percent=compare(a["full_five"],b["full_five"]))
    same_window = {}
    for ctx in ("original","connected"):
        same_window[ctx] = {}
        for key in READOUTS:
            a,b = (out[arm][ctx]["readouts"].get(key) for arm in ARMS)
            endpoint = None
            if a and b:
                if a["view_permutations"] != b["view_permutations"]:
                    raise ValueError("Source-index permutations differ across matched model arms")
                endpoint={}
                for scope in ("common_three","full_five"):
                    change=compare(a[scope], b[scope])
                    endpoint[scope] = dict(change_percent=change,both_within_five_percent=all(b[scope][k]<=1.05*a[scope][k] for k in ERRORS))
                if "scene_seconds" in a and "scene_seconds" in b:
                    endpoint.update(speedup=a["scene_seconds"]/b["scene_seconds"],
                                    live_memory_saving_percent=100*(1-b["peak_allocated_bytes"]/a["peak_allocated_bytes"]))
            same_window[ctx][key]=endpoint
    for ctxs in out.values():
        for v in ctxs.values():
            for r in v["readouts"].values():
                del r["view_permutations"]
    return dict(seed=p["seed"], shared_frame_ids=p["selection"]["shared_frames"], results=out,
            connected_versus_original=comparisons,packed_versus_standard=same_window,
            coverage={arm:sum(bool(x["readouts"]) for x in ctx.values()) for arm,ctx in out.items()},
            sources={k:v for k,v in p.items() if k not in ("tasks","seed","selection")},
            interpretation=p["selection"]["endpoint"]["claim_limit"], stage="single-site context diagnostic",rental_compute_usd=0)


def release(seed):
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import docker_base, mount
    from tco_frontier_depth_storage_clean import quiescent

    p=plan(seed)
    area=PRIVATE/"connected_context/shared_evaluation"
    working=area/"scores"
    working.mkdir(parents=True, exist_ok=True)
    plan_file=area/f"plan_{seed}.json"
    seal(plan_file,p)
    with host_lock():
        if any(not (working/(t["job"]["id"]+".json")).is_file() for t in p["tasks"]):
            quiescent()
            name="tco-frontier-context-score-"+uuid4().hex[:10]
            cmd=docker_base(name)
            cmd[cmd.index("create")]="run"
            cmd.insert(cmd.index("run")+1,"--rm")
            cmd[cmd.index("--label")+1]="tco.study=connected_context_score"
            cmd+=mount(plan_file,"/plan.json")+mount(working,"/scores",True)
            for ctx,area_name,packets in (("original","forty_step",OLD_PACKETS),
                                         ("connected","connected_context",PRIVATE/"connected_context/packets")):
                cmd+=mount(PRIVATE/area_name/"cases",f"/{ctx}/cases")+mount(packets,f"/{ctx}/packets")
            cmd+=[IMAGE,"python","-B","-u","scripts/score_tco_view_bridge_context.py","inside"]
            try:
                subprocess.run(cmd,check=True,timeout=3600)
            finally:
                subprocess.run(DOCKER+["rm","-f",name],capture_output=True,timeout=30)
        files={t["job"]["id"]:working/(t["job"]["id"]+".json") for t in p["tasks"]}
        report=summarize(p,{k:read(v) for k,v in files.items()})
        report["score_receipt_sha256"]={k:sha(v) for k,v in files.items()}
        seal(PUBLIC/f"shared_seed_{seed}.json",report)
        releases={s:PUBLIC/f"shared_seed_{s}.json" for s in (17,117)}
        if all(v.exists() for v in releases.values()):
            sources=[read(path)["sources"] for path in releases.values()]
            pin_fields=("selection_sha256","packet_roster_sha256","new_register_sha256","original_register_sha256",
                        "scorer_sha256","common_scorer_sha256","source_merger_sha256","image")
            if any(sources[0][k]!=sources[1][k] for k in pin_fields):
                raise ValueError("The two seed releases used different inputs or evaluator implementations")
            final={}
            for arm in ARMS:
                cases={s:read(path)["connected_versus_original"][arm]["supplied"] for s,path in releases.items()}
                each={s:(all(v<0 for v in c["common_three_change_percent"].values()) if c else None) for s,c in cases.items()}
                final[arm]=dict(supplied_common_both_lower_by_seed={str(k):v for k,v in each.items()},
                                matched_seeds=sum(v is not None for v in each.values()),
                                context_benefit_in_both_seeds=all(v is True for v in each.values()) if None not in each.values() else None)
            seal(PUBLIC/"shared_both_seeds.json",dict(results=final,seed_release_sha256={str(s):sha(v) for s,v in releases.items()},
                 interpretation=p["selection"]["endpoint"]["claim_limit"], rental_compute_usd=0))
    print("Sealed",PUBLIC/f"shared_seed_{seed}.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("release","inside","status"))
    parser.add_argument("--seed",type=int,choices=(17,117))
    arg=parser.parse_args()
    if arg.action=="inside":
        score_inside()
    elif arg.seed is None:
        parser.error("Choose --seed 17 or --seed 117")
    elif arg.action=="status":
        print("All four terminal opportunities validated",len(plan(arg.seed)["tasks"]))
    else:
        release(arg.seed)
