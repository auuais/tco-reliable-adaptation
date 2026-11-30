"""Describe the signed fresh outliers and replay a bounded crossed readout diagnostic."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from statistics import median
import subprocess

from report_tco_ten_fresh_fixed import CANDIDATE, CONTROL, ENDPOINTS, ERRORS, OUTLIER_RULES, PUBLIC, REGISTER, STUDY
from report_tco_fixed_camera_cache import require, room_key
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


PRIVATE = ROOT / "reports" / STUDY
SOURCE = Path("E:/ResearchData/TCO/preparation/tco_frontier_v1")
ARMS = (CONTROL, CANDIDATE)
WALL = 300
GEOMETRY = ROOT / "results/tco_frontier_v1"
DIAGNOSTICS = PUBLIC / "outlier_diagnostics.json"


def choose_blocks(report, signed):
    selected = {}
    for cohort, result in report["cohorts"].items():
        for field in ERRORS:
            for endpoint in ENDPOINTS:
                flags = [f for f in result["outliers"] if (f["field"], f["endpoint"]) == (field, endpoint)]
                if not flags:
                    continue
                sites = [f for f in flags if f["seed"] is None]
                rooms = result["scores"][endpoint]["observed_seeds"]
                if sites:
                    worst = min(sites, key=lambda f: (-f["ratio"], f["room"]))["room"]
                    candidates = [(worst, seed) for seed in rooms[worst]]
                else:
                    candidates = [(f["room"], f["seed"]) for f in flags]
                require(candidates, "Flagged site lacks matched endpoint")

                def rank(pair):
                    room, seed = pair
                    control, candidate = (signed[(room, seed, arm, endpoint)][field] for arm in ARMS)
                    return (-candidate / control, room, seed)

                room, seed = min(candidates, key=rank)
                key = (cohort, room, seed)
                selected.setdefault(key, []).append(dict(field=field, endpoint=endpoint, ratio=-rank((room, seed))[0],
                                                        observed_site_seeds=len(rooms[room])))
                break
    require(len(selected) <= 4, "Crossed scoring cap exceeded")
    return selected


def looks_like_loss(line):
    return re.fullmatch(r"\s*\d+\s*(?:\|\s*[+-]?(?:\d+\.?\d*|\.\d+)\s*){7}", line) is not None


def failure_hardware(case, folder):
    attempt, = case["attempts"]
    for name in ("start", "terminal"):
        require(sha(folder / (name + ".json")) == attempt[name + "_sha256"], "Unsealed failure metadata")
    start = read(folder / "start.json")
    log = folder / "stdout.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    return dict(status=case["status"], occupied_seconds=case["occupied"]["occupied_seconds"],
                start_device=start["device"], printed_update_lines=sum(looks_like_loss(l) for l in text.splitlines()),
                oom_marker="CUDA out of memory" in text or "torch.OutOfMemoryError" in text,
                backward_stack_marker="_engine_run_backward" in text, stdout_sha256=sha(log) if log.is_file() else None)


def frame_audit(reg):
    out = {}
    for cohort, specs in reg["rooms"].items():
        if cohort == "arkit":
            file, list_key, frame_key, count_key = "fresh_arkit_geometry_audit.json", "all_frames", "timestamp_ms", "valid_pixels"
        else:
            file, list_key, frame_key, count_key = "fresh_hypersim_geometry_audit.json", "frames", "frame", "valid_mask_points"
        by_room = {r["room"]: r[list_key] for r in read(GEOMETRY / file)["rooms"]}
        for room in specs:
            frames = by_room[room["room"]]
            require(room["frames"] == [f[frame_key] for f in frames], "Geometry audit frame order differs")
            out[room_key(room)] = [f[count_key] for f in frames]
    return out


def stage_evidence(reg, predictions, scores):
    cases = {r["id"]: r for r in predictions["cases"]}
    signed = {(room_key(r), r["seed"], r["arm"], r["readout"]): r for r in scores["rows"] if r["status"] == "completed"}
    support, totals, unavailable, by_site = frame_audit(reg), {}, {}, defaultdict(dict)
    for j in reg["jobs"]:
        case = cases[j["id"]]
        folder = PRIVATE / "cases" / case["path"]
        site, seed, arm = room_key(j), j["seed"], j["arm"]
        view = by_site[site].setdefault(str(seed), {})
        if case["status"] != "completed":
            view[arm] = dict(status=case["status"], id=j["id"])
            unavailable[j["id"]] = failure_hardware(case, folder)
            continue
        receipt = folder / "model/complete.json"
        require(sha(receipt) == case["receipt_sha256"], "Changed sealed model receipt")
        raw = read(receipt)
        for endpoint in ENDPOINTS:
            row = signed[site, seed, arm, endpoint]
            require(sum(support[site]) == row["valid_points"], "Published view support differs from scores")
            totals[site] = row["valid_points"]
        view[arm] = dict(id=j["id"], status=case["status"],
                         final_scale=raw["final_predicted_scale"], initial_scale=raw["initial_scale"],
                         scores={ep: {k: signed[site, seed, arm, ep][k] for k in ERRORS} for ep in ENDPOINTS})
    return signed, {k: dict(valid_points_by_frame=support[k], scored_valid_points=totals.get(k), seeds=v) for k, v in by_site.items()}, unavailable


def worker():
    import numpy as np
    import torch
    from run_tco_fixed_camera import cloud, homogeneous
    from run_tco_frozen_prefix import signature
    from score_tco_frontier_confirmation_independent import independent_metric

    require(not torch.cuda.is_available(), "Readout scoring is CPU only")
    torch.set_num_threads(3)
    plan = read("/plan.json")
    job = plan["job"]
    require(sha("/model.npz") == job["input_file_sha256"] and sha("/reference.npz") == job["reference_file_sha256"],
            "Fresh packet hashes differ from registration")
    with np.load("/model.npz", allow_pickle=False) as image, np.load("/reference.npz", allow_pickle=False) as ref:
        images, extr, intr = (image[k] for k in ("images", "extrs", "intrs"))
        surface, mask = ref["pointclouds"], ref["valid_mask"]
    require(signature(dict(rgb=images, poses=extr, intrinsics=intr)) == job["input_sha256"] and
            signature(dict(surface=surface, mask=mask)) == job["reference_sha256"], "Decoded packet identities differ")
    counts = mask.reshape(5, -1).sum(axis=1).tolist()
    require(counts == plan["valid_points_by_frame"], "Independent support differs")
    w2c = homogeneous(torch.from_numpy(extr)[None].float())
    K = torch.from_numpy(intr)[None].float()
    scales, depths, crosses = {}, {}, {}
    for arm, source in plan["sources"].items():
        folder = Path("/saved") / arm
        files = {name: folder / filename for name, filename in (("receipt_sha256", "complete.json"),
                                                               ("predictions_sha256", "prediction.npz"), ("readouts_sha256", "readouts.npz"))}
        require(all(sha(path) == source[name] for name, path in files.items()), "Changed sealed source bytes")
        receipt = read(files["receipt_sha256"])
        scales[arm] = receipt["final_predicted_scale"]["scale"]
        with np.load(files["predictions_sha256"], allow_pickle=False) as packet:
            depths[arm] = packet["depth"]
        recreated = cloud(torch.from_numpy(depths[arm]).float() * scales[arm], w2c, K)
        with np.load(files["readouts_sha256"], allow_pickle=False) as packet:
            np.testing.assert_allclose(recreated, packet["canonical_supplied"], rtol=1e-5, atol=2e-5)
        measured = independent_metric(recreated, images, surface, mask, job["seed"])
        delta = max(abs(measured[k] - source["supplied"][k]) for k in ERRORS)
        require(delta <= .02, "Ordinary supplied distances did not reproduce within 0.02 mm")
        crosses[arm] = {arm: {**{k: measured[k] for k in ERRORS}, "original_diff_mm": delta}}
    for owner, donor in (ARMS, ARMS[::-1]):
        points = cloud(torch.from_numpy(depths[owner]).float() * scales[donor], w2c, K)
        measured = independent_metric(points, images, surface, mask, job["seed"])
        crosses[owner][donor] = {k: measured[k] for k in ERRORS}
    left, right = (depths[arm].reshape(mask.shape) for arm in ARMS)
    per_view = []
    for i in range(5):
        keep = mask[i] & (left[i] > 0) & (right[i] > 0)
        require(keep.any(), "No positive depths on reference support")
        ratio = right[i][keep] / left[i][keep]
        per_view.append(dict(frame=job["frames"][i], valid_points=counts[i], positive_pair_points=int(keep.sum()),
                             packed_to_full_depth_ratio=np.quantile(ratio, [.1, .5, .9]).tolist()))
    seal(Path("/out") / (plan["key"] + ".json"), dict(plan_sha256=sha("/plan.json"), final_scales=scales,
         crossed_scores_mm=crosses, per_view=per_view, evaluator="Independent Open3D both directions at registered alignment"))


def replay(plan, cases):
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import mount
    from run_tco_frontier_confirmation import observe_quiet

    lookup = PRIVATE / "diagnostics"
    file = lookup / "plans" / (plan["key"] + ".json")
    output = lookup / "crossed"
    output.mkdir(parents=True, exist_ok=True)
    seal(file, plan)
    result = output / file.name
    if result.is_file():
        require(read(result)["plan_sha256"] == sha(file), "Stale crossed output")
        return read(result)
    job = plan["job"]
    name = "tco-ten-fresh-diagnostic-" + plan["key"].replace("_", "-")
    cmd = DOCKER + ["run", "--rm", "--name", name, "--network", "none", "--pull", "never", "--cpus", "3",
                    "--memory", "8g", "-e", "CUDA_VISIBLE_DEVICES=", "-e", "OMP_NUM_THREADS=3", "-e", "MKL_NUM_THREADS=1",
                    "-e", "OPENBLAS_NUM_THREADS=1", "-w", "/workspace"]
    for folder in ("scripts", "third_party/TCO", "configs"):
        cmd += mount(ROOT / folder, "/workspace/" + folder)
    for arm, source in plan["sources"].items():
        for filename in ("complete.json", "prediction.npz", "readouts.npz"):
            path = PRIVATE / "cases" / cases[source["id"]]["path"] / "model" / filename
            cmd += mount(path, f"/saved/{arm}/{filename}")
    for kind in ("model", "reference"):
        cmd += mount(SOURCE / kind / (job["slug"] + ".npz"), f"/{kind}.npz")
    cmd += mount(file, "/plan.json") + mount(output, "/out", True)
    with host_lock():
        observe_quiet()
        try:
            subprocess.run(cmd + [IMAGE, "python", "-B", "scripts/diagnose_tco_ten_fresh.py", "--worker"],
                           cwd=ROOT, timeout=WALL, check=True)
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], capture_output=True, timeout=20)
    return read(result)


def main():
    from run_tco_two_track_a_local import committed
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    prediction, score = (PUBLIC / f for f in ("sealed_model_predictions.json", "fresh_rows.json"))
    verdict = PUBLIC / "fresh_verdict.json"
    committed(REGISTER, OUTLIER_RULES, prediction, score, verdict, Path(__file__))
    reg, predictions, scores, report = map(read, (REGISTER, prediction, score, verdict))
    require(report["predictions_sha256"] == scores["predictions_sha256"] == sha(prediction) and
            report["row_sha256"] == sha(score) and report["roster_sha256"] == sha(REGISTER) and
            report["outlier_rules_sha256"] == sha(OUTLIER_RULES) and predictions["registered"] == len(predictions["cases"]) == 72,
            "Diagnostic requires complete committed global seal and bound scores")
    signed, sites, hardware = stage_evidence(reg, predictions, scores)
    selection = choose_blocks(report, signed)
    cases = {r["id"]: r for r in predictions["cases"]}
    jobs = {j["id"]: j for j in reg["jobs"]}
    results = []
    for (cohort, room, seed), reason in selection.items():
        sources = {}
        for arm in ARMS:
            row = signed[room, seed, arm, "supplied"]
            ident = row["id"]
            sources[arm] = dict({k: cases[ident][k] for k in ("id", "receipt_sha256", "predictions_sha256", "readouts_sha256")},
                                **{ep: {k: signed[room, seed, arm, ep][k] for k in ERRORS} for ep in ENDPOINTS})
        j = jobs[sources[CONTROL]["id"]]
        plan = dict(key=f'{j["slug"].lower()}_{seed}', job=j, sources=sources, reason=reason,
                    valid_points_by_frame=sites[room]["valid_points_by_frame"], predictions_sha256=sha(prediction))
        try:
            res = replay(plan, cases)
            results.append(dict(cohort=cohort, room=room, seed=seed, sources=sources, selection=reason, result=res))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            results.append(dict(cohort=cohort, room=room, seed=seed, sources=sources, selection=reason,
                                status="cpu_wall_limit" if isinstance(exc, subprocess.TimeoutExpired) else "score_check_failed"))
    seal(DIAGNOSTICS, dict(study=STUDY, roster_sha256=sha(REGISTER), predictions_sha256=sha(prediction),
                           scored_rows_sha256=sha(score), verdict_sha256=sha(verdict), post_hoc=True,
                           sites=sites, hardware=hardware, crossed_blocks=results, rental_compute_usd=0))
    print(f"Published {len(sites)} site ledgers and {len(results)} selected diagnostics")


if __name__ == "__main__":
    main()
