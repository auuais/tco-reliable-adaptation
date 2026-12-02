"""Release, score, audit and report the prospective adaptive step-eight study."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import isfinite
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import subprocess
from uuid import uuid4

from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


STUDY = "tco_step8_adaptive_v1"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = ROOT / "reports" / STUDY
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
RELEASE = PUBLIC / "launch_rows.json"
SEEDS = (7, 77)
ERRORS = ("accuracy_mm", "completeness_mm")
RESOURCE_FIELDS = ("scene_seconds", "cold_seconds", "occupied_seconds", "peak_allocated", "peak_reserved")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def score_task(task):
    import numpy as np
    import open3d as o3d
    from scipy.spatial import cKDTree
    import torch
    from run_experiment import umeyama
    from run_tco_frozen_prefix import signature

    require(not torch.cuda.is_available(), "Scoring container has CUDA access")
    room, job = task["room"], task["job"]
    source = Path("/cases") / task["path"]
    receipt = read(source / "complete.json")
    require(sha(source / "complete.json") == task["receipt_sha256"], "Receipt differs from its sealed hash")
    for field in ("id", "slug", "seed", "input_sha256", "reference_sha256"):
        require(receipt[field] == job[field], f"Receipt registration mismatch in {field}")
    require(receipt["completed_adam_updates"] == task["updates"], "Wrong model checkpoint depth")
    model = Path("/packets/model") / f"{room['slug']}.npz"
    reference = Path("/packets/reference") / model.name
    require(sha(model) == room["input_file_sha256"] and sha(reference) == room["reference_file_sha256"],
            "Registered packet bytes changed")
    with np.load(model, allow_pickle=False) as data, np.load(reference, allow_pickle=False) as truth:
        inputs = dict(rgb=data["images"], poses=data["extrs"], intrinsics=data["intrs"])
        surface, mask = truth["pointclouds"], truth["valid_mask"]
    require(signature(inputs) == room["input_sha256"] and
            signature(dict(surface=surface, mask=mask)) == room["reference_sha256"], "Decoded packet changed")
    require(mask.dtype == np.bool_ and mask.shape == surface.shape[:-1] and
            mask.reshape(5, -1).any(axis=1).all() and np.isfinite(surface[mask]).all(), "Invalid reference support")
    require(sha(source / "readouts.npz") == receipt["readouts_sha256"], "Native readout file changed")
    prediction = source / "prediction.npz"
    require(sha(prediction) == receipt["predictions_sha256"], "Native prediction file changed")
    with np.load(prediction, allow_pickle=False) as arrays:
        require(signature(dict(arrays)) == receipt["output_sha256"], "Decoded prediction changed")
        points = arrays["canonical"]
    require(points.dtype == np.float32 and points.shape == surface.shape and np.isfinite(points).all(),
            "Invalid registered FP32 point map")
    scale, rotation, translation = umeyama(points[mask].T, surface[mask].T)
    projected = scale * np.einsum("nhwj,ij->nhwi", points, rotation) + translation.T
    pred = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(projected[mask]))
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(surface[mask]))
    o3d.utility.random.seed(job["seed"])
    registration = o3d.pipelines.registration
    icp = registration.registration_icp(pred, target, 0.1, np.eye(4),
                                        registration.TransformationEstimationPointToPoint())
    pred.transform(icp.transformation)
    xyz, gt = np.asarray(pred.points), np.asarray(target.points)
    primary = np.array([cKDTree(gt).query(xyz)[0].mean(), cKDTree(xyz).query(gt)[0].mean()]) * 1000
    audit = np.array([np.asarray(pred.compute_point_cloud_distance(target)).mean(),
                      np.asarray(target.compute_point_cloud_distance(pred)).mean()]) * 1000
    require(np.isfinite(primary).all() and (primary > 0).all(), "Invalid directed error")
    require(np.max(np.abs(primary - audit)) <= 1e-5, "Independent distances disagree")
    result = dict(**dict(zip(ERRORS, primary.tolist())), independent=dict(zip(ERRORS, audit.tolist())),
                  valid_points=int(mask.sum()), total_predictions=mask.size, similarity_scale=float(scale),
                  icp_transformation=icp.transformation.tolist(), receipt_sha256=task["receipt_sha256"],
                  predictions_sha256=receipt["predictions_sha256"], reference_sha256=room["reference_sha256"])
    seal(Path("/scores") / f"{job['id']}.json", result)
    print(job["id"], primary.tolist(), flush=True)


def score_inside():
    tasks = read("/plan.json")["tasks"]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        for future in [pool.submit(score_task, task) for task in tasks]:
            future.result()


def launch_scores(tasks, roster):
    from run_profiled_d0_local import DOCKER
    from run_tco_final_ln_local import docker_base, mount

    destination = PRIVATE / "scores"
    destination.mkdir(parents=True, exist_ok=True)
    pending = [task for task in tasks if not (destination / f"{task['job']['id']}.json").exists()]
    if not pending:
        return
    name = "tco-adaptive-score-" + uuid4().hex[:10]
    logs = PRIVATE / "scoring" / name
    plan = logs / "plan.json"
    seal(plan, dict(tasks=pending))
    cmd = docker_base(name)
    cmd[cmd.index("--label") + 1] = f"tco.study={STUDY}"
    cmd[cmd.index("--cpus") + 1] = "6"
    for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        cmd[cmd.index(f"{env}=3")] = f"{env}=2"
    cmd[cmd.index("create")] = "run"
    cmd.insert(cmd.index("run") + 1, "--rm")
    cmd += mount(plan, "/plan.json") + mount(Path(roster["packet_root"]), "/packets")
    cmd += mount(PRIVATE / "cases", "/cases") + mount(destination, "/scores", True)
    cmd += [IMAGE, "python", "-B", "-u", "scripts/report_tco_step8_adaptive.py", "--inside"]
    with (logs / "stdout.log").open("wb") as log:
        try:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180 + 160 * len(pending))
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], capture_output=True, timeout=30)


def paired(control, candidate):
    return dict(control=control, candidate=candidate, mm=candidate - control,
                percent=100 * (candidate / control - 1))


def group_pairs(pairs, sites):
    grouped = {site: {seed: pairs[(site, seed)] for seed in SEEDS if (site, seed) in pairs} for site in sites}
    averaged = {
        site: {field: mean(v[field] for v in values.values()) for field in ("control", "candidate", "mm", "percent")}
        for site, values in grouped.items() if len(values) == len(SEEDS)
    }
    for site, values in averaged.items():
        values["seed_percent_spread"] = max(v["percent"] for v in grouped[site].values()) - min(
            v["percent"] for v in grouped[site].values())
    combined = None
    if len(averaged) == len(sites):
        combined = {field: mean(v[field] for v in averaged.values()) for field in ("control", "candidate", "mm", "percent")}
        if len(sites) > 1:
            means = [mean(v["percent"] for site, v in averaged.items() if site != omitted) for omitted in sites]
            combined["leave_one_site_out_percent"] = [min(means), max(means)]
    return dict(sites=averaged, planned_sites=len(sites), observed_pairs=sum(map(len, grouped.values())),
                planned_pairs=len(SEEDS) * len(sites), exceptions=[k for k, v in averaged.items() if v["percent"] > 5],
                mean=combined)


def exact_interval(count, total):
    if not total:
        return None
    from scipy.stats import beta
    return [float(beta.ppf(0.025, count, total - count + 1)) if count else 0,
            float(beta.ppf(0.975, count + 1, total - count)) if count < total else 1]


def collect(release, registry, rooms):
    rows = release["rows"]
    jobs = {job["id"]: job for job in registry["jobs"]}
    require(len(jobs) == len(rows) == 30 and set(jobs) == {row["id"] for row in rows},
            "Incomplete or duplicate launch release")
    expected = Counter(product(rooms, SEEDS, ("shared", "adaptive", "final10")))
    require(Counter((job["slug"], job["seed"], job["method"]) for job in jobs.values()) == expected,
            "Registered identities differ from the complete roster")
    tasks = []
    for row in rows:
        job = jobs[row["id"]]
        require(all(row[key] == job[key] for key in ("slug", "seed", "method", "phase")), "Launch identity mismatch")
        require(row["status"] in {"completed", "timeout", "oom", "late", "error", "provisioning", "interrupted"},
                "A nonterminal row has been released")
        if row["status"] != "completed":
            continue
        room = rooms[job["slug"]]
        attempt = PRIVATE / "cases" / job["id"] / "attempt01"
        terminal = read(attempt / "terminal.json")
        path = attempt / "model"
        receipt_sha = sha(path / "complete.json")
        require(terminal["status"] == "completed" and terminal["complete_sha256"] == receipt_sha,
                "Prediction receipt did not match terminal release")
        receipt = read(path / "complete.json")
        decision = receipt.get("decision")
        if job["method"] in ("adaptive", "shared"):
            require(decision == row["decision"] and isinstance(decision["stop_at_8"], bool), "Decision changed")
        updates = 8 if job["method"] == "adaptive" and decision["stop_at_8"] else 10
        require(receipt["completed_adam_updates"] == updates, "Execution depth and decision disagree")
        tasks.append(dict(job=job, room=room, updates=updates, receipt_sha256=receipt_sha,
                          path=path.relative_to(PRIVATE / "cases").as_posix()))
        if job["method"] == "shared":
            branch = path / "step8" / "model"
            receipt_sha = sha(branch / "complete.json")
            require(row["step8_receipt_sha256"] == receipt_sha, "Step-eight prediction changed")
            branch_job = dict(job, id=job["id"] + "_step8", method="step8", steps=8, readout_update=8)
            tasks.append(dict(job=branch_job, room=room, updates=8, receipt_sha256=receipt_sha,
                              path=branch.relative_to(PRIVATE / "cases").as_posix()))
    return tasks


def summarize(rows, scores, fresh, office):
    live = {(r["slug"], r["seed"], r["method"]): r for r in rows if r["status"] == "completed"}
    domains = {"fresh": fresh, "office": [office]}
    names = ("shared_stop", "unconditional_step8", "standalone")
    observations = {name: {error: {} for error in ERRORS} for name in names}
    branches = {"shared": {}, "standalone": {}}
    resources = {}
    for block in product([*fresh, office], SEEDS):
        fixed = scores.get((*block, "final10"))
        adaptive = scores.get((*block, "adaptive"))
        shared = scores.get((*block, "shared"))
        early = scores.get((*block, "step8"))
        if shared and early:
            accepted = live[(*block, "shared")]["decision"]["stop_at_8"]
            chosen = early if accepted else shared
            for field in ERRORS:
                observations["shared_stop"][field][block] = paired(shared[field], chosen[field])
                observations["unconditional_step8"][field][block] = paired(shared[field], early[field])
            risky = any(observations["unconditional_step8"][field][block]["percent"] > 5 for field in ERRORS)
            branches["shared"][block] = dict(stop=accepted, false_safe=accepted and risky, missed_safe=not accepted and not risky)
        if fixed and adaptive:
            accepted = live[(*block, "adaptive")]["decision"]["stop_at_8"]
            for field in ERRORS:
                observations["standalone"][field][block] = paired(fixed[field], adaptive[field])
            risky = any(observations["standalone"][field][block]["percent"] > 5 for field in ERRORS)
            branches["standalone"][block] = dict(stop=accepted, false_safe=accepted and risky)
        if (*block, "adaptive") in live and (*block, "final10") in live:
            a, b = (live[(*block, mode)] for mode in ("adaptive", "final10"))
            values = {}
            for field in RESOURCE_FIELDS:
                if field in a and field in b:
                    require(isfinite(a[field]) and isfinite(b[field]) and a[field] >= 0 and b[field] >= 0,
                            f"Invalid resource value in {field}")
                    values[field] = dict(adaptive=a[field], control=b[field], saving=b[field] - a[field])
            resources[block] = dict(branch="stop8" if a["decision"]["stop_at_8"] else "fallback10",
                                    gate_timings=a["gate_timings"], values=values)

    quality = {name: {domain: {field: group_pairs(observations[name][field], sites) for field in ERRORS}
                      for domain, sites in domains.items()} for name in names}
    outcome = {}
    for mode, data in branches.items():
        outcome[mode] = {}
        for domain, sites in domains.items():
            selected = {key: value for key, value in data.items() if key[0] in sites}
            stops = [key for key, value in selected.items() if value["stop"]]
            false_safe = [key for key, value in selected.items() if value["false_safe"]]
            missed = [key for key, value in selected.items() if value.get("missed_safe")]
            completed_sites = {site for site in sites if all((site, seed) in selected for seed in SEEDS)}
            stop_sites = {site for site, _ in stops}
            false_safe_sites = {site for site, _ in false_safe}
            outcome[mode][domain] = dict(planned=2 * len(sites), observed=len(selected), stops=stops,
                                        false_safe=false_safe, missed_safe=missed, stop_sites=sorted(stop_sites),
                                        false_safe_sites=sorted(false_safe_sites),
                                        stop_site_interval=exact_interval(len(stop_sites), len(sites))
                                        if len(completed_sites) == len(sites) else None,
                                        false_safe_site_interval=exact_interval(len(false_safe_sites), len(stop_sites))
                                        if len(completed_sites) == len(sites) else None)

    resource_summary = {}
    for domain, sites in domains.items():
        resource_summary[domain] = {}
        for branch in ("all", "stop8", "fallback10"):
            selected = {key: v["values"] for key, v in resources.items()
                        if key[0] in sites and (branch == "all" or v["branch"] == branch)}
            summary = {}
            for field in RESOURCE_FIELDS:
                site_values = [[values[field]["saving"] for (name, _), values in selected.items()
                                if name == site and field in values] for site in sites]
                summary[field] = (mean(mean(values) for values in site_values if values)
                                  if any(site_values) else None)
            resource_summary[domain][branch] = dict(pairs=len(selected), mean_control_minus_adaptive=summary)
    gate_values = [quality[mode][domain][field]["mean"] for mode in ("shared_stop", "standalone")
                   for domain in domains for field in ERRORS]
    warm_saving = resource_summary["fresh"]["all"]["mean_control_minus_adaptive"]["scene_seconds"]
    all_warm_pairs = sum(1 for (site, _), row in resources.items()
                         if site in fresh and "scene_seconds" in row["values"]) == 2 * len(fresh)
    gate_status = "pass" if all(v and v["percent"] <= 5 for v in gate_values) else (
        "fail" if any(v and v["percent"] > 5 for v in gate_values) else "inconclusive")
    actual_stops = len(outcome["standalone"]["fresh"]["stops"])
    useful_status = ("pass" if gate_status == "pass" and all_warm_pairs and warm_saving > 0 and actual_stops else
                     "fail" if gate_status == "fail" or (all_warm_pairs and (warm_saving <= 0 or not actual_stops)) else
                     "inconclusive")
    return dict(quality=quality, branch_outcomes=outcome, resource_summary=resource_summary,
                geometry_gate=gate_status, useful_win=useful_status,
                quality_pairs={name: [{"slug": site, "seed": seed,
                                       **{field: data[field][(site, seed)] for field in ERRORS}}
                                      for site, seed in data[ERRORS[0]]] for name, data in observations.items()},
                resource_pairs=[dict(slug=site, seed=seed, **row) for (site, seed), row in resources.items()])


def display(value, digits=3):
    return "—" if value is None else f"{value:+.{digits}f}"


def render(summary, fresh, office, counts, audit):
    quality = summary["quality"]
    text = [
        "# Adaptive step-eight stopping on the local RTX 3080", "",
        f"Geometry gate **{summary['geometry_gate']}**. Useful win **{summary['useful_win']}**.", "",
        "Four prospectively selected ARKitScenes Validation sites carry equal weight. Both seeds within a site "
        "carry equal weight. Historical Office seq-02 is evaluated separately. Rental compute cost was USD 0.", "",
        "Calibration used four earlier ARKitScenes sites and their two seeds. "
        "The frozen rule stopped in 4/8 calibration runs with no out-of-margin stops. "
        "Leave-one-site-out calibration selected 3/8 stops with no out-of-margin stops. "
        "The test panels used the frozen rule without threshold changes.", "",
        "## Native geometry", "",
        "Positive values increase error. Cells give paired accuracy and completeness changes in mm and percent. "
        "The prospective guide is +5% for each endpoint.", "",
        "| Panel and comparison | Accuracy Δ mm | Accuracy Δ % | Completeness Δ mm | Completeness Δ % |",
        "|---|---:|---:|---:|---:|",
    ]

    def qrow(label, first, second):
        return "| " + " | ".join([label] + [display(v.get(key) if v else None)
                 for v in (first, second) for key in ("mm", "percent")]) + " |"

    names = {"shared_stop": "Shared adaptive", "standalone": "Live standalone adaptive",
             "unconditional_step8": "Shared unconditional step eight"}
    for comparison, label in names.items():
        for domain, sites in (("fresh", fresh), ("office", [office])):
            a, c = [quality[comparison][domain][field] for field in ERRORS]
            text.append(qrow(f"**{label}, {domain} mean**", a["mean"], c["mean"]))
            for site in sites:
                text.append(qrow(site, a["sites"].get(site), c["sites"].get(site)))

    text += ["", "Four-site leave-one-site-out percent ranges and +5% site exceptions.", "",
             "| Comparison | Accuracy range | Completeness range | Accuracy exceptions | Completeness exceptions |",
             "|---|---:|---:|---|---|"]
    for comparison, label in names.items():
        a, c = [quality[comparison]["fresh"][field] for field in ERRORS]
        ranges = [v["mean"].get("leave_one_site_out_percent", []) if v["mean"] else [] for v in (a, c)]
        text.append("| " + " | ".join([label, *[" to ".join(map(display, limits)) if limits else "—" for limits in ranges],
                                      *[", ".join(v["exceptions"]) or "None" for v in (a, c)]]) + " |")
    text += ["", "## Decisions and coverage", ""]
    for comparison, groups in summary["branch_outcomes"].items():
        for domain, info in groups.items():
            stops = ", ".join(f"{site}/{seed}" for site, seed in info["stops"]) or "none"
            errors = ", ".join(f"{site}/{seed}" for site, seed in info["false_safe"]) or "none"
            missed = ", ".join(f"{site}/{seed}" for site, seed in info["missed_safe"]) or "none"
            text.append(f"- **{comparison}, {domain}**. {len(info['stops'])}/{info['observed']} observed stops "
                        f"({info['planned']} planned pairs). Stops {stops}. Out-of-margin early stops {errors}.")
            if comparison == "shared":
                text.append(f"  Rejected shared step-eight heads within both 5% margins: {missed}.")
            if domain == "fresh" and info["stop_site_interval"] is not None:
                lo, hi = info["stop_site_interval"]
                text.append(f"  {len(info['stop_sites'])}/4 sites stopped on at least one seed "
                            f"(exact illustrative 95% interval {100*lo:.1f}%–{100*hi:.1f}%).")
                if info["false_safe_site_interval"] is not None:
                    lo, hi = info["false_safe_site_interval"]
                    text.append(f"  {len(info['false_safe_sites'])}/{len(info['stop_sites'])} stopping sites exceeded "
                                f"a margin on an accepted seed (95% interval {100*lo:.1f}%–{100*hi:.1f}%).")
                elif not info["stops"]:
                    text.append("  All fallback. Early-stop error conditional on stopping is unobserved.")
    text += ["", "## Standalone resource cost", "",
             "Positive values are savings for adaptive. Warm times include the full synchronized "
             "update-eight check. Memory values are peak GiB deltas.", "",
             "| Panel / actual branch | Pairs | Warm s | Cold s | Occupied s | Allocated GiB | Reserved GiB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for domain, branches in summary["resource_summary"].items():
        for branch, row in branches.items():
            fields = row["mean_control_minus_adaptive"]
            values = [display(fields[key]) for key in RESOURCE_FIELDS[:3]]
            values += [display(fields[key] / 2**30 if fields[key] is not None else None) for key in RESOURCE_FIELDS[3:]]
            text.append(f"| {domain} / {branch} | {row['pairs']} | " + " | ".join(values) + " |")
    for domain, sites in (("fresh", fresh), ("office", [office])):
        checks = [row["gate_timings"]["total_seconds"] for row in summary["resource_pairs"] if row["slug"] in sites]
        if checks:
            text.append(f"\nFull {domain} check elapsed averaged {mean(checks):.3f} s "
                        f"(range {min(checks):.3f}–{max(checks):.3f} s).")
    text += ["", "Terminal outcomes by method are in the launch release. " +
             ", ".join(f"{status} {n}" for status, n in sorted(counts.items())) + ".",
             f"CPU audit verified both directed distances on {audit['scored_heads']} sealed maps. "
             f"Maximum absolute SciPy/Open3D difference was {audit['max_difference_mm']:.3g} mm.", "",
             "The interval calculations use sites as units and are descriptive for this fixed, small publisher panel. "
             "See summary.json for raw matched scores, per-site seed spreads, per-pair check and resource costs, "
             "and complete planned and observed counts."]
    return "\n".join(text) + "\n"


def report():
    roster = read(PUBLIC / "input_roster.json")
    fresh = [room["slug"] for room in roster["fresh"]]
    office = roster["office"]["slug"]
    rooms = {room["slug"]: room for room in [*roster["fresh"], roster["office"]]}
    release, registry = read(RELEASE), read(MANIFEST)
    require(release["registration_sha256"] == sha(MANIFEST), "Launch release points to a different registration")
    for filename, checksum in registry.get("pins", {}).items():
        require(sha(ROOT / filename) == checksum, f"Registration pin changed: {filename}")
    tasks = collect(release, registry, rooms)
    if tasks:
        launch_scores(tasks, roster)
    scores, index = {}, []
    for task in tasks:
        job = task["job"]
        path = PRIVATE / "scores" / f"{job['id']}.json"
        result = read(path)
        require(result["receipt_sha256"] == task["receipt_sha256"], "Score cache points to a different receipt")
        scores[job["slug"], job["seed"], job["method"]] = result
        index.append(dict(job=job["id"], slug=job["slug"], seed=job["seed"], method=job["method"],
                          score_sha256=sha(path), **result))
    summary = summarize(release["rows"], scores, fresh, office)
    audit = dict(scored_heads=len(index), max_difference_mm=max(
        (abs(row[field] - row["independent"][field]) for row in index for field in ERRORS), default=0))
    counts = Counter(row["status"] for row in release["rows"])
    summary.update(status_counts=dict(counts), audit=audit, registration_sha256=sha(MANIFEST),
                   input_roster_sha256=sha(PUBLIC / "input_roster.json"), release_sha256=sha(RELEASE),
                   protocol_sha256=sha(PUBLIC / "protocol.md"), scorer_sha256=sha(Path(__file__)),
                   cpu_image=IMAGE)
    seal(PUBLIC / "scored_heads.json", dict(rows=index, release_sha256=sha(RELEASE), audit=audit))
    seal(PUBLIC / "summary.json", summary)
    result = render(summary, fresh, office, counts, audit)
    report_path = PUBLIC / "report.md"
    if report_path.exists():
        require(report_path.read_text(encoding="utf-8") == result, "Report differs from immutable evidence")
    else:
        with report_path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inside", action="store_true")
    arg = parser.parse_args()
    score_inside() if arg.inside else report()
