"""Score downloaded A40 robot-latency outputs off the pod with the pinned CPU evaluator."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from statistics import median
import subprocess
from uuid import uuid4

from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


REGISTRY = ROOT / "results/tco_robot_latency_v1/stage1/inputs.json"
ERRORS = ("accuracy_mm", "completeness_mm")
RESOURCES = ("seconds", "init_seconds", "peak_allocated", "peak_reserved", "allocation_retries", "oom_count",
             "gpu", "device_profile", "cap_bytes", "cuda_device_total", "allocator_fraction")


def inputs(registry, packets):
    import numpy as np
    from prepare_tco_final_ln_data import array_signature

    scenes = {}
    for name, row in registry.items():
        source, reference = (packets / f"{name}-{kind}.npz" for kind in ("model", "reference"))
        if sha(source) != row["model_sha256"] or sha(reference) != row["reference_sha256"]:
            raise ValueError(f"Registered packet or reference hash differs: {name}")
        with np.load(source, allow_pickle=False) as model, np.load(reference, allow_pickle=False) as gt:
            rgb = model["images"]
            signature = array_signature(dict(rgb=rgb, poses=model["extrs"], intrinsics=model["intrs"]))
            if signature != row["job"]["input_sha256"]:
                raise ValueError(f"Registered decoded packet differs: {name}")
            scenes[name] = (row["job"], rgb, gt["pointclouds"], gt["valid_mask"])
    return scenes


def scores(path, digest, scene):
    import numpy as np
    from prepare_tco_final_ln_data import array_signature
    from score_tco_fixed_camera import metric
    from score_tco_frontier_confirmation_independent import independent_metric

    _, rgb, surface, mask = scene
    with np.load(path, allow_pickle=False) as packed:
        arrays = dict(packed)
    if array_signature(arrays) != digest:
        raise ValueError(f"Saved prediction hash differs: {path}")
    canonical = arrays["canonical"]
    if canonical.shape != (*rgb.shape[:1], *rgb.shape[-2:], 3) or not np.isfinite(canonical).all():
        raise ValueError(f"Invalid five-view reconstruction: {path}")
    primary = metric(canonical, rgb, surface, mask, 7)
    check = independent_metric(canonical, rgb, surface, mask, 7)
    for key in ERRORS:
        if not np.isfinite([primary[key], check[key]]).all() or abs(primary[key] - check[key]) > 1e-6:
            raise ValueError(f"Independent evaluators disagree: {path} {key}")
    return {key: float(primary[key]) for key in ERRORS}


def failure(folder):
    for name in ("projection_failed.json", "failed.json"):
        if (folder / name).is_file():
            record = read(folder / name)
            return dict(status=record.get("error_type", record.get("status", "failed")),
                        reason=record.get("message", record.get("reason", "")))
    return None


def stream_record(folder, window, slug):
    block = window["block"]
    if window["role"] == "warmup":
        path = folder / "startup.json"
        if path.is_file():
            return read(path)["excluded_warmup"]["windows"][0]["consumer_receipt"], None, None
        return None
    path = folder / f"block_{block}.json"
    if not path.is_file():
        return None
    report = read(path)
    expected_policy = "serial" if block in (0, 3) else "lookahead_1"
    if report["block"] != block or report["policy"] != expected_policy:
        raise ValueError(f"Stream block or policy differs: {path}")
    (row,) = [row for row in report["windows"] if row["slug"] == slug]
    return row["consumer_receipt"], folder / f"block_{block}_{slug}.npz", row["native_map_sha256"]


def evaluate_window(root, session, window, scene):
    folder = root / "outputs" / session["id"]
    job = scene[0]
    if session["stage"] == "stream":
        stream = stream_record(folder, window, job["slug"])
        if stream is None:
            return dict(status="no_window_receipt")
        receipt, prediction, digest = stream
    else:
        folder = folder / window["id"]
        failed = failure(folder)
        if failed:
            return failed
        marker = folder / "complete.json"
        if not marker.is_file():
            return dict(status="no_window_receipt")
        receipt = read(marker)
        prediction, digest = folder / "prediction.npz", receipt["output_sha256"]
        if receipt["id"] != window["id"]:
            raise ValueError(f"Window identity differs: {marker}")
        if session["stage"] in ("trace", "proof", "cache"):
            if not (folder / "projection.json").is_file():
                return dict(status="missing_projection_receipt")
            projection = read(folder / "projection.json")
            if (projection["status"] != "completed" or projection["id"] != window["id"]
                    or projection["budget_mib"] != window.get("budget_mib", 0)
                    or projection["output_sha256"] != digest):
                raise ValueError(f"Projection receipt differs: {folder}")
    capacity = receipt["cuda_device_total"]
    expected_cap = capacity if session["profile"] == "a40-full" else 8960 * 2**20
    if (receipt["gpu"] != "NVIDIA A40" or capacity < 44 * 2**30 or receipt["cap_bytes"] != expected_cap
            or receipt["device_profile"] != session["profile"] or not receipt["resident_patch_embed"]
            or not 0 < receipt["peak_allocated"] <= receipt["peak_reserved"] <= expected_cap
            or receipt["arm"] != session["arm"] or receipt["seed"] != 7 or receipt["lora_lr"] != 0.0003
            or receipt["steps"] != 10 or receipt["completed_adam_updates"] != 10 or receipt["readout"] != "native"
            or receipt["slug"] != job["slug"] or receipt["input_sha256"] != job["input_sha256"]
            or receipt["initial_optimizer_states"] != 0 or receipt["active_counts"] != [384] * 10):
        raise ValueError(f"Unexpected inference setup: {folder} {window['id']}")
    result = dict(status="completed", initial_factor_sha256=receipt["initial_factor_sha256"],
                  view_permutations=receipt["view_permutations"], **{k: receipt[k] for k in RESOURCES})
    if window["role"] == "timed":
        if prediction is None or not prediction.is_file():
            return {**result, "status": "missing_prediction"}
        result.update(scores(prediction, digest, scene), prediction_sha256=digest)
    return result


def comparisons(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["role"] == "timed":
            key = tuple(row[k] for k in ("profile", "scene", "mode", "stage", "arm", "scope", "budget_mib", "policy"))
            groups[key].append(row)
    reference = {}
    records = []
    for key, cases in groups.items():
        profile, scene, mode, stage, arm, scope, budget, policy = key
        completed = [r for r in cases if r["status"] == "completed"]
        medians = {metric: median([r[metric] for r in completed]) for metric in ERRORS} if completed else {}
        record = dict(profile=profile, scene=scene, mode=mode, stage=stage, arm=arm, scope=scope,
                      budget_mib=budget, policy=policy, expected=len(cases), scored=len(completed),
                      median_error_mm=medians, outcomes=dict(Counter(r["status"] for r in cases)))
        if completed:
            record.update(median_service_seconds=median([r["seconds"] for r in completed]),
                          max_peak_allocated=max(r["peak_allocated"] for r in completed),
                          max_peak_reserved=max(r["peak_reserved"] for r in completed))
        if stage == "residency" and arm == "TCO10" and completed:
            reference[profile, scene, mode] = record
        records.append(record)
    for record in records:
        native = reference.get((record["profile"], record["scene"], record["mode"]))
        if native and record["scored"]:
            record["relative_to_same_a40_tco10_percent"] = {
                key: change(record["median_error_mm"][key], native["median_error_mm"][key]) for key in ERRORS}
            record["native_reference_scored"] = native["scored"]
            record["native_reference_expected"] = native["expected"]
            for key in ("median_service_seconds", "max_peak_allocated", "max_peak_reserved"):
                record["relative_to_same_a40_tco10_percent"][key] = change(record[key], native[key])
    return records


def change(candidate, baseline):
    return 100 * (candidate / baseline - 1)


def paired_cache(rows):
    controls = {(r["session"], r["repeat"], r["scene"]): r for r in rows
                if r["stage"] == "cache" and r["role"] == "timed" and r["budget_mib"] == 0}
    pairs = []
    for r in rows:
        if r["stage"] != "cache" or r["role"] != "timed" or r["budget_mib"] == 0:
            continue
        base = controls[r["session"], r["repeat"], r["scene"]]
        pair = {k: r[k] for k in ("session", "id", "profile", "scene", "scope", "repeat", "budget_mib")}
        pair.update(control=base["id"], eligible=(base["status"] == r["status"] == "completed"),
                    control_status=base["status"], candidate_status=r["status"])
        if pair["eligible"]:
            if any(r[k] != base[k] for k in ("initial_factor_sha256", "view_permutations")):
                raise ValueError(f"Paired candidate and zero disagree on initial factors or source order: {pair}")
            fields = ("seconds", "peak_allocated", "peak_reserved", *ERRORS)
            pair["change_percent"] = {k: change(r[k], base[k]) for k in fields}
        pairs.append(pair)
    groups = defaultdict(list)
    for p in pairs:
        groups[p["session"], p["budget_mib"]].append(p)
    summaries = []
    for (session, dose), cases in groups.items():
        valid = [p["change_percent"] for p in cases if p["eligible"]]
        summaries.append(dict(session=session, budget_mib=dose, expected=len(cases), eligible=len(valid),
                              median_paired_change_percent={k: median([v[k] for v in valid])
                                                             for k in valid[0]} if valid else {}))
    return dict(pairs=pairs, summaries=summaries)


def paired_stream(root, sessions, rows):
    results = []
    for session in (s for s in sessions if s["stage"] == "stream"):
        for base_index, candidate_index in ((0, 1), (3, 2)):
            pair = dict(session=session["id"], profile=session["profile"], serial=base_index,
                        lookahead=candidate_index)
            blocks = []
            for index in (base_index, candidate_index):
                group = [r for r in rows if r["session"] == session["id"] and r.get("block") == index]
                if len(group) != 3 or any(r["status"] != "completed" for r in group):
                    break
                data = read(root / "outputs" / session["id"] / f"block_{index}.json")
                blocks.append(data)
            pair["eligible"] = len(blocks) == 2
            if pair["eligible"]:
                base, candidate = blocks
                if [r["input_sha256"] for r in base["windows"]] != [r["input_sha256"] for r in candidate["windows"]]:
                    raise ValueError("ABBA packet order differs")
                for b, c in zip(base["windows"], candidate["windows"], strict=True):
                    if (b["source_ready"] != c["source_ready"]
                            or any(b["consumer_receipt"][k] != c["consumer_receipt"][k]
                                   for k in ("initial_factor_sha256", "view_permutations"))):
                        raise ValueError("ABBA arrival schedule or initialization differs")
                pair["change_percent"] = {k: change(candidate[k], base[k])
                                          for k in ("makespan_seconds", "pipeline_drained_seconds")}
                gaps = [change(c["inter_map_seconds"], b["inter_map_seconds"])
                        for b, c in zip(base["windows"][1:], candidate["windows"][1:], strict=True)]
                pair["gap_change_percent"] = gaps
                pair["change_percent"]["median_paired_gap"] = median(gaps)
                for key, block in (("serial_times", base), ("lookahead_times", candidate)):
                    pair[key] = {k: block[k] for k in ("makespan_seconds", "pipeline_drained_seconds")}
                    pair[key]["inter_map_seconds"] = [r["inter_map_seconds"] for r in block["windows"][1:]]
            results.append(pair)
    summaries = []
    for session in (s for s in sessions if s["stage"] == "stream"):
        available = [r for r in results if r["session"] == session["id"] and r["eligible"]]
        summaries.append(dict(session=session["id"], profile=session["profile"], expected=2, eligible=len(available),
                              median_paired_change_percent={
                                  k: median([r["change_percent"][k] for r in available])
                                  for k in available[0]["change_percent"]} if available else {}))
    return dict(expected=len(results), eligible=sum(p["eligible"] for p in results), pairs=results, summaries=summaries)


def evaluate(root, packets, out):
    import torch

    if torch.cuda.is_available():
        raise RuntimeError("Reference evaluation requires a CPU-only environment")
    torch.set_num_threads(1)
    schedule = root / "plans/schedule.json"
    registry = Path("/registry.json")
    scenes = inputs(read(registry), packets)
    schedule_digest = sha(schedule)
    rows = []
    seen = set()
    ledgers = {}
    sessions = read(schedule)["sessions"]
    for session in sessions:
        ledger = root / "ledger" / f"{session['id']}.json"
        states = {}
        if ledger.is_file():
            record = read(ledger)
            if (record["session_id"] != session["id"] or record["profile"] != session["profile"]
                    or record["schedule_sha256"] != schedule_digest):
                raise ValueError(f"Session ledger does not belong to this registered run: {ledger}")
            states = {e["id"]: e["status"] for e in record["windows"]}
            if (len(states) != len(record["windows"])
                    or [e["id"] for e in record["windows"]] != [w["id"] for w in session["windows"]]):
                raise ValueError(f"Ledger window order or coverage differs from the registration: {ledger}")
            ledgers[session["id"]] = dict(status=record["status"], sha256=sha(ledger))
        else:
            ledgers[session["id"]] = dict(status="missing_session_ledger")
        for window in session["windows"]:
            identity = session["id"], window["id"]
            if identity in seen:
                raise ValueError(f"Duplicate scheduled case: {identity}")
            seen.add(identity)
            mode = session.get("mode", "resident") if session["stage"] == "residency" else "resident"
            policy = window.get("policy", "")
            if session["stage"] == "stream" and window["role"] == "timed":
                policy = "serial" if window["block"] in (0, 3) else "lookahead_1"
            row = dict(session=session["id"], profile=session["profile"], stage=session["stage"], mode=mode,
                       arm=session["arm"], scope=session.get("scope", ""), policy=policy,
                       **{k: window[k] for k in ("scene", "id", "repeat", "role", "budget_mib", "block") if k in window})
            row.setdefault("budget_mib", 0)
            row["ledger_status"] = states.get(window["id"], "missing_window_ledger")
            if row["ledger_status"] == "completed":
                result = evaluate_window(root, session, window, scenes[window["scene"]])
            else:
                result = dict(status=row["ledger_status"])
            rows.append({**row, **result})
    seal(out, dict(schedule_sha256=schedule_digest, registry_sha256=sha(registry), session_ledgers=ledgers, rows=rows,
                   outcomes=dict(Counter(r["status"] for r in rows)), groups=comparisons(rows),
                   cache=paired_cache(rows), stream=paired_stream(root, sessions, rows)))


def launch(root, out):
    from plan_tco_robot_a40 import build
    from run_profiled_d0_local import DOCKER, ensure_stopped
    from run_tco_final_ln_local import docker_base, mount

    if out.exists() or not (root / "plans/schedule.json").is_file() or not (root / "outputs").is_dir():
        raise ValueError("Expected a downloaded run directory and a new report path")
    schedule = read(root / "plans/schedule.json")
    registered, _, _ = build(PurePosixPath(schedule["remote_root"]))
    if schedule != registered:
        raise ValueError("Downloaded session roster differs from the registered A40 design")
    out.parent.mkdir(parents=True, exist_ok=True)
    name = "tco-a40-robot-offline-score-" + uuid4().hex[:10]
    cmd = docker_base(name)
    cmd[cmd.index("--cpus") + 1] = "1"
    for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        cmd[cmd.index(f"{setting}=3")] = f"{setting}=1"
    cmd += mount(root, "/case") + mount(REGISTRY, "/registry.json") + mount(out.parent, "/report", True)
    for scene, packet in read(REGISTRY).items():
        for kind in ("model", "reference"):
            cmd += mount(Path(packet[kind]), f"/packets/{scene}-{kind}.npz")
    cmd += [IMAGE, "python", "-B", "scripts/score_tco_robot_a40.py", "--inside",
            "--root", "/case", "--out", f"/report/{out.name}"]
    subprocess.run(cmd, check=True, timeout=60)
    try:
        subprocess.run(DOCKER + ["start", "-a", name], check=True)
    finally:
        ensure_stopped(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        evaluate(args.root, Path("/packets"), args.out)
    else:
        launch(args.root.resolve(), args.out.resolve())
