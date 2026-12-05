"""Reduce the registered three-window KITTI run using only portable receipts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, median


ROOT = Path(__file__).resolve().parents[1]
NAME = "tco_kitti_update_profile_v1"
RAW = Path("E:/ResearchData/TCO/runs") / NAME
MANIFEST = ROOT / "manifests" / f"{NAME}.json"
FROZEN_KITTI = ROOT / "results/tco_six120_v1/public/registration.json"
PHASES = {
    "transformer_forward": "Transformer",
    "heads_forward": "Heads",
    "rendering_loss": "Rendering/loss",
    "backward": "Backward",
    "optimizer_clip_zero": "Optimizer",
    "other": "Other",
}
GIB = 2**30


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_time(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def validate_receipt(job, row):
    ident, steps = job["id"], job["steps"]
    for field in (
        "slug", "seed", "input_file_sha256", "input_sha256", "arm", "deployment",
        "profile", "steps", "readout_update", "model_worker_sha256",
    ):
        require(row[field] == job[field], f"{ident}: registered {field} differs")
    require(steps == row["completed_adam_updates"] == row["readout_update"],
            f"{ident}: effective Adam horizon differs")
    require(row["active_counts"] == [384] * steps, f"{ident}: LoRA tensor count differs")
    require(row["adam_state_counts"] == {f"prefix_{steps}": 192, f"suffix_{steps}": 192},
            f"{ident}: full model scope differs")
    require((row["rank"], row["alpha"], row["lora_lr"], row["cap_mib"]) == (4, 16, .0003, 8960),
            f"{ident}: optimizer or allocator contract differs")
    require(0 < row["peak_allocated"] <= row["cap_bytes"]
            and row["peak_allocated"] <= row["peak_reserved"]
            and row["cuda_free_before"] <= row["cuda_device_total"]
            and row["allocation_retries"] >= 0 and row["oom_count"] >= 0,
            f"{ident}: memory counters differ")
    for clock in ("scene_seconds", "cold_seconds", "checkpoint_seconds", "placement_seconds",
                  "shared_model_seconds", "primary_readout_seconds", "occupied_seconds"):
        require(valid_time(row[clock]) and row[clock] > 0, f"{ident}: invalid {clock}")
    require(row["camera_head_calls"] == steps + 2 and row["provided_renderer_calls"] == 0
            and row["diagnostic_camera_calls"] == 0 and row["policy_arm"] == "Full10"
            and set(row["cache"].values()) == {0}, f"{ident}: native decoder or cache path differs")
    orders = row["view_permutations"]
    require(len(orders) == steps and all(sorted(order) == list(range(5)) for order in orders),
            f"{ident}: view orders are invalid")
    require(len(row["losses"]) == steps and all(math.isfinite(x) for x in row["losses"]),
            f"{ident}: loss trajectory is invalid")
    packed = job["deployment"].startswith("PackedStorage")
    require(row["direct_parameter_restore"] is packed
            and row["depth_backward"] == ("source_storage" if packed else "ordinary")
            and len(row["depth_storage_tapes"]) == (steps if packed else 0),
            f"{ident}: native storage deployment differs")
    expected_projections = {
        "packed_projection_modules": 192,
        "fp32_factors_reinitialized": 384,
        "frozen_linear_elements": 604422144,
        "persistent_weight_bytes_saved": 1208844288,
    } if packed else {}
    require(row["packed_projections"] == expected_projections,
            f"{ident}: packed projections differ")
    for tape, order in zip(row["depth_storage_tapes"], orders):
        require(tape["native_views"] == 5 and tape["forecast"] == order[0] and (
            tape["path"] in ("dense_fallback", "zero") or (
                tape["path"] == "compressed" and tape["actual"] == [order[0]]
                and tape["native_unpacks"] > 0)), f"{ident}: packed depth tape differs")


def validate_trace(directory, row):
    ident = row["id"]
    path = directory / row["trace_path"]
    require(digest(path) == row["trace_sha256"], f"{ident}: trace hash differs")
    profile = read(path)
    require(profile["mode"] == row["profile"] and all(map(valid_time, profile["fixed_seconds"].values()))
            and valid_time(profile["loop_host_seconds"]), f"{ident}: fixed/loop timing differs")
    updates = profile["updates"]
    if profile["mode"] == "clean":
        require(not updates and profile["loop_stream_seconds"] is None
                and profile["checkpoint_sample_update"] is None,
                f"{ident}: clean arm carries traced measurements")
        return profile
    require(profile["checkpoint_sample_update"] == 3, f"{ident}: checkpoint sample differs")
    require([u["update"] for u in updates] == list(range(1, row["steps"] + 1)),
            f"{ident}: traced update numbers differ")
    for update in updates:
        for clock in ("host_seconds", "stream_seconds"):
            phases = update[clock]
            require(set(phases) == set(PHASES) and all(map(valid_time, phases.values())),
                    f"{ident}: primary phases missing or invalid")
        groups = update["checkpoint_recompute_by_group"]
        require(set(groups) == ({"frame", "global"} if update["update"] == 3 else set()),
                f"{ident}: checkpoint sample group differs")
        require(all(group["calls"] == 24 for group in groups.values())
                and update["checkpoint_recompute_calls"] == sum(g["calls"] for g in groups.values()),
                f"{ident}: checkpoint call count differs")
        for clock in ("host_seconds", "stream_seconds"):
            nested = update[f"checkpoint_recompute_{clock}"]
            require(all(valid_time(g[clock]) for g in groups.values())
                    and math.isclose(nested, sum(g[clock] for g in groups.values()), abs_tol=1e-9)
                    and nested <= update[clock]["backward"] + .001,
                    f"{ident}: checkpoint recompute exceeds or disagrees with parent")
    loop = profile["loop_stream_seconds"]
    require(valid_time(loop) and loop > 0, f"{ident}: CUDA loop timing unavailable")
    require(math.isclose(sum(total(profile, "stream_seconds", key) for key in PHASES),
                         loop, abs_tol=.005, rel_tol=.002), f"{ident}: stage coverage differs")
    return profile


def shared_inputs(rows):
    by_window = defaultdict(list)
    for row in rows:
        by_window[row["slug"]].append(row)
    for slug, group in by_window.items():
        longest = max(group, key=lambda row: row["steps"])
        for row in group:
            for key in ("seed", "input_sha256", "input_file_sha256", "runtime", "raster_shape"):
                require(row[key] == longest[key], f"{slug}: paired {key} differs")
            require(row["view_permutations"] == longest["view_permutations"][:row["steps"]],
                    f"{slug}: source-view permutation prefix differs")


def verify_local(study, manifest, rows, profiles, raw):
    for key in ("original_study", "original_enrollment", "original_shard"):
        pin = study[key]
        require(digest(Path(pin["path"])) == pin["sha256"], f"Changed source pin: {key}")
    original_windows = [entry[0] for entry in read(Path(study["original_shard"]["path"]))["schedule"][:3]]
    for window, original in zip(study["windows"], original_windows, strict=True):
        require(all(v == original[k] for k, v in window.items() if k != "window_ordinal"),
                f"Original window differs: {window['slug']}")
        path = Path(study["packets"]) / "model" / (window["slug"] + ".npz")
        require(digest(path) == window["input_file_sha256"], f"Packet bytes differ: {window['slug']}")
    for rel_path, sha256 in study["pins"].items():
        require(digest(ROOT / rel_path) == sha256, f"Source pin differs: {rel_path}")
    study_hash = digest(manifest)
    for row in rows:
        path = raw / row["attempt_path"]
        start, terminal, receipt = path / "start.json", path / "terminal.json", path / "model/complete.json"
        for file, field in ((start, "start_sha256"), (terminal, "terminal_sha256"), (receipt, "receipt_sha256")):
            require(digest(file) == row[field], f"{row['id']}: original {field} differs")
        launch = read(start)
        require(launch["checkpoint"] == study["runtime"]["checkpoint_sha256"]
                and launch["registration_sha256"] == study_hash
                and launch["quiet"]["gpu_snapshot"] == row["host_cuda_before"],
                f"{row['id']}: launch provenance differs")
        original = read(receipt)
        require(original.pop("update_profile") == profiles[row["id"]]
                and all(row[k] == v for k, v in original.items()),
                f"{row['id']}: portable evidence differs from original receipt")


def portable_registration(manifest):
    study = read(manifest)
    original = read(FROZEN_KITTI)["datasets"]["kitti"]
    require(study["original_shard"]["sha256"] == original["manifest_sha256"],
            "Original KITTI enrollment hash differs")
    keys = ("id", "slug", "seed", "arm", "deployment", "profile", "steps", "readout_update",
            "model_worker_sha256", "launch_ordinal", "horizon_position", "within_block_position", "profile_position")
    return {
        "original_study_sha256": digest(manifest),
        "frozen_kitti_manifest_sha256": original["manifest_sha256"],
        "study": study["study"],
        "windows": study["windows"],
        "seed": study["seed"],
        "runtime": {k: study["runtime"][k] for k in ("checkpoint_sha256", "worker_runtime")},
        "jobs": [{k: job[k] for k in keys} for job in study["jobs"]],
    }


def verify_enrollment(windows):
    original = read(FROZEN_KITTI)["datasets"]["kitti"]["schedule"]
    for ordinal, (window, (registered, _)) in enumerate(zip(windows, original[:3], strict=True), 1):
        require(window["window_ordinal"] == ordinal
                and all(window[field] == registered[field] for field in (
            "frames", "input_file_sha256", "input_sha256", "raster", "site_group", "slug")),
            f"Published KITTI window differs: {window['slug']}")


def load(manifest, directory):
    study, evidence = read(manifest), read(directory / "rows.json")
    study_hash = study.get("original_study_sha256") or digest(manifest)
    registration = read(directory / "registration_receipt.json")
    require(evidence["study_sha256"] == registration["study_sha256"] == study_hash,
            "Registered manifest hash differs")
    verify_enrollment(study["windows"])
    enrolled = {window["slug"]: window for window in study["windows"]}
    if "original_study_sha256" in study:
        published_hash = read(FROZEN_KITTI)["datasets"]["kitti"]["manifest_sha256"]
        require(study["frozen_kitti_manifest_sha256"] == published_hash, "Published KITTI enrollment hash differs")
        jobs = {job["id"]: dict(enrolled[job["slug"]], **job) for job in study["jobs"]}
    else:
        jobs = {job["id"]: job for job in study["jobs"]}
    require(len(jobs) == len(study["jobs"]) == registration["scheduled_jobs"]
            and [job["launch_ordinal"] for job in jobs.values()] == list(range(1, len(jobs) + 1)),
            "Scheduled count or launch order differs")
    rows = {row["id"]: row for row in evidence["rows"]}
    require(len(rows) == len(evidence["rows"]) and rows.keys() == jobs.keys(),
            "Duplicate or unregistered result")
    window_count = len({job["slug"] for job in jobs.values()})
    design = Counter((job["slug"], job["steps"], job["profile"],
                      job["deployment"].startswith("PackedStorage")) for job in jobs.values())
    require(window_count == 3 and len(design) == 36 and set(design.values()) == {1},
            "Expected the three-window 10/20/40 two-deployment clean/trace factorial")
    require({entry[1] for entry in design} == {10, 20, 40}
            and {entry[2] for entry in design} == {"clean", "trace"}, "Unexpected horizons or profiles")
    require(set(enrolled) == {job["slug"] for job in jobs.values()}
            and len({window["site_group"] for window in enrolled.values()}) == 3, "Window enrolment differs")
    for job in jobs.values():
        require(all(job[k] == v for k, v in enrolled[job["slug"]].items())
                and job["seed"] == study["seed"], f"{job['id']}: registered window inputs differ")
    completed = []
    profiles = {}
    for ident, row in rows.items():
        if row["status"] == "completed":
            validate_receipt(jobs[ident], row)
            require(row["runtime"] == study["runtime"]["worker_runtime"], f"{ident}: runtime changed")
            profiles[ident] = validate_trace(directory, row)
            completed.append(row)
    if evidence["complete"]:
        seal = read(directory / "queue_complete.json")
        require(seal["study_sha256"] == study_hash
                and seal["rows_sha256"] == digest(directory / "rows.json")
                and seal["counts"] == Counter(row["status"] for row in rows.values()),
                "Final seal differs from rows")
    shared_inputs(completed)
    return evidence, jobs, completed, profiles


def total(profile, clock, phase):
    return sum(update[clock][phase] for update in profile["updates"])


def phase_means(updates, clock="stream_seconds"):
    return {phase: sum(u[clock][phase] for u in updates) / len(updates) for phase in PHASES}


def steady(row, omit_sample=False):
    interior = row["updates"][1:-1]
    if omit_sample:
        interior = [u for u in interior if u["update"] != row["checkpoint_sample_update"]]
    return interior


def describe(values, precision=2):
    if not values:
        return "—"
    return f"{median(values):.{precision}f} [{min(values):.{precision}f}, {max(values):.{precision}f}]"


def cell(rows, field, divisor=1):
    return describe([row[field] / divisor for row in rows if row.get(field) is not None])


def paired_ratio(pairs, field, ranges=False):
    values = [second[field] / first[field] for first, second in pairs if first[field] > 0]
    if not values:
        return "—"
    result = f"{(geometric_mean(values)-1)*100:+.1f}%"
    if ranges:
        result += f" [{(min(values)-1)*100:+.1f}%, {(max(values)-1)*100:+.1f}%]"
    return result


def paired(rows, key, first, second):
    indexed = {(row["slug"], row[key]): row for row in rows}
    return [(indexed[(slug, first)], indexed[(slug, second)])
            for slug in sorted({row["slug"] for row in rows})
            if (slug, first) in indexed and (slug, second) in indexed]


def table(lines, headers):
    lines.extend(["", "| " + " | ".join(headers) + " |",
                  "| " + " | ".join("---" for _ in headers) + " |"])


def line(lines, *values):
    lines.append("| " + " | ".join(map(str, values)) + " |")


def numerical_repeatability(lines, deltas, completed):
    by_case = {(r["slug"], r["deployment"], r["profile"]): r for r in completed}
    groups = defaultdict(list)
    for pair in deltas["pairs"]:
        key = (pair["slug"], pair["deployment"])
        for mode in ("clean", "trace"):
            require(pair[f"{mode}_receipt_sha256"] == by_case[(*key, mode)]["receipt_sha256"],
                    f"{key}: numerical comparison receipt differs")
        groups[(pair["steps"], pair["deployment"])].append(pair)
    lines.extend(["", "## Loss and readout repeatability", "",
                  "These CPU comparisons use the saved numerical arrays in their native units. "
                  "Each metric is the per-pair RMS difference. Archive comparisons use an earlier "
                  "clean run at the same registered input and method. The comparisons capture "
                  "same-setting run-to-run drift. The profiling design has one fresh run per "
                  "mode and leaves instrumentation effects confounded with run-to-run variation. "
                  "[Numerical evidence](trace_clean_readout_deltas.json)"])
    table(lines, ["Updates", "Deployment", "Clean–trace n", "Loss RMS", "Depth RMS",
                  "Supplied canonical RMS", "Archive clean–fresh clean n",
                  "Archive loss RMS", "Archive depth RMS", "Archive supplied canonical RMS"])
    def metrics(items):
        return (
            describe([r["losses"]["rms"] for r in items], 5),
            describe([r["prediction"]["depth"]["rms"] for r in items], 5),
            describe([r["readouts"]["canonical_supplied"]["rms"] for r in items], 5),
        )

    for (steps, deployment), pairs in sorted(groups.items()):
        historical = [r["historical_repeat"]["archived_vs_fresh_clean"]
                      for r in pairs if r["historical_repeat"]]
        line(lines, steps, deployment, len(pairs), *metrics(pairs), len(historical), *metrics(historical))


def report(evidence, jobs, completed, profiles, deltas=None):
    statuses = Counter(row["status"] for row in evidence["rows"])
    lines = ["# KITTI TCO update profile", "",
             f"Verified **{len(completed)}/{len(jobs)}** registered runs. "
             + ", ".join(f"{count} {status}" for status, count in sorted(statuses.items()))
             + ("." if evidence["complete"] else ". Collection is in progress."),
             "",
             "This diagnostic crosses three frozen five-view KITTI windows with 10, 20 and 40 "
             "consecutive Adam updates, standard TCO and PackedStorage, and clean and traced "
             "execution. Completed receipts were checked against registered input and file hashes, "
             "seed, actual optimizer update count and scope, native camera and cache contracts, "
             "and arm-specific implementation evidence. Captured source-view permutations agree "
             "within window across arms, modes and corresponding horizon prefixes.", "",
             "Values below are window medians [min, max] unless indicated. Each window contributes "
             "one summary per condition. The three windows are a local diagnostic sample and the "
             "horizons share trajectory prefixes. The ranges describe observed variation within "
             "these three windows."]
    windows = {job["window_ordinal"]: job for job in jobs.values()}
    lines.extend(["", "The first three registered KITTI windows each contain five frames "
                  "at a shared 154 × 518 raster and use seed 7.", ""])
    for ordinal, job in sorted(windows.items()):
        first, *_, last = job["source_frames"]
        lines.append(f"- Window {ordinal} uses drive `{job['room']}`, frames {first}–{last}.")
    conditions = defaultdict(list)
    for row in completed:
        enriched = dict(row, **profiles[row["id"]])
        conditions[(row["steps"], row["deployment"], row["profile"])].append(enriched)
    traced = [row for (_, _, mode), group in conditions.items() if mode == "trace" for row in group]
    if traced:
        backward_leads = sum(max(PHASES, key=lambda p: total(row, "stream_seconds", p)) == "backward"
                             for row in traced)
        unsampled_nonbackward = [row for row in traced if max(PHASES, key=lambda p: sum(
            update["stream_seconds"][p] for update in row["updates"]
            if update["update"] != row["checkpoint_sample_update"])) != "backward"]
        backward_leads_unsampled = len(traced) - len(unsampled_nonbackward)
        backward_leads_interior = sum(max(PHASES, key=lambda p: sum(
            update["stream_seconds"][p] for update in row["updates"][1:-1]
            if update["update"] != row["checkpoint_sample_update"])) == "backward" for row in traced)
        lines.extend(["", f"**Backward was the largest measured stream phase in {backward_leads}/{len(traced)} "
                      f"traced runs.** It led in {backward_leads_unsampled}/{len(traced)} runs after omitting "
                      f"the checkpoint-instrumented update and in {backward_leads_interior}/{len(traced)} "
                      "after also omitting the first and final updates."])
        steady_shares = [100 * phases["backward"] / sum(phases.values()) for phases in (
            phase_means(steady(row, omit_sample=True)) for row in traced)]
        lines.append(f"Backward accounts for **{min(steady_shares):.1f}–{max(steady_shares):.1f}%** "
                     "of the steady named stream intervals across these traces.")
        for row in unsampled_nonbackward:
            tail = row["updates"][-1]
            lines.append(f"With update 3 omitted and the final update retained, "
                         f"{row['deployment']} on drive `{row['room']}` has a "
                         f"{tail['stream_seconds']['optimizer_clip_zero']:.2f} s final optimizer "
                         f"stream interval and a {1000 * tail['host_seconds']['optimizer_clip_zero']:.0f} ms "
                         "host optimizer scope. The clock comparison below separates that interval.")

    clean_pairs = {}
    for steps in (10, 20, 40):
        standard, packed = f"NativeTCO{steps}", f"PackedStorage{steps}"
        clean_pairs[steps] = paired(conditions[(steps, standard, "clean")]
                                    + conditions[(steps, packed, "clean")],
                                    "deployment", standard, packed)
    if all(len(pairs) == 3 for pairs in clean_pairs.values()):
        warm = ", ".join(f"{paired_ratio(pairs, 'scene_seconds')} at {steps}" for steps, pairs in clean_pairs.items())
        allocated = ", ".join(f"{paired_ratio(pairs, 'peak_allocated')} at {steps}"
                              for steps, pairs in clean_pairs.items())
        lines.extend(["", f"Across clean pairs, PackedStorage's warm time changed **{warm} updates** "
                      f"and peak allocated memory changed **{allocated} updates**."])

    lines.extend(["", "## Clean runtime and memory", "",
                  "Warm and cold are the native receipt clocks. Loop host time is the scope "
                  "recorded by the update profiler. Checkpoint, placement and loop clocks have "
                  "their own boundaries. Peak allocated and reserved are PyTorch allocator "
                  "bytes. CUDA free at start and NVML free before launch are device-wide snapshots "
                  "on the physical 10 GiB RTX 3080. Allocator retries and OOMs are counts per process."])
    table(lines, ["Updates", "Deployment", "n", "Warm s", "Cold s", "Checkpoint s",
                  "Placement s", "Loop host s", "Peak alloc GiB", "Peak reserved GiB",
                  "NVML free before launch GiB", "CUDA free at start GiB", "Retries", "OOMs"])
    for (steps, deployment, mode), rows in sorted(conditions.items()):
        if mode != "clean" or not rows:
            continue
        line(lines, steps, deployment, len(rows), *(cell(rows, field) for field in (
            "scene_seconds", "cold_seconds", "checkpoint_seconds", "placement_seconds", "loop_host_seconds")),
            *(cell(rows, field, GIB) for field in ("peak_allocated", "peak_reserved")),
            describe([float(row["host_cuda_before"].split(",")[-2]) / 1024 for row in rows]),
            cell(rows, "cuda_free_before", GIB),
            describe([row["allocation_retries"] for row in rows], 0),
            describe([row["oom_count"] for row in rows], 0))
    table(lines, ["Updates", "Clean pairs", "Packed warm", "Packed loop host", "Packed peak alloc",
                  "Packed occupied"])
    for steps, pairs in clean_pairs.items():
        line(lines, steps, len(pairs), *(paired_ratio(pairs, field) for field in (
            "scene_seconds", "loop_host_seconds", "peak_allocated", "occupied_seconds")))
    lines.extend(["", "Paired percentages use the geometric mean of PackedStorage divided by "
                  "standard TCO at the same horizon. Occupied time runs from before container "
                  "creation through removal. Warm time starts with the model checkpoint loaded "
                  "in host memory and ends at the native primary readout. Cold time also includes "
                  "checkpoint load."])

    lines.extend(["", "## Instrumentation perturbation", "",
                  "Paired percentages use trace divided by clean, matched on window, deployment "
                  "and horizon. Cells show the paired geometric-mean change [min, max]. Warm "
                  "and loop host perturbations retain run-to-run variation. "
                  "Loss and exported-array checks are exact comparisons within each pairing."])
    table(lines, ["Updates", "Deployment", "Pairs", "Warm change", "Loop host change",
                  "Peak allocated change", "Exact losses", "Exact output arrays", "Exact readout arrays"])
    for steps, deployment in sorted({key[:2] for key in conditions}):
        rows = conditions[(steps, deployment, "clean")] + conditions[(steps, deployment, "trace")]
        pairs = paired(rows, "profile", "clean", "trace")
        line(lines, steps, deployment, len(pairs), *(paired_ratio(pairs, field, ranges=True) for field in (
            "scene_seconds", "loop_host_seconds", "peak_allocated")),
            sum(left["losses"] == right["losses"] for left, right in pairs),
            sum(left["output_sha256"] == right["output_sha256"] for left, right in pairs),
            sum(left["readouts_array_sha256"] == right["readouts_array_sha256"] for left, right in pairs))
    if deltas is not None:
        require(deltas["study_sha256"] == evidence["study_sha256"], "Numerical evidence study differs")
        numerical_repeatability(lines, deltas, completed)

    lines.extend(["", "## Per-update stage ranking", "",
                  "Each stage cell is the total traced CUDA stream time for that phase divided "
                  "by the completed updates, in milliseconds per update. Host wall scopes use a separate clock. The measured "
                  "loop also includes gaps between named scopes, so the coverage column reports "
                  "the sum of exclusive stage times as a share of the CUDA loop interval."])
    table(lines, ["Updates", "Deployment", "n", *PHASES.values(),
                  "Leading phase by median", "Window leads", "Stage coverage %"])
    for (steps, deployment, mode), rows in sorted(conditions.items()):
        if mode != "trace" or not rows:
            continue
        values = {phase: [1000 * total(row, "stream_seconds", phase) / steps for row in rows] for phase in PHASES}
        leading = max(values, key=lambda phase: median(values[phase]))
        wins = Counter(max(PHASES, key=lambda phase: total(row, "stream_seconds", phase)) for row in rows)
        coverage = [100 * sum(total(row, "stream_seconds", phase) for phase in PHASES)
                    / row["loop_stream_seconds"] for row in rows]
        line(lines, steps, deployment, len(rows), *(describe(values[p], 1) for p in PHASES),
             PHASES[leading], ", ".join(f"{PHASES[key]} {n}" for key, n in wins.most_common()), describe(coverage, 1))

    lines.extend(["", "CUDA event elapsed time measures intervals on the recorded stream and "
                  "can include stream idle while the host submits work. The loop host bracket "
                  "includes native scalar synchronization and can end before the last queued "
                  "optimizer work retires. Transformer is the checkpointed aggregator. Heads "
                  "includes camera and depth prediction, camera conversion and depth unprojection. "
                  "Rendering/loss covers the native objective. Optimizer includes zeroing, "
                  "clipping and Adam. Other includes scalar logging and bookkeeping."])

    lines.extend(["", "## Steady-update stage timing", "",
                  "Steady estimates exclude the first and final updates. Each cell first averages "
                  "per-update stream time within a run, then summarizes the windows. The final "
                  "column also omits update 3 to check sensitivity to checkpoint instrumentation."])
    table(lines, ["Updates", "Deployment", *PHASES.values(), "Total stream ms/update",
                  "Total host-scope ms/update", "Stream ms/update without update 3",
                  "Backward median update ms without update 3", "Backward leads without update 3"])
    for (steps, deployment, mode), rows in sorted(conditions.items()):
        if mode != "trace" or not rows:
            continue
        interior = [phase_means(steady(r)) for r in rows]
        host = [phase_means(steady(r), "host_seconds") for r in rows]
        ordinary = [phase_means(steady(r, omit_sample=True)) for r in rows]
        line(lines, steps, deployment, *(describe([1000 * r[p] for r in interior], 1) for p in PHASES),
             describe([1000 * sum(r.values()) for r in interior], 1),
             describe([1000 * sum(r.values()) for r in host], 1),
             describe([1000 * sum(r.values()) for r in ordinary], 1),
             describe([1000 * median(u["stream_seconds"]["backward"] for u in steady(r, omit_sample=True))
                       for r in rows], 1),
             f"{sum(max(r, key=r.get) == 'backward' for r in ordinary)}/{len(ordinary)}")

    lines.extend(["", "## Sustained cost across the update trajectory", "",
                  "These traced CUDA measurements sum the named update scopes. Update 1 is kept "
                  "separate because it can include initial allocations. Updates 2–5 omit update "
                  "3's separately instrumented checkpoint sample. The last five interior updates "
                  "come from each run's own trajectory and omit the final recorded interval."])
    table(lines, ["Updates", "Deployment", "Update 1 ms", "Updates 2–5 ms/update",
                  "Last 5 interior ms/update", "Backward share of last 5 interior %"])
    for (steps, deployment, mode), rows in sorted(conditions.items()):
        if mode != "trace" or not rows:
            continue
        def named(updates):
            return sum(sum(update["stream_seconds"].values()) for update in updates)

        line(lines, steps, deployment,
             describe([1000 * named(row["updates"][:1]) for row in rows], 1),
             describe([1000 / 3 * named([u for u in row["updates"][1:5]
                                        if u["update"] != row["checkpoint_sample_update"]])
                       for row in rows], 1),
             describe([200 * named(row["updates"][-6:-1]) for row in rows], 1),
             describe([100 * sum(u["stream_seconds"]["backward"] for u in row["updates"][-6:-1])
                       / named(row["updates"][-6:-1]) for row in rows], 1))
    lines.extend(["", "## Final optimizer interval and clock sensitivity", "",
                  "The optimizer scope ends at the final event recorded before parameter "
                  "restoration. A long event interval with a short host optimizer scope can "
                  "include waiting for submitted work or delayed event execution. Event duration "
                  "alone cannot isolate Adam or prove why that interval is long."])
    table(lines, ["Updates", "Deployment", "Optimizer stream ms/update, interior",
                  "Optimizer stream ms, final", "Optimizer host ms, final",
                  "Full loop stream minus host s", "Restore host s"])
    for (steps, deployment, mode), rows in sorted(conditions.items()):
        if mode != "trace" or not rows:
            continue
        line(lines, steps, deployment,
             describe([1000 * sum(u["stream_seconds"]["optimizer_clip_zero"] for u in row["updates"][1:-1])
                       / (steps - 2) for row in rows], 1),
             describe([1000 * row["updates"][-1]["stream_seconds"]["optimizer_clip_zero"] for row in rows], 1),
             describe([1000 * row["updates"][-1]["host_seconds"]["optimizer_clip_zero"] for row in rows], 1),
             describe([row["loop_stream_seconds"] - row["loop_host_seconds"] for row in rows]),
             describe([row["fixed_seconds"]["parameter_restore"] for row in rows]))

    lines.extend(["", "## Fixed timing outside the sustained update stages", "",
                  "Fixed clocks are host seconds. They are shown by measured scope and may "
                  "overlap native receipt clocks. Parameter restore includes restoring the "
                  "previous training flags and disabling LoRA gradients. Artifact export "
                  "runs through preparation of the native receipt."])
    fixed_fields = sorted({field for p in profiles.values() for field in p["fixed_seconds"]})
    fixed_labels = {"artifact_export_and_receipt": "artifact export and receipt preparation"}
    table(lines, ["Updates", "Deployment", "n", *[fixed_labels.get(f, f.replace("_", " ")) for f in fixed_fields]])
    for (steps, deployment, mode), rows in sorted(conditions.items()):
        if mode != "clean" or not rows:
            continue
        line(lines, steps, deployment, len(rows), *(
            cell([row["fixed_seconds"] for row in rows], field) for field in fixed_fields))
    table(lines, ["Updates", "Clean pairs", "Warm seconds saved", "Restore seconds saved", "Loop host seconds saved"])
    for steps, pairs in clean_pairs.items():
        line(lines, steps, len(pairs),
             describe([a["scene_seconds"] - b["scene_seconds"] for a, b in pairs]),
             describe([a["fixed_seconds"]["parameter_restore"] - b["fixed_seconds"]["parameter_restore"]
                       for a, b in pairs]),
             describe([a["loop_host_seconds"] - b["loop_host_seconds"] for a, b in pairs]))

    lines.extend(["", "## Checkpoint recompute within backward", "",
                  "Recompute is measured only at update 3 and nested within its backward stage. "
                  "The event scopes also count inter-kernel idle and include additional event "
                  "instrumentation on that update. Amdahl's formula uses the sampled update's "
                  "named-stage total as the denominator. Halving recompute time assumes "
                  "identical work, unchanged other timings and no added overhead. "
                  "The resulting speedup applies to that sampled update."])
    if traced:
        sampled = [row["updates"][row["checkpoint_sample_update"] - 1] for row in traced]
        fractions = [s["checkpoint_recompute_stream_seconds"] / sum(s["stream_seconds"].values())
                     for s in sampled]
        lines.extend(["", f"Checkpoint recompute occupied **{100 * min(fractions):.1f}–"
                      f"{100 * max(fractions):.1f}%** of update 3's stream interval. Halving it "
                      f"would yield **{1 / (1 - min(fractions) / 2):.2f}–"
                      f"{1 / (1 - max(fractions) / 2):.2f}×** speedup for that update under those assumptions."])
    table(lines, ["Run updates", "Deployment", "Recompute calls", "Frame ms", "Global ms",
                  "Recompute ms", "Share of backward %", "Share of sampled update %",
                  "Sampled update speedup if recompute halves"])
    for (steps, deployment, mode), rows in sorted(conditions.items()):
        if mode != "trace" or not rows:
            continue
        samples = [row["updates"][row["checkpoint_sample_update"] - 1] for row in rows]
        recompute = [sample["checkpoint_recompute_stream_seconds"] for sample in samples]
        backward = [sample["stream_seconds"]["backward"] for sample in samples]
        fractions = [part / sum(sample["stream_seconds"].values()) for part, sample in zip(recompute, samples)]
        line(lines, steps, deployment, describe([sample["checkpoint_recompute_calls"] for sample in samples], 0),
             *(describe([1000 * sample["checkpoint_recompute_by_group"][group]["stream_seconds"]
                         for sample in samples], 1) for group in ("frame", "global")),
             describe([1000 * t for t in recompute], 1),
             describe([100 * t / b for t, b in zip(recompute, backward) if b], 1),
             describe([100 * f for f in fractions], 1),
             describe([1 / (1 - f / 2) for f in fractions], 3) + "×")
    lines.extend(["", "The sampled recomputation spans 24 frame blocks and 24 global blocks. "
                  "This scope includes the operations replayed by activation checkpointing. "
                  "The remaining backward interval includes gradient execution and any gaps, "
                  "so it cannot isolate renderer, depth-head, or transformer backward kernels. "
                  "An earlier, separate 40-update development study found mixed timing for "
                  "selective whole-block retention at larger rasters. "
                  "[Prior whole-block experiment](../tco_five_view_replay_cache_v1/README.md)"])
    lines.extend(["", "## Trial evidence", "",
                  "[Receipts and trace paths](rows.json) · "
                  "[Portable registered design](registration.json) · "
                  "[Frozen KITTI enrollment](../tco_six120_v1/public/registration.json) · "
                  "[CPU reduction](../../scripts/report_tco_kitti_update_profile.py)", "",
                  "Run from the repository root to recompute this report from portable evidence. "
                  "On the original host, add `--verify-local` to verify the exact pinned sources, "
                  "model packets and original attempt receipts.", "",
                  "```powershell",
                  "python -X utf8 scripts/report_tco_kitti_update_profile.py --write",
                  "```", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Exact local manifest or portable registration")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / NAME)
    parser.add_argument("--verify-local", action="store_true", help="Also check local source and attempt files")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--export-registration", action="store_true",
                        help="Derive the portable registration from the exact local manifest")
    parser.add_argument("--write", action="store_true", help="Write README.md in the results directory")
    args = parser.parse_args()
    portable = args.results / "registration.json"
    manifest = args.manifest or (MANIFEST if args.verify_local or args.export_registration else portable)
    if args.export_registration:
        projection = portable_registration(manifest)
        if portable.exists():
            require(read(portable) == projection, "Existing portable registration differs")
        else:
            portable.write_text(json.dumps(projection, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    evidence, jobs, completed, profiles = load(manifest, args.results)
    if args.verify_local:
        study = read(manifest)
        require("original_study_sha256" not in study, "Local verification needs the exact local manifest")
        require(read(portable) == portable_registration(manifest), "Portable registration differs from local manifest")
        verify_local(study, manifest, completed, profiles, args.raw)
    delta_path = args.results / "trace_clean_readout_deltas.json"
    output = report(evidence, jobs, completed, profiles, read(delta_path) if delta_path.exists() else None)
    if args.write:
        (args.results / "README.md").write_text(output, encoding="utf-8", newline="\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
