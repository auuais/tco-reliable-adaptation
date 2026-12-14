"""Seal causal decisions and score fixed candidate reconstructions in CPU Docker."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from time import monotonic

from run_tco_camera_reliability_policy_noise import checked_file, input_signature, load_npz
from run_tco_cross_view_depth_policy import PUBLIC, model_receipt
from score_tco_camera_reliability_policy_noise import measure, model_input, render, score_prediction
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


FROZEN = "FrozenSupplied"
ADAPTED = "TCO40SuppliedFocal"
NATIVE = "TCO40Native"
FROZEN_NATIVE = "FrozenNative"
LOCKS = ("plan", "registration", "sites", "threshold", "roster")


def cpu_peak_rss():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return 1024 * int(line.split()[1])
    raise ValueError("CPU worker did not report peak RSS")


def policy_timing(frozen, adapted, signal, focal_seconds, stages):
    estimates = {}
    components = dict(frozen_shared_model=frozen["shared_model_seconds"],
                      frozen_native_readout=frozen["primary_readout_seconds"],
                      frozen_supplied_readout=frozen["supplied_readout_seconds"],
                      tco40_shared_model=adapted["shared_model_seconds"],
                      tco40_native_readout=adapted["primary_readout_seconds"],
                      tco40_focal_cpu_readout=focal_seconds,
                      cpu_camera=signal["cpu_camera_seconds"], cpu_depth=signal["cpu_depth_seconds"])
    always = components["tco40_shared_model"] + focal_seconds
    estimates["always_tco40"] = dict(estimated_post_checkpoint_seconds=always,
                                    estimated_with_frozen_native_readout_seconds=always,
                                    gpu_peak_bytes_proxy=adapted["primary_peak_bytes"])
    for key, adapt, depth_seconds in (
        ("camera", signal["camera_adapt"], 0),
        ("camera_depth", signal["adapt"], components["cpu_depth"]),
    ):
        screening = components["cpu_camera"] + depth_seconds
        if adapt:
            primary = components["frozen_shared_model"] + screening + always
            alternate = primary + components["frozen_native_readout"]
            peak = {field: max(frozen["primary_peak_bytes"][field], adapted["primary_peak_bytes"][field])
                    for field in ("allocated", "reserved")}
        else:
            primary = frozen["supplied_scene_seconds"] + screening
            alternate = primary
            peak = frozen["supplied_peak_bytes"]
        estimates[key] = dict(estimated_post_checkpoint_seconds=primary,
                              estimated_with_frozen_native_readout_seconds=alternate,
                              gpu_peak_bytes_proxy=peak)
    return dict(components_seconds=components, estimates=estimates,
                excluded_decision_file_staging_seconds=stages["file_staging_seconds"],
                cpu_decision_process_peak_bytes=stages["process_peak_bytes"],
                cpu_decision_pre_feature_peak_bytes=stages["pre_feature_peak_bytes"])


def prediction_with_resources(path, terminal):
    value = read(terminal)
    checked_file(path / "complete.json", value["receipt_sha256"])
    prediction, source = score_prediction(path, value["receipt_sha256"], with_resources=True)
    receipt = read(path / "complete.json")
    source.update(terminal_sha256=sha(terminal), occupied_seconds=value["occupied_seconds"],
                  allocation_retries=receipt["allocation_retries"], oom_count=receipt["oom_count"],
                  completed_adam_updates=receipt["completed_adam_updates"],
                  cold_seconds=receipt["cold_seconds"], checkpoint_seconds=receipt["checkpoint_seconds"],
                  cap_mib=receipt["cap_mib"])
    return prediction, source


def cpu_worker(action, slug):
    locks = {name: Path(f"/lock/{name}") for name in LOCKS}
    row = next(row for row in read(locks["roster"])["rooms"] if row["slug"] == slug)
    staging_started = monotonic()
    packet_file = Path("/inputs/room.npz")
    frozen_path = Path("/predictions/frozen")
    checked_file(packet_file, row["input_file_sha256"])
    frozen, frozen_source = prediction_with_resources(frozen_path, Path("/lock/frozen_terminal.json"))
    common = dict(slug=slug, dataset=row["dataset"], site_group=row["site_group"],
                  input_sha256=row["input_sha256"], input_file_sha256=row["input_file_sha256"],
                  frame_ids=row["frames"], raster_hw=row["raster"], frozen=frozen_source,
                  **{f"{name}_sha256": sha(path) for name, path in locks.items()})
    output = Path("/output") / f"{slug}.json"
    if action == "decision":
        from tco_cross_view_depth_signal import evaluate_signal

        packet = load_npz(packet_file)
        if input_signature(packet) != row["input_sha256"]:
            raise ValueError(f"Model packet decoded digest differs: {slug}")
        stages = dict(file_staging_seconds=monotonic() - staging_started, pre_feature_peak_bytes=cpu_peak_rss())
        signal = evaluate_signal(frozen, packet, read(locks["threshold"]))
        stages["process_peak_bytes"] = cpu_peak_rss()
        seal(output, dict(common, signal=signal, stages=stages,
                          decided_at_utc=datetime.now(timezone.utc).isoformat()))
        return

    decision_file = Path("/lock/decision.json")
    decision = read(decision_file)
    if any(decision[key] != value for key, value in common.items()):
        raise ValueError(f"Decision does not match the scored frozen output: {slug}")
    packet, truth = model_input(packet_file, Path("/inputs/reference.npz"), row)
    adapted, adapted_source = prediction_with_resources(
        Path("/predictions/adapted"), Path("/lock/adapted_terminal.json"))
    focal_started = monotonic()
    adapted_pointmap = render(adapted, packet, "focal")
    focal_seconds = monotonic() - focal_started
    focal_cpu_peak = cpu_peak_rss()
    candidates = {
        ADAPTED: measure(adapted_pointmap, truth),
        NATIVE: measure(adapted["canonical"], truth),
    }
    signal = decision["signal"]
    record = dict(common, decision_sha256=sha(decision_file), signal=signal,
                  decided_at_utc=decision["decided_at_utc"],
                  reference_sha256=row["reference_sha256"], reference_file_sha256=row["reference_file_sha256"],
                  adapted=adapted_source, candidates=candidates,
                  timings=policy_timing(frozen_source, adapted_source, signal, focal_seconds, decision["stages"]),
                  policies=dict(camera=ADAPTED if signal["camera_adapt"] else FROZEN,
                                camera_depth=ADAPTED if signal["adapt"] else FROZEN))
    record["timings"]["cpu_focal_process_peak_bytes"] = focal_cpu_peak
    if action == "repeat-score":
        primary_file = Path("/lock/primary.json")
        primary = read(primary_file)
        if any(primary[key] != field for key, field in common.items()) or primary["signal"] != signal:
            raise ValueError(f"Repeat differs from primary decision provenance: {slug}")
        record.update(primary_score_sha256=sha(primary_file),
                      repeat_minus_primary_mm={name: {
                          endpoint: fields[endpoint] - primary["candidates"][name][endpoint]
                          for endpoint in ("accuracy_mm", "completeness_mm")
                      } for name, fields in candidates.items()})
    else:
        candidates[FROZEN] = measure(render(frozen, packet, "supplied"), truth)
        candidates[FROZEN_NATIVE] = measure(frozen["canonical"], truth)
    record["scored_at_utc"] = datetime.now(timezone.utc).isoformat()
    seal(output, record)


def verify_record(value, action, args, row, frozen, adapted, decision):
    expected = dict(slug=row["slug"], dataset=row["dataset"], site_group=row["site_group"],
                    input_sha256=row["input_sha256"], input_file_sha256=row["input_file_sha256"],
                    frame_ids=row["frames"], raster_hw=row["raster"],
                    **{f"{name}_sha256": sha(getattr(args, name)) for name in LOCKS})
    if (any(value.get(key) != field for key, field in expected.items()) or
            value["frozen"]["receipt_sha256"] != sha(frozen / "complete.json")):
        raise ValueError(f"CPU {action} provenance changed: {row['slug']}")
    candidates = {ADAPTED, NATIVE}
    if action == "score":
        candidates.update((FROZEN, FROZEN_NATIVE))
    if action != "decision" and (
        value["adapted"]["receipt_sha256"] != sha(adapted / "complete.json") or
        value["decision_sha256"] != sha(decision) or value["signal"] != read(decision)["signal"] or
        value["reference_sha256"] != row["reference_sha256"] or
        value["reference_file_sha256"] != row["reference_file_sha256"] or
        set(value["candidates"]) != candidates
    ):
        raise ValueError(f"CPU score provenance changed: {row['slug']}")
    if action == "repeat-score" and value["primary_score_sha256"] != sha(PUBLIC / "cells" / f"{row['slug']}.json"):
        raise ValueError(f"CPU repeat provenance changed: {row['slug']}")


def process_cpu(action, args, row):
    from run_tco_final_ln_local import docker_base, mount

    slug = row["slug"]
    filename = f"{slug}.json"
    frozen = model_receipt(args.scratch, row, "FrozenVGGT")
    decision = args.scratch / "decisions" / filename
    adapted = None
    primary = PUBLIC / "cells" / filename
    repeat = action == "repeat-score"
    if action != "decision":
        adapted = model_receipt(args.scratch, row, "TCO40", repeat=repeat)
        if not adapted or not frozen or not decision.is_file():
            print(f"Missing decision or matched predictions: {slug}", flush=True)
            return False
        checked_file(PUBLIC / "decisions" / filename, sha(decision))
        if repeat and not primary.is_file():
            raise ValueError(f"Repeat scorer requires a sealed primary score: {slug}")
        output = PUBLIC / ("repeat_cells" if repeat else "cells") / filename
    else:
        if not frozen:
            raise ValueError(f"Decision requires frozen predictions: {slug}")
        output = decision
    if output.is_file():
        value = read(output)
        verify_record(value, action, args, row, frozen, adapted, decision)
        if action == "decision":
            public_decision = PUBLIC / "decisions" / filename
            seal(public_decision, value)
            checked_file(public_decision, sha(output))
        return True

    temporary = args.scratch / "cpu" / action / slug
    temporary.mkdir(parents=True, exist_ok=True)
    candidate = temporary / filename
    if not candidate.is_file():
        name = f"tco-depth-{action}-{slug.replace('_', '-').lower()}"
        command = docker_base(name, gpu=False)
        position = command.index("create")
        docker = command[:position]
        command[command.index("--label") + 1] = "tco.study=tco_cross_view_depth_policy_v1"
        command[position:position + 1] = ["run", "--rm"]
        for name in LOCKS:
            command += mount(getattr(args, name), f"/lock/{name}")
        command += mount(args.prep / "model" / f"{slug}.npz", "/inputs/room.npz")
        command += mount(frozen, "/predictions/frozen") + mount(temporary, "/output", writable=True)
        command += mount(frozen.parent / "terminal.json", "/lock/frozen_terminal.json")
        if action != "decision":
            command += mount(args.prep / "reference" / f"{slug}.npz", "/inputs/reference.npz")
            command += mount(adapted, "/predictions/adapted") + mount(decision, "/lock/decision.json")
            command += mount(adapted.parent / "terminal.json", "/lock/adapted_terminal.json")
        if repeat:
            command += mount(primary, "/lock/primary.json")
        command += [IMAGE, "python", "-B", "-u", "scripts/score_tco_cross_view_depth_policy.py", action, slug]
        try:
            subprocess.run(command, check=True, timeout=1200, cwd=ROOT)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            subprocess.run([*docker, "rm", "-f", name], capture_output=True, timeout=30, check=False)
            raise
    value = read(candidate)
    verify_record(value, action, args, row, frozen, adapted, decision)
    seal(output, value)
    if action == "decision":
        public_decision = PUBLIC / "decisions" / filename
        seal(public_decision, value)
        checked_file(public_decision, sha(output))
    print(f"Sealed {action} {slug}", flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("decision", "score", "repeat-score"))
    parser.add_argument("slug")
    args = parser.parse_args()
    cpu_worker(args.action, args.slug)
