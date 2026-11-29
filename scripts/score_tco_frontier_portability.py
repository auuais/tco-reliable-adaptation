"""Seal all four returned outcomes, then evaluate their surfaces locally on CPU."""
import argparse
import math
from pathlib import Path
import subprocess
from uuid import uuid4

from run_tco_frontier_portability import ALLOCATOR, CAP, DEVICES, KERNEL, WEIGHTS, WRAPPERS
from tco_final_ln_protocol import ROOT, IMAGE, read, seal, sha


PLAN = ROOT / "manifests/tco_frontier_portability_v1.json"
RETURNED = ROOT / "reports/tco_frontier_v1/portability/returned"
PUBLIC = ROOT / "results/tco_frontier_v1/portability"


def jobs():
    manifests = {"Full10": "tco_frontier_v1_stage1_gpu.json", "PackedStorage10": "tco_frontier_depth_storage_v1.json"}
    result = []
    for room, seed, arm in read(PLAN)["cases"]:
        ledger = read(PLAN.parent / manifests[arm])
        job, = [j for j in ledger["jobs"] if (j["room"], j["seed"], j["arm"], j["profile"]) == (room, seed, arm, "clean")]
        result.append(job)
    return result


def outcome(directory, case, job):
    success = directory / "complete.json"
    failure = directory / "failed.json"
    if success.exists() == failure.exists():
        raise ValueError(f"Expected exactly one terminal outcome for case {case}")
    if failure.exists():
        record = read(failure)
        if (record.get("id") != job["id"] or record.get("case_number") != case or
                record.get("status") not in ("timeout", "oom", "error", "not_run") or
                not isinstance(record.get("reason"), str) or not record["reason"].strip()):
            raise ValueError(f"Incomplete failure record for case {case}")
        return dict(case=case, id=job["id"], status=record["status"], terminal_sha256=sha(failure))
    record = read(success)
    hw, runtime = record.get("hardware_control", {}), record.get("runtime", {})
    device = runtime.get("gpu")
    if (device not in DEVICES or hw.get("model") != device or hw.get("plan_sha256") != sha(PLAN) or
            hw.get("case_number") != case or hw.get("gsplat_python_sha256") != WRAPPERS or
            hw.get("compiled_renderer_sha256") != KERNEL or hw.get("checkpoint_sha256") != WEIGHTS or
            runtime.get("allocator") != ALLOCATOR or runtime.get("gsplat_sha256") != KERNEL or
            runtime.get("torch") != "2.7.1+cu128" or runtime.get("cuda") != "12.8" or
            "rental_compute_usd" not in record or record["rental_compute_usd"] is not None or
            record["cuda_device_total"] <= 20 * 2**30 or record["cap_bytes"] != CAP):
        raise ValueError(f"Wrong rental hardware, runtime or provenance in case {case}")
    if (any(record.get(k) != v for k, v in job.items()) or record["completed_adam_updates"] != 10 or
            record["active_counts"] != [384] * 10 or record["camera_head_calls"] != 12 or record["lora_lr"] != 0.0003):
        raise ValueError(f"Wrong optimizer or inputs in case {case}")
    if job["arm"] == "PackedStorage10" and (len(record["depth_storage_tapes"]) != 10 or
            record["packed_projections"]["fp32_factors_reinitialized"] != 384):
        raise ValueError("Compound optimizer/storage path was not recorded")
    hashes = {}
    for key, name in (("predictions_sha256", "prediction.npz"), ("readouts_sha256", "readouts.npz")):
        hashes[key] = sha(directory / name)
        if hashes[key] != record[key]:
            raise ValueError(f"Changed {name} in case {case}")
    return dict(case=case, id=job["id"], status="completed", device=device, terminal_sha256=sha(success), **hashes)


def inventory(returned):
    cases = [outcome(returned / j["id"], i, j) for i, j in enumerate(jobs(), 1)]
    if len({c["device"] for c in cases if c["status"] == "completed"}) > 1:
        raise ValueError("These paired controls require a single rental GPU model")
    return dict(protocol_sha256=sha(PLAN), cases=cases)


def score(returned, prepared, sealed):
    import numpy as np
    import torch
    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric

    if torch.cuda.is_available() or read(sealed) != inventory(returned):
        raise ValueError("Scoring requires CPU isolation and the exact four sealed outcomes")
    rows = []
    for case, job in zip(read(sealed)["cases"], jobs()):
        row = dict(case, room=job["room"], seed=job["seed"], arm=job["arm"])
        rows.append(row)
        if case["status"] != "completed":
            continue
        directory = returned / job["id"]
        model = prepared / "model" / (job["slug"] + ".npz")
        reference = prepared / "reference" / model.name
        if sha(model) != job["input_file_sha256"] or sha(reference) != job["reference_file_sha256"]:
            raise ValueError("The registered local model input or reference changed")
        with np.load(model, allow_pickle=False) as packet, np.load(reference, allow_pickle=False) as truth:
            images, mask, surface = packet["images"], truth["valid_mask"], truth["pointclouds"]
            if (signature(dict(rgb=images, poses=packet["extrs"], intrinsics=packet["intrs"])) != job["input_sha256"]
                    or signature(dict(surface=surface, mask=mask)) != job["reference_sha256"]):
                raise ValueError("Decoded local inputs or reference differ")
        receipt = read(directory / "complete.json")
        readings = {}
        with np.load(directory / "readouts.npz", allow_pickle=False) as arrays:
            if signature(dict(arrays)) != receipt["readouts_array_sha256"]:
                raise ValueError("Decoded diagnostic prediction differs")
            for name, prefix in (("native", ""), ("supplied", "supplied_")):
                geom = metric(arrays["canonical_" + name], images, surface, mask, job["seed"])
                del geom["scoring_seconds"]
                seconds, live, reserved = (receipt[prefix + key] for key in ("scene_seconds", "peak_allocated", "peak_reserved"))
                if not (math.isfinite(seconds) and seconds > 0 and 0 < live <= CAP and live <= reserved):
                    raise ValueError("Invalid synchronized scene timing or GPU memory readings")
                readings[name] = dict(geom, scene_seconds=seconds, peak_live_bytes=live, peak_reserved_bytes=reserved)
        row.update(readouts=readings, allocator_retries=receipt["allocation_retries"],
                   view_permutations=receipt["view_permutations"])
    pairs = {}
    for room in sorted({j["room"] for j in jobs()}):
        base, alt = sorted((r for r in rows if r["room"] == room), key=lambda r: r["arm"])
        if base["status"] != "completed" or alt["status"] != "completed":
            pairs[room] = dict(complete=False, ordinary_status=base["status"], compound_status=alt["status"])
            continue
        if base["view_permutations"] != alt["view_permutations"]:
            raise ValueError("Renderer used different source schedules in the paired runs")
        ratios = {}
        for name in ("supplied", "native"):
            b, a = base["readouts"][name], alt["readouts"][name]
            if b["valid_points"] != a["valid_points"] or b["protocol"] != a["protocol"]:
                raise ValueError("Unequal surface supports or scoring protocols")
            ratios[name] = dict(accuracy_ratio=a["accuracy_mm"]/b["accuracy_mm"],
                                completeness_ratio=a["completeness_mm"]/b["completeness_mm"],
                                speedup=b["scene_seconds"]/a["scene_seconds"],
                                peak_live_saving_fraction=1-a["peak_live_bytes"]/b["peak_live_bytes"])
        pairs[room] = dict(complete=True, **ratios)
    return dict(protocol_sha256=sha(PLAN), return_seal_sha256=sha(sealed), rows=rows,
                paired_compound_vs_standard=pairs, cost_source="Separate provider billing receipt")


def launch():
    from run_profiled_d0_local import DOCKER
    from run_tco_final_ln_local import docker_base, mount
    from tco_frontier_stage1_gpu import PACKETS

    name = "tco-portability-score-" + uuid4().hex[:12]
    cmd = docker_base(name)
    cmd[cmd.index("create")] = "run"
    cmd.insert(cmd.index("run") + 1, "--rm")
    cmd[cmd.index("--label") + 1] = "tco.study=tco_frontier_portability_v1"
    cmd += mount(RETURNED, "/returned") + mount(PACKETS, "/prepared")
    cmd += mount(PLAN.parent, "/workspace/manifests") + mount(PUBLIC, "/scores", True)
    try:
        subprocess.run(cmd + [IMAGE, "python", "-B", "scripts/score_tco_frontier_portability.py", "inside"],
                       check=True, timeout=1800)
    finally:
        subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "score", "inside"))
    action = parser.parse_args().action
    if action == "seal":
        seal(PUBLIC / "returned.json", inventory(RETURNED))
    elif action == "score":
        from run_tco_two_track_a_local import committed
        committed(PUBLIC / "returned.json", Path(__file__), PLAN)
        launch()
    else:
        seal(Path("/scores/surface.json"), score(Path("/returned"), Path("/prepared"), Path("/scores/returned.json")))
