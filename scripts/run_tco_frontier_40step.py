"""Register or execute the paired local five-room forty-update horizon study."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
import tco_frontier_stage1_gpu as first
from run_profiled_d1_local import host_lock
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_40step_worker import ARMS, STEPS
from tco_frontier_depth_storage_clean import quiescent


STUDY = "tco_frontier_40step_v1"
REGISTER = ROOT / "manifests/tco_frontier_40step_jobs.json"
PROTOCOL = ROOT / "docs/TCO_FRONTIER_FORTY_STEP_TRANSFER.md"
WORKER = ROOT / "scripts/tco_frontier_40step_worker.py"
PRIVATE = first.PRIVATE.parent / "forty_step"
PUBLIC = first.PUBLIC / "forty_step"
ROOMS = ("courtyard", "electro", "office/seq-02", "chess/seq-03", "fire/seq-03")
SEEDS = (17, 117, 1017)
STORAGE = ROOT / "manifests/tco_frontier_depth_storage_v1.json"
QUAL = first.PUBLIC / "depth_storage/gpu_qualification.json"
PINS = (
    PROTOCOL, first.LEDGER, STORAGE, QUAL, Path(__file__), WORKER,
    *[ROOT / "scripts" / name for name in (
        "run_tco_fixed_camera.py", "run_tco_fixed_camera_local.py", "tco_two_track_hybrid.py",
        "tco_frontier_projection.py", "tco_frontier_depth_storage.py", "tco_fixed_camera_policy.py",
        "tco_frozen_prefix.py", "run_tco_final_ln_model.py", "run_tco_frozen_prefix.py",
        "tco_frontier_depth_storage_clean.py", "run_tco_final_ln_local.py", "score_tco_fixed_camera.py",
    )], ROOT / "configs/7scenes_baseline.yaml",
)


def registration():
    ordinary, storage, qual = read(first.LEDGER), read(STORAGE), read(QUAL)
    if not qual["passed"] or qual["registration_sha256"] != sha(STORAGE):
        raise ValueError("The source-storage method has not passed the original signed GPU qualification")
    if ordinary["runtime"] != storage["runtime"] or ordinary["runtime"]["cap_mib"] != 8960:
        raise ValueError("The ten-update arms used different runtime presets")
    baseline = {(j["room"], j["seed"]): j for j in ordinary["jobs"] if j["arm"] == "Full10"}
    compound = {(j["room"], j["seed"]): j for j in storage["jobs"] if j["arm"] == "PackedStorage10"}
    keys = {(room, seed) for room in ROOMS for seed in SEEDS}
    if set(baseline) != keys or set(compound) != keys:
        raise ValueError("Original fifteen paired room/seed identities differ")
    identity = ("dataset", "room", "slug", "seed", "frames", "raster", "input_sha256",
                "input_file_sha256", "reference_sha256", "reference_file_sha256", "profile", "phase", "cohort")
    pins = {p.relative_to(ROOT).as_posix(): sha(p) for p in PINS}
    preset = dict(steps=STEPS, learning_rate=0.0003, lora_rank=4, lora_alpha=16, dropout=0,
                  five_views=True, adapter_tensors=384, optimizer="Adam", camera="predicted during adaptation",
                  readouts=["native", "supplied"], primary_readout="supplied", input_shape="registered native raster",
                  placement_and_optimizer_path="Full10 with steps=40", source_policy="original seeded CUDA randperm",
                  gpu_sha256=sha(WORKER), runtime=ordinary["runtime"])
    fingerprint = hashlib.sha256(json.dumps(preset, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    jobs = []
    for seed_index, seed in enumerate(SEEDS):
        for room_index, room in enumerate(ROOMS):
            native = baseline[room, seed]
            earlier = compound[room, seed]
            if any(native[k] != earlier[k] for k in identity):
                raise ValueError(f"Original inputs or metadata mismatch for {room} seed {seed}")
            first_arm = (room_index + seed_index) % 2
            for arm in (ARMS[first_arm], ARMS[1 - first_arm]):
                row = {k: native[k] for k in identity}
                jobs.append(dict(row, id=f"forty_{native['slug']}_{seed}_{arm}", arm=arm, steps=STEPS,
                                 batch="pilot" if seed_index == 0 else "replication",
                                 original_10_id=(native if arm == "Full40" else earlier)["id"],
                                 paired_preset_sha256=fingerprint, model_worker_sha256=sha(WORKER)))
    return dict(study=STUDY, protocol=PROTOCOL.relative_to(ROOT).as_posix(), protocol_sha256=sha(PROTOCOL),
                jobs=jobs, arms=list(ARMS), seeds=list(SEEDS), rooms=list(ROOMS), paired_preset=preset,
                paired_preset_sha256=fingerprint, pins=pins, runtime=ordinary["runtime"],
                evaluation=dict(watchdog_seconds=3600, max_attempts=1, retry_statuses=[]),
                continuation="All 30 registered cases regardless of interim error or resource results.",
                quality_limits=dict(accuracy_ratio=1.05, completeness_ratio=1.05), rental_compute_usd=0)


def verify():
    committed(REGISTER, *PINS)
    live = read(REGISTER)
    if live != registration():
        raise ValueError("The published roster and current preset or implementation differ")
    return live


def show_status(reg):
    rows = Counter()
    for j in reg["jobs"]:
        found = gpu.attempts(j)
        if found and not (found[-1] / "terminal.json").is_file():
            rows["in_progress"] += 1
        else:
            attempts = gpu.terminal_rows(j)
            rows[attempts[-1][1]["status"] if attempts else "pending"] += 1
    print(dict(rows))


def run(reg, limit, batch):
    with host_lock():
        gpu.verify_runtime(reg)
        started = 0
        for j in reg["jobs"]:
            previous = gpu.terminal_rows(j)
            if previous:
                if len(previous) != 1 or previous[0][1]["status"] not in ("completed", "timeout", "oom"):
                    raise RuntimeError(f"Inspect existing unexpected terminal for {j['id']} before proceeding")
                continue
            if batch and j["batch"] != batch:
                if batch == "replication" and j["batch"] == "pilot":
                    raise RuntimeError("The registered first-seed block still has pending cases")
                continue
            if (PRIVATE / "PAUSE").exists() or (limit is not None and started >= limit):
                break
            quiet = quiescent()
            seal(PRIVATE / "quiet" / (j["id"] + ".json"), dict(id=j["id"], services=quiet,
                 study=STUDY, registration_sha256=sha(REGISTER), worker_sha256=sha(WORKER)))
            status = gpu.launch(j, reg)
            started += 1
            if status not in ("completed", "timeout", "oom"):
                raise RuntimeError(f"Inspect {j['id']}: {status}. Its attempt remains on record.")
            if status == "completed":
                attempt, _ = gpu.terminal_rows(j)[0]
                v = read(attempt / "model/complete.json")
                if any(v[k] != j[k] for k in j):
                    raise ValueError("Final receipt does not preserve registered forty-update identity")
            print(f"{j['id']} {status}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "verify", "status", "run"))
    parser.add_argument("--batch", choices=("pilot", "replication"))
    parser.add_argument("--limit", type=int, help="Maximum new terminal opportunities in the registered order")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.command == "register":
        seal(REGISTER, registration())
        return
    reg = verify()
    if args.command == "verify":
        print(f"Verified {len(reg['jobs'])} cases, {len(reg['jobs']) // 2} pairs, register {sha(REGISTER)}")
        return
    with patch.multiple(gpu, MANIFEST=REGISTER, PRIVATE=PRIVATE, STUDY=STUDY, PREP=first.PACKETS, WORKER=WORKER):
        if args.command == "status":
            show_status(reg)
        else:
            run(reg, args.limit, args.batch)


if __name__ == "__main__":
    main()
