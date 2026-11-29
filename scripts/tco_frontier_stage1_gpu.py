"""Prospective five-room matched-update comparison and isolated score replay on the RTX 3080."""
import argparse
from functools import partial
from pathlib import Path
import random
from unittest.mock import patch

import archive_tco_fixed_camera as archiving
import run_tco_fixed_camera_local as gpu
import score_tco_fixed_camera as scoring
from run_profiled_d1_local import host_lock
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_frontier_v1"
LEDGER = ROOT / "manifests" / (STUDY + "_stage1_gpu.json")
WORKER = ROOT / "scripts/run_tco_frontier_gpu_model.py"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = ROOT / "reports" / STUDY / "stage1_gpu"
PACKETS = ROOT / "reports/tco_fixed_camera_cache10_v1/archive/packets"
POLICY = ROOT / "manifests/tco_fixed_camera_cache10_v1.json"
INVENTORY = ROOT / "results/tco_fixed_camera_cache10_v1/archive_inventory.json"
ROOMS = ("office/seq-02", "chess/seq-03", "fire/seq-03", "courtyard", "electro")
ARMS = ("Full10", "Cache10", "Narrow")
SEEDS = (17, 117, 1017)
PINNED = ("scripts/run_tco_fixed_camera.py", "scripts/tco_two_track_hybrid.py",
          "scripts/score_tco_fixed_camera.py", "scripts/run_tco_fixed_camera_local.py",
          "scripts/run_tco_frontier_gpu_model.py")


def register():
    prior = read(POLICY)
    packets = {r["room"]: r for r in read(INVENTORY)["rooms"]}
    rng = random.Random(2026113001)
    jobs = []
    for i, seed in enumerate(SEEDS):
        for name in ROOMS:
            packet = packets[name]
            keys = ("dataset", "room", "slug", "frames", "input_sha256", "reference_sha256",
                    "reference_file_sha256", "raster")
            row = {key: packet[key] for key in keys}
            row["input_file_sha256"] = packet["model_file_sha256"]
            order = list(ARMS)
            rng.shuffle(order)
            for arm in order:
                jobs.append(dict(row, id=f'g_{row["slug"]}_{seed}_{arm}', seed=seed, steps=10,
                                 arm=arm, profile="clean", phase="clean", batch="pilot" if i == 0 else "replicate",
                                 cohort="exposed"))
    seal(LEDGER, dict(
        study=STUDY, stage="exposed_same_stack", date_kst="2026-11-30", rooms=list(ROOMS),
        arms=list(ARMS), seeds=list(SEEDS), jobs=jobs, reference_manifest_sha256=sha(POLICY),
        runtime=prior["runtime"], pins={p:sha(ROOT/p) for p in PINNED},
        evaluation=dict(retry_statuses=["timeout","interrupted","provisioning"], max_attempts=2, watchdog_seconds=1200),
        error_limits=dict(accuracy_ratio=1.05, completeness_ratio=1.05),
        primary="Supplied readout from each arm. Same ten-update Full10, matched frames, priors, seeds, source order, support and scorer.",
        secondary="Native readouts and individual rooms. Exposed rooms only. No these-room selection intervals treated as confirmation.",
        resource="CUDA-synchronized time starting from loaded CPU checkpoint through supplied reconstruction; live/reserved peak over the same deployment path.",
        denominator="Register every attempt. For each room compare median-over-seed candidate and Full10; report equal-room mean ratios, room rows, and absolute mm.",
        candidate="Narrow activates stage 11 only on the first update, freezes it and recaches, leaving stages 12-23 active throughout. Predicted camera head and original priors during adaptation.",
        scheduling="Run the first complete matched seed across rooms before the two replication seeds. Fresh jobs require a separate nominee and registration.",
        rental_compute_usd=0))


def validate_results(job, attempt):
    evidence = read(attempt / "model/complete.json")
    expected = {"Full10":[384]*10, "Cache10":[192]*10, "Narrow":[208]+[192]*9}[job["arm"]]
    if (evidence["active_counts"] != expected or evidence["camera_head_calls"] != 12
            or evidence["completed_adam_updates"] != 10 or evidence["provided_renderer_calls"] != 0):
        raise ValueError("Unexpected optimizer or camera path for " + job["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "run", "score", "score-low", "status", "archive"))
    parser.add_argument("--batch", choices=("pilot", "replicate"))
    parser.add_argument("--room", choices=ROOMS)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.command == "register":
        register()
        return
    committed(LEDGER, WORKER, Path(__file__), *[ROOT/p for p in PINNED])
    registration = read(LEDGER)
    if args.command == "archive":
        mirror = Path("E:/ResearchData/TCO/research_results")/STUDY/"stage1_gpu"
        with host_lock(), patch.multiple(archiving, MANIFEST=LEDGER, MIRROR=mirror,
                                        PRIVATE=PRIVATE, PUBLIC=PUBLIC/"stage1_gpu"):
            archiving.archive()
        return
    jobs = [j for j in registration["jobs"] if (args.batch is None or args.batch == j["batch"])
            and (args.room is None or args.room == j["room"]) and (args.arm is None or args.arm == j["arm"])]
    # The validated prior launcher/scorer use these locations as their configuration.
    with patch.multiple(gpu, MANIFEST=LEDGER, PRIVATE=PRIVATE, STUDY=STUDY, PREP=PACKETS, WORKER=WORKER):
        if args.command == "status":
            for job in jobs:
                found = gpu.attempts(job)
                receipt = found[-1] / "terminal.json" if found else None
                result = read(receipt)["status"] if receipt and receipt.exists() else "running" if found else "pending"
                print(job["id"], result)
            return
        if args.command in ("score", "score-low"):
            if args.room or args.batch or args.arm:
                parser.error("Scoring snapshots include every registered case.")
            scorer = scoring.launch
            if args.command == "score-low":
                from score_tco_frontier_low_cpu import launch_low_cpu
                scorer = partial(launch_low_cpu, private=PRIVATE, prepared=PACKETS)
            with patch.multiple(scoring, MANIFEST=LEDGER, PRIVATE=PRIVATE, PUBLIC=PUBLIC/"stage1_gpu",
                                STUDY=STUDY, PREP=PACKETS, launch=scorer):
                scoring.release()
            return
        with host_lock():
            gpu.verify_runtime(registration)
            for job in jobs:
                if (PRIVATE / "PAUSE").exists():
                    break
                status = gpu.launch(job, registration)
                if status in registration["evaluation"]["retry_statuses"]:
                    status = gpu.launch(job, registration)
                if status != "completed":
                    raise RuntimeError(f"Inspect {job['id']}: {status}")
                validate_results(job, gpu.attempts(job)[-1])


if __name__ == "__main__":
    main()
