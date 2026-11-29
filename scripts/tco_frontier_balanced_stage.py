"""Materialize and run paired, renderer-source-balanced ten-update ablations on exposed data."""
import argparse
from random import Random
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
import score_tco_fixed_camera as scoring
import tco_frontier_stage1_gpu as first
from run_profiled_d1_local import host_lock
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_source_schedule import balanced_sources


DESIGN = ROOT / "manifests/tco_frontier_balanced_sources_v1.json"
REGISTER = ROOT / "manifests/tco_frontier_balanced_jobs_v1.json"
PRIVATE = first.PRIVATE.parent / "balanced"
PUBLIC = first.PUBLIC / "balanced"
WORKER = ROOT / "scripts/run_tco_frontier_balanced_model.py"
PINS = [WORKER, ROOT / "scripts/tco_frontier_source_schedule.py", ROOT / "scripts/run_tco_fixed_camera.py",
        ROOT / "scripts/tco_two_track_hybrid.py", ROOT / "scripts/score_tco_fixed_camera.py"]


def register():
    design, original = read(DESIGN), read(first.LEDGER)
    controls = {(j["room"],j["seed"]):j for j in original["jobs"] if j["arm"] == "Full10"}
    jobs = []
    rng = Random(2026113003)
    for seed in design["seeds"]:
        for room in design["pilot_rooms"]:
            orig = controls[room,seed]
            for arm in rng.sample(["BalancedCache10","BalancedFull10"], 2):
                jobs.append(dict(orig, arm=arm, id=f'b_{orig["slug"]}_{seed}_{arm}'))
    seal(REGISTER, dict(study="tco_frontier_balanced_v1", design_sha256=sha(DESIGN), stage1_sha256=sha(first.LEDGER),
                        jobs=jobs, runtime=original["runtime"], evaluation=original["evaluation"],
                        pins={p.relative_to(ROOT).as_posix():sha(p) for p in PINS}, rental_usd=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register","run","score"))
    p.add_argument("--batch", choices=("pilot","replicate"))
    p.add_argument("--room")
    args = p.parse_args()
    if args.action == "register":
        return register()
    reg = read(REGISTER)
    committed(DESIGN, REGISTER, *PINS)
    if (reg["design_sha256"] != sha(DESIGN) or reg["stage1_sha256"] != sha(first.LEDGER)
            or any(sha(ROOT/k) != v for k,v in reg["pins"].items())):
        raise ValueError("Registered method or matched control changed")
    with patch.multiple(gpu, MANIFEST=REGISTER, PRIVATE=PRIVATE, STUDY=reg["study"], PREP=first.PACKETS, WORKER=WORKER):
        if args.action == "score":
            with patch.multiple(scoring, MANIFEST=REGISTER, PRIVATE=PRIVATE, PUBLIC=PUBLIC, STUDY=reg["study"], PREP=first.PACKETS):
                return scoring.release()
        if args.batch is None:
            p.error("Choose a registered batch")
        jobs = [j for j in reg["jobs"] if j["batch"] == args.batch and (not args.room or j["room"] == args.room)]
        if not jobs:
            p.error("No matching registered jobs")
        with host_lock():
            gpu.verify_runtime(reg)
            for j in jobs:
                status = gpu.launch(j, reg)
                if status in reg["evaluation"]["retry_statuses"]:
                    status = gpu.launch(j, reg)
                if status != "completed":
                    raise RuntimeError(f"Inspect {j['id']}: {status}")
                evidence = read(gpu.attempts(j)[-1] / "model/complete.json")
                factors = 384 if j["arm"] == "BalancedFull10" else 192
                if (evidence["renderer_sources"] != balanced_sources(j["seed"]) or evidence["active_counts"] != [factors]*10
                        or evidence["completed_adam_updates"] != 10 or evidence["camera_head_calls"] != 12):
                    raise ValueError("Active tensors, cameras or source schedule differs")


if __name__ == "__main__":
    main()
