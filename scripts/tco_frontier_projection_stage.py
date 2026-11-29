"""Register, run and verify the full-scope frozen-projection storage experiment."""
import argparse
from pathlib import Path
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
import score_tco_fixed_camera as scoring
import tco_frontier_stage1_gpu as screen
from run_profiled_d1_local import host_lock
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_frontier_projection_v1"
PUBLIC = ROOT / "results/tco_frontier_v1/projection"
PRIVATE = ROOT / "reports/tco_frontier_v1/projection"
REGISTER = ROOT / "manifests" / (STUDY + ".json")
WORKER = ROOT / "scripts/run_tco_frontier_projection_model.py"
PINS = ("scripts/run_tco_frontier_projection_model.py", "scripts/tco_frontier_projection.py",
        "scripts/check_tco_frontier_projection_cpu.py", "scripts/tco_frontier_projection_stage.py",
        "scripts/run_tco_fixed_camera.py", "scripts/run_tco_two_track_a.py", "scripts/tco_two_track_hybrid.py",
        "scripts/tco_frozen_prefix.py", "scripts/score_tco_fixed_camera.py", "scripts/run_tco_fixed_camera_local.py",
        "scripts/tco_frontier_stage1_gpu.py")


def register():
    source = read(screen.LEDGER)
    controls = [j for j in source["jobs"] if j["arm"] == "Full10"]
    office = next(j for j in controls if j["room"] == "office/seq-02" and j["seed"] == 17)
    jobs = []

    def add(control, arm, batch):
        engineering = batch == "engineering"
        row = dict(control, id=f'{batch}_{control["slug"]}_{control["seed"]}_{arm}', arm=arm,
                   steps=2 if engineering else 10, batch=batch, phase="engineering" if engineering else "clean",
                   profile="fixed" if engineering else "clean")
        if engineering:
            row["qualification_saved_on_cpu"] = True
        jobs.append(row)

    for arm in ("Full10", "Packed10", "PackedDirect10"):
        add(office, arm, "engineering")
    for c in controls:
        batch = "pilot" if c["seed"] == 17 else "replication"
        if batch == "pilot" and c["room"] in ("courtyard", "office/seq-02"):
            add(c, "Packed10", batch)
        add(c, "PackedDirect10", batch)
    seal(REGISTER, dict(study=STUDY, jobs=jobs, runtime=source["runtime"], evaluation=source["evaluation"],
        preflight_correction="Original registration 7bef3ba. Before the first numeric fixture or GPU result, explicitly load the pinned LoRA source to avoid a host Python namespace collision and observe requires_grad/autocast on two representative linears during the untimed GPU qualification only.",
        controls=screen.LEDGER.relative_to(ROOT).as_posix(), controls_sha256=sha(screen.LEDGER),
        pins={n:sha(ROOT/n) for n in PINS}, rental_compute_usd=0,
        hypotheses=["For frozen linears always consumed by native BF16 autocast, resident BF16 stores exactly the operand used by the ordinary GEMM. Keep unrelated parameters, the 384 rank-four LoRA factors and Adam state at native precision.",
                    "The upstream flag-restoration loop traverses the full parameter tree per frozen parameter. Keeping direct references before that loop should save CPU wall time without changing flags, ordinary predictions or gradients."],
        engineering="CPU compare checkpoint coefficients, signed LoRA and input adjoints, Adam and scope guards. Then compare deterministic same-seed signed probes for both updates, all 384 LoRA gradients, all final factors, both cameras and point maps exactly on the actual 3080. The surrogate is qualification only. Do not evaluate scene results if it fails.",
        pilot="Only after engineering passes. Compare the matched Stage-1 ten-update ordinary control for each room/seed. Report both native and supplied readouts. Reuse the same camera priors, version, source order and support. Packed10 is the causal ablation on Office and Courtyard.",
        replication="Compare PackedDirect10 at the two additional registered seeds if pilot mean equal-room ratios for both errors ≤1.05 and paired scene time and allocated memory ratios <1; report all rooms and failures. Exposed comparisons are development signals.",
        fresh="Nomination and independently locked fresh scenes belong to the broader frontier study. Frozen candidate must retain both 5% limits and both measured resource benefits." ))


def qualify(reg):
    import numpy as np
    jobs = [j for j in reg["jobs"] if j["batch"] == "engineering"]
    comparisons = []
    anchor = None
    for j in jobs:
        directory, terminal = gpu.terminal_rows(j)[-1]
        if terminal["status"] != "completed":
            raise ValueError("Incomplete qualification")
        model = directory / "model"
        evidence = read(model / "complete.json")
        if (sha(model/"fixed_signed_gradients.npz") != evidence["fixed_signed_gradients_sha256"]
                or sha(model/"prediction.npz") != evidence["predictions_sha256"]
                or len(evidence["lora_initial_sha256"]) != 384 or evidence["active_counts"] != [384,384]):
            raise ValueError("Incomplete or altered signed evidence")
        if anchor is None:
            anchor = (model, evidence)
        equal = dict()
        for name in ("prediction.npz", "fixed_signed_gradients.npz"):
            with np.load(anchor[0]/name,allow_pickle=False) as a, np.load(model/name,allow_pickle=False) as b:
                if set(a.files)!=set(b.files) or name.startswith("fixed") and any(
                        sum(k.startswith(prefix) for k in a.files)!=384 for prefix in ("grad/1/","grad/2/","final/")):
                    raise ValueError("Mismatched tensor inventory")
                equal[name] = sum(np.array_equal(a[key], b[key]) for key in a.files)
                equal[name+"_total"] = len(a.files)
        identity = all(anchor[1][key] == evidence[key] for key in
                       ("lora_initial_sha256", "losses", "view_permutations", "adam_state_counts"))
        ok = identity and all(equal[n] == equal[n+"_total"] for n in ("prediction.npz","fixed_signed_gradients.npz"))
        comparisons.append(dict(arm=j["arm"], passed=ok, matched_fields=identity, arrays=equal,
                                receipt_sha256=sha(model/"complete.json")))
    out = dict(registration_sha256=sha(REGISTER), passed=all(c["passed"] for c in comparisons), cases=comparisons)
    seal(PUBLIC/"gpu_qualification.json", out)
    return out["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register","status","run","qualify","score"))
    parser.add_argument("--batch", choices=("engineering","pilot","replication"))
    parser.add_argument("--room", choices=screen.ROOMS)
    args = parser.parse_args()
    if args.command=="register":
        return register()
    reg = read(REGISTER)
    committed(REGISTER, *[ROOT/p for p in PINS])
    if sha(screen.LEDGER) != reg["controls_sha256"] or any(sha(ROOT / n) != v for n,v in reg["pins"].items()):
        raise ValueError("An engineering source or comparator registration changed")
    with patch.multiple(gpu, MANIFEST=REGISTER, PRIVATE=PRIVATE, STUDY=STUDY, PREP=screen.PACKETS, WORKER=WORKER):
        if args.command=="qualify":
            if not qualify(reg):
                raise RuntimeError("GPU arithmetic qualification failed")
            return
        if args.command=="score":
            # Call after all selected clean endpoints and close the ledger only at release.
            with patch.multiple(scoring, MANIFEST=REGISTER, PRIVATE=PRIVATE, PUBLIC=PUBLIC,
                                STUDY=STUDY, PREP=screen.PACKETS):
                return scoring.release()
        jobs = [j for j in reg["jobs"] if (args.batch is None or j["batch"]==args.batch)
                and (args.room is None or j["room"]==args.room)]
        if args.command=="status":
            for j in jobs:
                rows=gpu.terminal_rows(j) if not gpu.attempts(j) or (gpu.attempts(j)[-1]/"terminal.json").exists() else []
                print(j["id"], rows[-1][1]["status"] if rows else "pending_or_running")
            return
        if not args.batch:
            parser.error("--batch is required to run")
        if not read(PUBLIC/"cpu_qualification.json")["passed"]:
            raise ValueError("CPU projection qualification failed")
        if args.batch!="engineering" and not read(PUBLIC/"gpu_qualification.json")["passed"]:
            raise ValueError("Qualify GPU gradients before the clean run")
        if args.batch=="replication" and not read(PUBLIC/"pilot_decision.json")["advance"]:
            raise ValueError("Replication requires a successful prospective pilot")
        with host_lock():
            gpu.verify_runtime(reg)
            for j in jobs:
                if (PRIVATE/"PAUSE").exists():
                    break
                status = gpu.launch(j, reg)
                if status in reg["evaluation"]["retry_statuses"]:
                    status = gpu.launch(j, reg)
                if status != "completed":
                    raise RuntimeError(f"Inspect {j['id']}: {status}")


if __name__ == "__main__":
    main()
