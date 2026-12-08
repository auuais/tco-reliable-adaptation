"""Score the saved native predictions without a CUDA device or reference data on GPU."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from uuid import uuid4

from tco_final_ln_protocol import IMAGE, read, seal, sha


def score(plan_path):
    import numpy as np
    import torch
    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric
    from score_tco_frontier_confirmation_independent import independent_metric

    if torch.cuda.is_available():
        raise RuntimeError("Reference evaluator must be CPU only")
    plan = read(plan_path)
    for case in plan["cases"]:
        window = Path(case["case_dir"])
        out = Path("/scores") / case["receipt"]
        if out.exists():
            continue
        receipt = read(window/"complete.json")
        if receipt.get("readout", "native") != "native" or receipt["completed_adam_updates"] != 10:
            raise ValueError(f"Unexpected deployment: {window}")
        packet = plan["stimuli"][case["stimulus"]]
        model = Path(packet["model"])
        gt = Path(packet["reference"])
        if sha(model)!=packet["model_sha256"] or sha(gt)!=packet["reference_sha256"]:
            raise ValueError("Changed model or reference packet")
        with np.load(model, allow_pickle=False) as arrays:
            rgb = arrays["images"]
            input_id = signature(dict(rgb=rgb, poses=arrays["extrs"], intrinsics=arrays["intrs"]))
        with np.load(gt, allow_pickle=False) as arrays:
            surface, mask = arrays["pointclouds"], arrays["valid_mask"]
        with np.load(window/"prediction.npz", allow_pickle=False) as arrays:
            arrs = dict(arrays)
        if signature(arrs) != receipt["output_sha256"] or input_id != receipt["input_sha256"]:
            raise ValueError("Prediction or input arrays changed")
        measured = metric(arrs["canonical"], rgb, surface, mask, 7)
        independent = independent_metric(arrs["canonical"], rgb, surface, mask, 7)
        max_error = max(abs(measured[key]-independent[key]) for key in ("accuracy_mm", "completeness_mm"))
        seal(out, dict(case=case, model_receipt_sha256=sha(window/"complete.json"), native=measured,
                       independent=independent, largest_difference_mm=max_error))
        print(out.name, measured["accuracy_mm"], measured["completeness_mm"], max_error, flush=True)


def launch():
    from run_tco_final_ln_local import docker_base, mount
    from run_profiled_d0_local import DOCKER, ensure_stopped
    from tco_robot_stage1 import PRIVATE, ROOT, STAGE

    plan = {"stimuli": {}, "cases": []}
    name = "tco-robot-stage1-score-" + uuid4().hex[:10]
    directory = PRIVATE / "scorer" / name
    directory.mkdir(exist_ok=False, parents=True)
    out = STAGE / "scores"
    out.mkdir(exist_ok=True, parents=True)
    cmd = docker_base(name)
    cmd[cmd.index("--cpus")+1] = "1"
    for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        cmd[cmd.index(f"{setting}=3")] = f"{setting}=1"
    cmd += mount(PRIVATE, "/cases") + mount(out, "/scores", True)
    control = ROOT/".build/tco_robot_probe/model"
    if (control/"complete.json").is_file():
        cmd += mount(control, "/original-control")
        plan["cases"].append(dict(case_dir="/original-control", stimulus="drive0061",
                                  receipt="original_packed_0061.json"))
    for stimulus, packet in read(STAGE/"inputs.json").items():
        plan["stimuli"][stimulus] = dict(packet)
        for kind in ("model", "reference"):
            src = Path(packet[kind])
            dst = f"/packets/{stimulus}-{kind}.npz"
            cmd += mount(src, dst)
            plan["stimuli"][stimulus][kind] = dst
    for completed in sorted(PRIVATE.glob("*/windows/*/complete.json")):
        receipt = read(completed)
        if receipt["role"] != "timed":
            continue
        relative = completed.parent.relative_to(PRIVATE)
        plan["cases"].append(dict(case_dir="/cases/"+relative.as_posix(), stimulus=receipt["stimulus"],
                                  receipt=f"{relative.parts[0]}_{relative.parts[-1]}.json"))
    seal(directory/"plan.json", plan)
    cmd += mount(directory/"plan.json", "/plan.json")
    cmd += [IMAGE, "python", "-u", "scripts/tco_robot_stage1_score.py", "--inside", "/plan.json"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    seal(directory/"start.json", dict(container=name, cpu_quota=1, thread_limit=1,
                                      started=datetime.now(timezone.utc).isoformat()))
    try:
        with (directory/"scorer.log").open("wb") as log:
            subprocess.run(DOCKER+["start", "-a", name], check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=100 + len(plan["cases"])*240)
    finally:
        ensure_stopped(name)
        seal(directory/"end.json", dict(ended=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", type=Path)
    args = parser.parse_args()
    if args.inside:
        score(args.inside)
    else:
        launch()
