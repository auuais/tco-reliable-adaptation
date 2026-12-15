"""Score archived adapted depths under the full supplied cameras on CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np

from run_tco_cross_view_depth_policy import PREP, PUBLIC, SCRATCH, model_receipt
from run_tco_final_ln_local import docker_base, mount
from score_tco_camera_reliability_policy_noise import measure, model_input, render, score_prediction
from tco_final_ln_protocol import IMAGE, ROOT, read


METRICS = ("accuracy_mm", "completeness_mm")


def worker(normalize_depth=False):
    cell = read(Path("/lock/cell.json"))
    packet, truth = model_input(Path("/inputs/room.npz"), Path("/inputs/reference.npz"), cell)
    predictions = {}
    for stage, name in (("frozen", "FrozenSupplied"), ("adapted", "TCO40FullSupplied")):
        predicted, source = score_prediction(Path("/predictions") / stage, cell[stage]["receipt_sha256"])
        if source["prediction_sha256"] != cell[stage]["prediction_sha256"]:
            raise ValueError(f"Prediction digest mismatch for {stage}")
        predictions[name] = predicted
    frozen = predictions["FrozenSupplied"]
    adapted = predictions["TCO40FullSupplied"]
    normalization = {}
    name = "TCO40FullSupplied"
    if normalize_depth:
        frozen_depth = frozen["depth"].astype(np.float64)
        adapted_depth = adapted["depth"].astype(np.float64)
        if frozen_depth.shape != adapted_depth.shape:
            raise ValueError("Paired depth shapes differ")
        valid = (np.isfinite(frozen_depth) & (frozen_depth > 0)
                 & np.isfinite(adapted_depth) & (adapted_depth > 0))
        if not valid.any():
            raise ValueError("No paired positive finite depth")
        ratio = float(np.median(adapted_depth[valid] / frozen_depth[valid]))
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("Unobservable adapted-to-frozen depth ratio")
        normalization = dict(median_adapted_to_frozen_ratio=ratio,
                             positive_finite_paired_pixels=int(valid.sum()),
                             packet_pixels=int(valid.size))
        # The supplied readout derives its scalar gauge from prediction extrinsics.
        # Supply the frozen extrinsics so the two readouts share that scalar.
        adapted = dict(adapted, extrinsics=frozen["extrinsics"],
                       depth=(adapted_depth / ratio).astype(frozen["depth"].dtype))
        name = "TCO40NormalizedFullSupplied"
    results = {
        "FrozenSupplied": measure(render(frozen, packet, "supplied"), truth),
        name: measure(render(adapted, packet, "supplied"), truth),
    }
    replay, baseline = results["FrozenSupplied"], cell["candidates"]["FrozenSupplied"]
    if (replay["valid_points"] != baseline["valid_points"]
            or any(abs(replay[key] - baseline[key]) > 1e-4 for key in METRICS)):
        raise ValueError(f"Frozen baseline did not reproduce: {replay} vs {baseline}")
    for score in results.values():
        score.pop("seconds")
    new = results[name]
    reduction = {key: 100 * (1 - new[key] / replay[key]) for key in METRICS}
    print(json.dumps(dict(
        slug=cell["slug"], dataset=cell["dataset"], results=results, reduction_percent=reduction,
        input_file_sha256=cell["input_file_sha256"], reference_file_sha256=cell["reference_file_sha256"],
        frozen_prediction_sha256=cell["frozen"]["prediction_sha256"],
        adapted_prediction_sha256=cell["adapted"]["prediction_sha256"], **normalization,
    )))


def launch(row, prep, scratch, normalize_depth):
    slug = row["slug"]
    command = docker_base(f"tco-fixed-rig-{slug.replace('_', '-')}", gpu=False)
    pos = command.index("create")
    command[pos:pos + 1] = ["run", "--rm"]
    command += mount(PUBLIC / "cells" / f"{slug}.json", "/lock/cell.json")
    command += mount(prep / "model" / f"{slug}.npz", "/inputs/room.npz")
    command += mount(prep / "reference" / f"{slug}.npz", "/inputs/reference.npz")
    for stage, method in (("frozen", "FrozenVGGT"), ("adapted", "TCO40")):
        command += mount(model_receipt(scratch, row, method), f"/predictions/{stage}")
    command += [IMAGE, "python", "-B", "scripts/score_tco_trigger_fixed_rig.py", "--worker"]
    if normalize_depth:
        command += ["--normalize-depth"]
    proc = subprocess.run(command, check=False, cwd=ROOT, capture_output=True, text=True, timeout=600)
    if proc.returncode:
        raise RuntimeError(f"{slug}:\n{proc.stdout}\n{proc.stderr}")
    print(f"Verified frozen baseline and scored full supplied TCO40 for {slug}", flush=True)
    return json.loads(proc.stdout.splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--normalize-depth", action="store_true",
                        help="Match adapted depth to frozen depth by the packet median ratio")
    parser.add_argument("--prep", type=Path, default=PREP)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.normalize_depth)
        return
    rows = read(PUBLIC / "fresh_packets.json")["rooms"]
    triggered = []
    for row in rows:
        signal = read(PUBLIC / "cells" / f"{row['slug']}.json")["signal"]
        if signal["adapt"] and not signal["camera_adapt"]:
            triggered.append(row)
    if len(triggered) != 12:
        raise ValueError(f"Expected 12 depth-only triggers, found {len(triggered)}")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda row: launch(row, args.prep, args.scratch, args.normalize_depth), triggered))
    default_output = "trigger_normalized_fixed_rig.json" if args.normalize_depth else "trigger_fixed_rig.json"
    output = args.output or PUBLIC / default_output
    output.write_text(json.dumps(dict(image=IMAGE, rows=results), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
