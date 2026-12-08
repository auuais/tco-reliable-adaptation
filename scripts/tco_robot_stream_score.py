"""Score a completed stream replay using the existing evaluator in a CPU-only container."""

import argparse
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np

from run_profiled_d0_local import DOCKER, ensure_stopped
from run_tco_final_ln_local import docker_base, mount
from score_tco_fixed_camera import metric
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha
from tco_robot_stream import array_signature


def score(attempt, packets, out):
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("Evaluation requires CPU-only reference access")
    torch.set_num_threads(1)
    by_slug = {packet["job"]["slug"]: (key, packet) for key, packet in packets.items()}
    rows = []
    for path in sorted(attempt.glob("block_*.json")):
        block = read(path)
        for row in block["windows"]:
            key, packet = by_slug[row["slug"]]
            source, reference = [Path(f"/packets/{key}-{kind}.npz") for kind in ("model", "reference")]
            if sha(source) != packet["model_sha256"] or sha(reference) != packet["reference_sha256"]:
                raise ValueError("Evaluation input or reference differs from Stage 1")
            with np.load(source, allow_pickle=False) as rgb, np.load(reference, allow_pickle=False) as gt:
                images, surface, mask = rgb["images"], gt["pointclouds"], gt["valid_mask"]
            with np.load(attempt / f"{path.stem}_{row['slug']}.npz", allow_pickle=False) as prediction:
                canonical = prediction["canonical"]
            if array_signature(dict(canonical=canonical)) != row["native_map_sha256"]:
                raise ValueError("Saved CPU-ready map changed")
            rows.append(dict(block=block["block"], policy=block["policy"], slug=row["slug"],
                             output_sha256=row["native_map_sha256"], **metric(canonical, images, surface, mask, 7)))
    if len(rows) != 12:
        raise ValueError("Expected all twelve timed maps")
    seal(out, dict(rows=rows))


def launch(attempt, out):
    attempt, out = attempt.resolve(), out.resolve()
    if out.exists() or not (attempt / "complete.json").is_file():
        raise ValueError("A complete replay and new scores path are required")
    registry = ROOT / "results/tco_robot_latency_v1/stage1/inputs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    name = "tco-robot-stream-score-" + uuid4().hex[:12]
    cmd = docker_base(name) + mount(attempt, "/case") + mount(registry, "/inputs.json")
    cmd[cmd.index("--cpus") + 1] = "1"
    for environment in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        cmd[cmd.index(f"{environment}=3")] = f"{environment}=1"
    cmd += mount(out.parent, "/scoring", writable=True)
    for key, packet in read(registry).items():
        for kind in ("model", "reference"):
            cmd += mount(Path(packet[kind]), f"/packets/{key}-{kind}.npz")
    cmd += [IMAGE, "python", "-Bu", "scripts/tco_robot_stream_score.py", "--inside", "--attempt", "/case",
            "--out", f"/scoring/{out.name}"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    try:
        subprocess.run(DOCKER + ["start", "-a", name], check=True, timeout=1000)
    finally:
        ensure_stopped(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inside", action="store_true")
    args = parser.parse_args()
    if args.inside:
        score(args.attempt, read(Path("/inputs.json")), args.out)
    else:
        launch(args.attempt, args.out)
