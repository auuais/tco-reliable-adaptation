"""CUDA-only arithmetic check of the upstream TCO pose prior on 16 locked rigs.

Use the checkout of third_party/TCO at 65387333877723cf99086f7f29089379dd50c59a.
Load only W2C poses from model packets. Hold the candidate at the FP64 relative
rig and change the world origin of the supplied poses. No model or optimizer
is run. This tests the loss arithmetic, not its effect on reconstruction.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_cross_view_depth_policy_v1"
ROSTER = ROOT / "results" / STUDY / "fresh_packets.json"
OUTPUT = ROOT / "results/research_audit_2026_12_16/pose_origin.json"
TCO = ROOT / "third_party/TCO"
sys.path.insert(0, str(TCO))
from constraints import direct_pose_energy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def loss(gt, candidate, dtype, mixed):
    # Observe the values and dtypes inside the actual upstream implementation.
    captured = {}

    def observe(frame, event, arg):
        if event == "return" and frame.f_code is direct_pose_energy.__code__ and arg is not None:
            for name in ("gt_extrinsics", "gt_poses", "RtR", "trace", "t_gt"):
                captured[name] = frame.f_locals[name]

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
            rotation, translation = direct_pose_energy(
                candidate.to(dtype), gt.to(dtype), rot_loss_type="angle", trans_loss_type="normed_l1",
                canonicalize_to_first_view=True, pose_type="abs")
    finally:
        sys.setprofile(previous)
    types = {name: str(value.dtype).split(".")[-1] for name, value in captured.items()}
    return captured["t_gt"].double(), float(rotation), float(translation), types


def max_mm(delta):
    return round(1000 * float(torch.linalg.vector_norm(delta, dim=-1).max()), 6)


def probe(path, row, dtypes):
    if sha(path) != row["input_file_sha256"]:
        raise ValueError(f"Input SHA-256 mismatch for {row['slug']}")
    with np.load(path, allow_pickle=False) as packet:
        extr = packet["extrs"]
    if extr.shape != (5, 3, 4) or extr.dtype != np.float32 or not np.isfinite(extr).all():
        raise ValueError(f"Unexpected input poses for {row['slug']}")
    # Upstream receives the original FP32 W2C. Construct a fixed C2W candidate
    # in camera 0 coordinates independently, without using any depth data.
    world = np.tile(np.eye(4), (5, 1, 1))
    world[:, :3] = extr
    candidate = torch.from_numpy(world[:1] @ np.linalg.inv(world)).cuda().unsqueeze(0)
    gt = torch.from_numpy(extr).cuda().unsqueeze(0).double()
    shifted = gt.clone()
    shifted[..., 3] += gt[..., :3].sum(dim=-1)  # x' = x - (1, 1, 1), t' = t + R (1, 1, 1)
    record = dict(slug=row["slug"], input_file_sha256=row["input_file_sha256"])
    for mode, dtype in (("fp64", torch.float64), ("fp32", torch.float32), ("bf16_autocast", torch.float32)):
        target, rot, trans, types = loss(gt, candidate, dtype, mode == "bf16_autocast")
        moved, _, moved_trans, moved_types = loss(shifted, candidate, dtype, mode == "bf16_autocast")
        if types != moved_types or types != dtypes.setdefault(mode, types):
            raise ValueError(f"Inconsistent loss dtypes for {mode}")
        if mode == "fp64":
            reference = target
        record[mode] = dict(first_view_norm_mm=max_mm(target[:, :1]),
                            max_error_mm=max_mm(target - reference),
                            shifted_max_error_mm=max_mm(moved - reference),
                            origin_drift_mm=max_mm(moved - target),
                            rotation_loss_rad=round(rot, 9), translation_loss=round(trans, 9),
                            shifted_translation_loss=round(moved_trans, 9))
    return record


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preparation", type=Path, help="Directory containing <study>/model/<slug>.npz")
    parser.add_argument("--check", action="store_true", help="Exact replay on the recorded runtime")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    roster = json.loads(ROSTER.read_text(encoding="utf-8"))
    if (len(roster["rooms"]) != 16 or roster["source_lock_sha256"] !=
            sha(ROOT / "manifests" / f"{STUDY}_sites.json")):
        raise ValueError("Unexpected cross-view roster or source lock")
    dtypes = {}
    rows = [probe(args.preparation / STUDY / "model" / (r["slug"] + ".npz"), r, dtypes)
            for r in roster["rooms"]]
    report = dict(
        scope="Isolated upstream pose loss on supplied W2C with a fixed FP64 first-camera-relative C2W candidate.",
        limits="Different torch build from the archived 2.7.1+cu128 runs. No learned predictions, gradients or outcomes.",
        errors="Maximum translation distance over five views to the unshifted FP64 target. First view norm uses zero.",
        origin_drift="Maximum distance between same-mode targets after moving the world origin +1 metre on each axis.",
        losses="Unweighted direct_pose_energy terms. The upstream acos clamp leaves a positive floor.",
        torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), dtypes=dtypes, roster_sha256=sha(ROSTER),
        upstream_sha256={name: sha(TCO / name) for name in ("constraints.py", "utils/geometry.py")}, rows=rows,
    )
    if args.check:
        if report != json.loads(OUTPUT.read_text(encoding="utf-8")):
            raise ValueError("Pose precision audit differs from saved report")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print("Verified 16 model packets and", OUTPUT.name)


if __name__ == "__main__":
    main()
