"""Verify precision crossings against a sealed packet and archived step-one CUDA tensors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_tco_precision_components_model import ARMS, POSE_OPTIONS, replay_camera_gradients, stock_target
from run_tco_frozen_prefix import export, signature
from run_profiled_d0 import sha
from tco_coordinate_pose import pose_energy, relative_pose_fp64
import tco_loss


def read_control(path, arm):
    receipt = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    boundary = path / "pose_boundaries.npz"
    assert receipt["arm"] == arm and receipt["seed"] == 7
    assert receipt["pose_boundaries_sha256"] == sha(boundary)
    with np.load(boundary, allow_pickle=False) as data:
        return receipt, {key: torch.from_numpy(data[key]) for key in (
            "pose_encoding_step_1", "target_c2w_step_1", "candidate_c2w_step_1")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "stock", "stable"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    stock, archive = read_control(args.stock, "stock")
    stable, stable_archive = read_control(args.stable, "stable")
    assert stock["input_file_sha256"] == stable["input_file_sha256"] == sha(args.inputs)
    assert stock["lora_initial_sha256"] == stable["lora_initial_sha256"]
    assert stock["view_schedule_sha256"] == stable["view_schedule_sha256"]
    assert stock["origin_m"] == stable["origin_m"] == [0, 0, 0]
    assert torch.equal(archive["pose_encoding_step_1"], stable_archive["pose_encoding_step_1"])
    encoding_name = stock["pose_boundary_layout"]["pose_encoding_step_1"]["live_dtype"]
    assert encoding_name == stable["pose_boundary_layout"]["pose_encoding_step_1"]["live_dtype"]
    encoding = archive["pose_encoding_step_1"].to(getattr(torch, encoding_name))
    assert encoding.dtype == torch.bfloat16
    with np.load(args.inputs, allow_pickle=False) as packet:
        wrapped = torch.from_numpy(packet["extrs"]).unsqueeze(0)
        raster = tuple(packet["images"].shape[-2:])
    recentered = relative_pose_fp64(wrapped)
    result = {
        arm: replay_camera_gradients(
            arm, encoding, wrapped, recentered if arm == "target_only" else recentered.float(),
            raster, tco_loss.direct_pose_energy)
        for arm in ARMS
    }
    assert torch.equal(result["stock"]["candidate"], result["target_only"]["candidate"])
    assert torch.equal(result["stable"]["candidate"], result["pose_only"]["candidate"])
    assert torch.equal(result["stock"]["target"].float(), result["pose_only"]["target"])
    assert torch.equal(result["target_only"]["target"], recentered.bfloat16())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected_target = stock_target(wrapped)
        assert torch.equal(result["stock"]["target"], expected_target)
        # The alternate target feeds the unchanged stock angle and normalized L1 arithmetic.
        from run_tco_coordinate_model import native_pose_observer
        reference = native_pose_observer(
            tco_loss.direct_pose_energy, lambda _: None, **dict(
                POSE_OPTIONS, predicted_poses=result["stock"]["candidate"], gt_extrinsics=wrapped))
        reused = pose_energy(result["stock"]["candidate"], expected_target)
        for old, new in zip(reference, reused, strict=True):
            assert old.dtype == new.dtype and torch.equal(old, new)
    report = {"packet_sha256": sha(args.inputs), "archives": {}, "cpu_arms": {}}
    for arm, receipt, archived, directory in (
            ("stock", stock, archive, args.stock), ("stable", stable, stable_archive, args.stable)):
        # Compare the portable CPU fixture with the archived CUDA result. The
        # stock decode's autocast operations may differ across device kernels.
        row = {"receipt_sha256": sha(directory / "complete.json"),
               "boundary_sha256": receipt["pose_boundaries_sha256"]}
        for key in ("candidate", "target"):
            field = f"{key}_c2w_step_1"
            cpu, saved = result[arm][key], archived[field]
            live_dtype = receipt["pose_boundary_layout"][field]["live_dtype"]
            expected_live_dtype = "bfloat16" if arm == "stock" and key == "target" else "float32"
            assert live_dtype == expected_live_dtype
            delta = (cpu.float() - saved).abs().max().item()
            torch.testing.assert_close(cpu.float(), saved, rtol=0, atol=0.004 if arm == "stock" else 1e-6)
            row[key] = dict(max_abs_cpu_cuda=delta, cpu_dtype=str(cpu.dtype), cuda_dtype=live_dtype,
                            saved_sha256=signature({field: export(saved)}))
        for key, metric in (("rotation", "pose_rot_loss"), ("translation", "pose_trans_loss")):
            row[key] = dict(cpu=float(result[arm][key]), cuda=receipt["losses"][0][metric])
        report["archives"][arm] = row
    for arm, tensors in result.items():
        if arm in ("stable", "pose_only"):
            assert all(torch.isfinite(value).all() for value in tensors.values()), arm
        # CPU autocast can round the angle clamp endpoint to 1. Its gradient
        # at the reference view is then singular. Record this explicitly.
        report["cpu_arms"][arm] = {key: dict(dtype=str(value.dtype), sha256=signature({key: export(value)}),
                                               finite=bool(torch.isfinite(value).all()))
                                   for key, value in tensors.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
