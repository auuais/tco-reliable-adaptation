"""Replay the registered pose loss and physical pose gradients on the historical GPU stack."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from tco_coordinate_pose import pose_energy, relative_pose_fp64, shift_w2c, stable_pose_energy


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_coordinate_invariance_v1"
PLAN = ROOT / "manifests" / (STUDY + ".json")
SOURCE = "tco_cross_view_depth_policy_v1"
TCO = ROOT / "third_party/TCO"
sys.path.insert(0, str(TCO))
import tco_loss
from constraints import direct_pose_energy
from utils.geometry import extrinsics_to_se3, invert_se3, mat_to_quat, pose_encoding_to_extri_intri, quat_to_mat


MODES = ("fp64", "stock", "fp32_only", "recenter_only", "combined")
TERMS = ("rotation", "translation", "sum")
ZERO = 1e-10
TRANSLATION_WEIGHT = 2.0


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_poses(path, key):
    with np.load(path, allow_pickle=False) as data:
        array = data[key]
    if array.ndim == 3:
        array = array[None]
    if array.shape not in ((1, 5, 3, 4), (1, 5, 4, 4)) or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError(f"Invalid archived poses: {path.name}")
    return torch.from_numpy(array.copy()).cuda()


def candidate_from_archive(path):
    extr = read_poses(path, "extrinsics").double()
    # All arms start from the same BF16-encoded prediction, including the modes that promote it.
    quat = torch.nn.functional.normalize(mat_to_quat(extr[..., :3, :3]), dim=-1).bfloat16().double()
    translation = extr[..., :3, 3:4].bfloat16().double()
    center = -(quat_to_mat(quat).transpose(-1, -2) @ translation).squeeze(-1)
    return quat, center


def candidate_pose(candidate, tangent, dtype):
    quat, center = candidate
    # Left-multiply W2C rotation by a unit quaternion whose derivative at zero is half the angular tangent.
    angular = tangent[..., 3:] * 0.5
    vector, real = quat[..., :3], quat[..., 3:4]
    rotated = torch.cat((vector + real * angular + torch.linalg.cross(angular, vector),
                         real - (angular * vector).sum(dim=-1, keepdim=True)), dim=-1)
    translation = -(quat_to_mat(rotated) @ (center + tangent[..., :3]).unsqueeze(-1)).squeeze(-1)
    encoding = torch.cat((translation, rotated), dim=-1).to(dtype)
    # The original decoder reads FoV fields even when intrinsics are not requested.
    encoding = torch.cat((encoding, encoding.new_zeros((*encoding.shape[:-1], 2))), dim=-1)
    extr, _ = pose_encoding_to_extri_intri(encoding, build_intrinsics=False)
    return invert_se3(extrinsics_to_se3(extr)), encoding


@contextmanager
def observe_direct(observe):
    """Record actual stock direct-loss internals while running the upstream loss wrapper."""
    def profile(frame, event, arg):
        if frame.f_code is direct_pose_energy.__code__ and event == "return" and arg is not None:
            observe({key: frame.f_locals[key] for key in
                     ("gt_extrinsics", "gt_poses", "RtR", "trace", "t_gt")})

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        yield
    finally:
        sys.setprofile(previous)


def evaluate(world, candidate, mode):
    tangent = world.new_zeros((1, 5, 6), dtype=torch.float64, requires_grad=True)
    mixed = mode in ("stock", "recenter_only")
    dtype = torch.bfloat16 if mixed else torch.float64 if mode == "fp64" else torch.float32
    relative = relative_pose_fp64(world) if mode in ("fp64", "recenter_only", "combined") else None
    dtypes = {}
    cache = {}

    def observe(values):
        dtypes.update({key: str(value.dtype).removeprefix("torch.") for key, value in values.items()})
        dtypes["loss_autocast"] = torch.is_autocast_enabled("cuda")
        cache["target"] = values["gt_poses"].detach().double()
        raw_cosine = (values["trace"].detach() - 1.0) * 0.5
        cache["clamps"] = dict(high=(raw_cosine > 1.0 - 1e-7).sum().item(),
                               low=(raw_cosine < -1.0 + 1e-7).sum().item())

    with observe_direct(observe), torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        # Form the physical tangent in FP64, then follow the requested model-decoder precision.
        predicted, encoding = candidate_pose(candidate, tangent, dtype)
        dtypes.update(encoding=str(encoding.dtype).removeprefix("torch."),
                      predicted_c2w=str(predicted.dtype).removeprefix("torch."),
                      preserved_w2c="float64" if mode == "fp64" else "float32")
        if relative is None:
            def capture(*args, **kwargs):
                terms = direct_pose_energy(*args, **kwargs)
                cache["terms"] = terms
                return terms

            with patch.object(tco_loss, "direct_pose_energy", capture):
                total, _ = tco_loss.compute_tco_losses(
                    predictions={"camera_poses": predicted}, images=world.new_zeros((1,), dtype=torch.float32),
                    gt_extrinsics=world.float(), pose_rot_loss_type="angle", pose_trans_loss_type="normed_l1",
                    pose_translation_weight=TRANSLATION_WEIGHT)
            rotation, translation = cache["terms"]
        elif mode == "combined":
            rotation, translation = stable_pose_energy(predicted, relative.float(), observe)
            total = rotation + TRANSLATION_WEIGHT * translation
        else:
            rotation, translation = pose_energy(predicted, relative.to(predicted.dtype), observe)
            total = rotation + TRANSLATION_WEIGHT * translation

    values = {key: val.detach().item() for key, val in zip(TERMS, (rotation, translation, total))}
    grads = {key: torch.autograd.grad(val, tangent, retain_graph=key != "sum")[0].detach()
             for key, val in zip(TERMS, (rotation, translation, total))}
    if not all(torch.isfinite(g).all() for g in grads.values()):
        raise FloatingPointError(f"Non-finite gradient in {mode}")
    controls = dict(cosine_clamps=cache["clamps"], exact_zero_rotation_gradient_views=
                    (grads["rotation"][..., 3:] == 0).all(dim=-1).sum().item())
    return values, grads, cache["target"], dtypes, controls


def grad_metrics(reference, measured):
    a, b = reference.flatten(), measured.flatten()
    norm_a, norm_b = a.norm().item(), b.norm().item()
    active_a, active_b = a.abs() > ZERO, b.abs() > ZERO
    both = active_a & active_b
    agree = ((a.sign() == b.sign()) & both).sum().item()
    opposite = both.sum().item() - agree
    cosine = None if min(norm_a, norm_b) <= ZERO else float((a @ b) / (norm_a * norm_b))
    return dict(reference_norm=norm_a, measured_norm=norm_b,
                relative_l2=None if norm_a <= ZERO else (b - a).norm().item() / norm_a,
                signed_cosine=None if cosine is None else min(1, max(-1, cosine)),
                sign_agreement=None if agree + opposite == 0 else agree / (agree + opposite),
                sign_same=agree, sign_opposite=opposite,
                reference_only=(active_a & ~active_b).sum().item(),
                measured_only=(~active_a & active_b).sum().item(),
                both_zero=(~active_a & ~active_b).sum().item())


def compare(reference, measured):
    expected, grad_ref, target_ref, _, _ = reference
    losses, gradients, target, _, _ = measured
    return dict(
        loss_abs_delta={key: abs(losses[key] - expected[key]) for key in TERMS},
        target_max_translation_delta_mm=(target[..., :3, 3] - target_ref[..., :3, 3]).norm(dim=-1).max().item() * 1000,
        target_max_rotation_element_delta=(target[..., :3, :3] - target_ref[..., :3, :3]).abs().max().item(),
        gradients={key: {name: grad_metrics(grad_ref[key][..., index], gradients[key][..., index])
                         for name, index in components}
                   for key, components in (
                       ("rotation", (("angular", slice(3, 6)),)),
                       ("translation", (("linear", slice(0, 3)),)),
                       ("sum", (("linear", slice(0, 3)), ("angular", slice(3, 6)))),
                   )})


def world_frames(original):
    # Right multiplication by Q^T describes coordinates x' = Q x, with a 90-degree positive Z rotation.
    inverse_rotation = original.new_tensor(((0, 1, 0), (-1, 0, 0), (0, 0, 1)))
    rotated = original.clone()
    rotated[..., :3, :3] = original[..., :3, :3] @ inverse_rotation
    frames = {"original": original, "shift_1m_xyz": shift_w2c(original, (1, 1, 1)),
              "shift_10m_xyz": shift_w2c(original, (10, 10, 10)), "rotate_90deg": rotated}
    restored_rotation = rotated.clone()
    restored_rotation[..., :3, :3] = rotated[..., :3, :3] @ inverse_rotation.T
    restored = {"zero_shift": shift_w2c(original, (0, 0, 0)),
                "undo_shift_1m_xyz": shift_w2c(frames["shift_1m_xyz"], (-1, -1, -1)),
                "undo_shift_10m_xyz": shift_w2c(frames["shift_10m_xyz"], (-10, -10, -10)),
                "undo_rotate_90deg": restored_rotation}
    controls = {name: dict(max_abs_delta=(pose - original).abs().max().item(),
                           exact_fp64=torch.equal(pose, original),
                           exact_after_fp32_cast=torch.equal(pose.float(), original.float()))
                for name, pose in restored.items()}
    if any(control["max_abs_delta"] > 1e-13 for control in controls.values()):
        raise ValueError("Failed to restore world coordinate transform")
    return frames, controls


def probe(row, model_packets, models, dtypes, plan):
    slug = row["slug"]
    packet = model_packets / (slug + ".npz")
    archive = models / slug / "FrozenVGGT" / "attempt_001" / "model"
    prediction, receipt_path = archive / "prediction.npz", archive / "complete.json"
    receipt = read_json(receipt_path)
    if (sha(packet) != row["input_file_sha256"] or receipt["input_file_sha256"] != row["input_file_sha256"]
            or receipt["slug"] != slug or receipt["completed_adam_updates"] != 0
            or receipt["predictions_sha256"] != sha(prediction)):
        raise ValueError(f"Candidate or input packet hash mismatch for {slug}")
    original = read_poses(packet, "extrs").double()
    candidate = candidate_from_archive(prediction)
    frames, controls = world_frames(original)
    if list(frames) != plan["diagnostic_frames"]:
        raise ValueError("World transforms differ from registration")
    scored = {frame: {mode: evaluate(world, candidate, mode) for mode in MODES} for frame, world in frames.items()}
    reference = scored["original"]["fp64"]
    for frame, arms in scored.items():
        for mode, data in arms.items():
            if data[3] != dtypes.setdefault(mode, data[3]):
                raise ValueError(f"Different dtype in {slug} / {frame} / {mode}")
    return dict(slug=slug, dataset=row["dataset"], site_group=row["site_group"], frames=row["frames"],
                input_file_sha256=row["input_file_sha256"], frozen_prediction_file_sha256=receipt["predictions_sha256"],
                frozen_receipt_sha256=sha(receipt_path), transform_controls=controls,
                raw_rotation_max_orthogonality_error=(original[..., :3, :3] @ original[..., :3, :3].transpose(-1, -2)
                                                       - torch.eye(3, device="cuda")).abs().max().item(),
                results={frame: {mode: dict(losses=data[0], **data[4], vs_fp64_original=compare(reference, data),
                                            vs_same_mode_original=compare(scored["original"][mode], data))
                                 for mode, data in arms.items()} for frame, arms in scored.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = read_json(PLAN)
    roster_path = ROOT / plan["source_packets"]
    roster = read_json(roster_path)
    sites = ROOT / "manifests" / (SOURCE + "_sites.json")
    if (roster["source_lock_sha256"] != sha(sites) or sha(sites) != plan["source_sites_sha256"]
            or sha(roster_path) != plan["source_packets_sha256"] or len(roster["rooms"]) != plan["diagnostic_rigs"]):
        raise ValueError("Unexpected source registration")
    if (torch.__version__ != "2.7.1+cu128" or torch.version.cuda != "12.8" or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name() != plan["gpu"]):
        raise RuntimeError("Expected historical local PyTorch 2.7.1 CUDA 12.8 / RTX 3080")
    torch.set_float32_matmul_precision("highest")
    dtypes = {}
    rows = [probe(row, args.packets, args.models, dtypes, plan) for row in roster["rooms"]]
    report = dict(study=STUDY, registration_sha256=sha(PLAN), roster_sha256=sha(roster_path),
                  source_sites_sha256=sha(sites), source_sha256={str(path.relative_to(ROOT).as_posix()): sha(path)
                      for path in (Path(__file__), Path(__file__).with_name("tco_coordinate_pose.py"),
                                   TCO / "tco_loss.py", TCO / "constraints.py", TCO / "utils/geometry.py",
                                   TCO / "utils/interfaces.py", TCO / "tco_vggt_lora.py")},
                  runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                               image=plan["image"], float32_matmul_precision=torch.get_float32_matmul_precision()),
                  candidate="Convert each archived zero-update W2C rotation to an FP64 unit quaternion. Round translation and quaternion to BF16 once to emulate a common camera-head prediction. Hold the represented C2W center and rotation fixed across frames and modes, with a shared FP64 tangent followed by each arm's decoder cast.",
                  gradient="Autograd wrt C2W center coordinates in native predicted units and a local W2C rotation tangent in radians. Relative L2 uses the reference norm. Signs are conditional on components above the zero threshold in both vectors. The stock quantization uses PyTorch's cast backward.",
                  pose_translation_weight=TRANSLATION_WEIGHT, zero_threshold=ZERO, dtypes=dtypes, rows=rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(rows)} pose packets and archived candidates on {report['runtime']['gpu']}", flush=True)


if __name__ == "__main__":
    main()
