"""Precision-controlled geometry for the TCO direct camera pose prior."""

import torch
from torch.nn import functional as F


def shift_w2c(world_to_camera, origin_m):
    """Express the same cameras with the world origin translated by origin_m."""
    with torch.autocast(world_to_camera.device.type, enabled=False):
        shifted = world_to_camera.double().clone()
        origin = torch.as_tensor(origin_m, dtype=shifted.dtype, device=shifted.device)
        shifted[..., :3, 3] += (shifted[..., :3, :3] @ origin.unsqueeze(-1)).squeeze(-1)
        return shifted


def relative_pose_fp64(world_to_camera):
    """Construct W2C_0 @ inv(W2C_i) in FP64, including for rounded input rotations."""
    if world_to_camera.ndim != 4 or world_to_camera.shape[-2:] not in ((3, 4), (4, 4)):
        raise ValueError("Expected [B, S, 3 or 4, 4] world-to-camera poses")
    if world_to_camera.dtype not in (torch.float32, torch.float64):
        raise ValueError("Relative geometry requires FP32 or FP64 input poses")
    with torch.autocast(world_to_camera.device.type, enabled=False):
        top = world_to_camera[..., :3, :].double()
        rotations, translations = top[..., :3], top[..., 3:4]
        relative_rotations = torch.linalg.solve(rotations, rotations[:, :1], left=False)
        relative_translations = translations[:, :1] - relative_rotations @ translations
        identity = torch.eye(4, dtype=top.dtype, device=top.device)
        bottom = identity[3:].expand(*top.shape[:2], 1, 4)
        relative = torch.cat((torch.cat((relative_rotations, relative_translations), dim=-1), bottom), dim=-2)
        return torch.cat((identity.expand(top.shape[0], 1, 4, 4), relative[:, 1:]), dim=1)


def stable_relative_pose(world_to_camera):
    """Build the first-camera-relative C2W target before narrowing to FP32."""
    return relative_pose_fp64(world_to_camera).float()


def pose_energy(predicted_c2w, relative_target, observe=None):
    """Evaluate the upstream absolute angle and normalized L1 terms in the active precision."""
    if predicted_c2w.shape[1] == 1:
        zero = predicted_c2w.new_zeros(())
        return zero, zero
    pred_rot, gt_rot = predicted_c2w[..., :3, :3], relative_target[..., :3, :3]
    t_pred, t_gt = predicted_c2w[..., :3, 3], relative_target[..., :3, 3]
    product = pred_rot.transpose(-1, -2) @ gt_rot
    trace = product.diagonal(dim1=-2, dim2=-1).sum(-1)
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    rotation = torch.acos(cosine).mean()
    pred_scale = t_pred.norm(dim=-1).mean(dim=1, keepdim=True) + 1e-8
    gt_scale = t_gt.norm(dim=-1).mean(dim=1, keepdim=True) + 1e-8
    translation = F.l1_loss(t_pred / pred_scale.unsqueeze(-1), t_gt / gt_scale.unsqueeze(-1))
    if observe is not None:
        observe(dict(gt_poses=relative_target, RtR=product, trace=trace, t_gt=t_gt))
    return rotation, translation


def stable_pose_energy(predicted_c2w, relative_target, observe=None):
    """Evaluate the pose prior using FP32 predicted and target geometry."""
    with torch.autocast(predicted_c2w.device.type, enabled=False):
        return pose_energy(predicted_c2w.float(), relative_target.float(), observe)
