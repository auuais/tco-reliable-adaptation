"""Run one Full10 camera precision component fit with the pinned native readout.

The fit and receipt follow run_tco_coordinate_model.py. Only the two camera
precision switches and explicitly timed first-Adam capture are added.
"""
import argparse
import faulthandler
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import run_experiment as base
import tco_loss
from run_profiled_d0 import sha, write_new
from run_tco_courtyard_camera import seed_model
from run_tco_final_ln_model import CAP, inputs, warm_local
from run_tco_fixed_camera import clock, cloud, peaks
from run_tco_frozen_prefix import CHECKPOINT, export, signature
from tco_coordinate_pose import pose_energy, relative_pose_fp64, shift_w2c, stable_pose_energy
from tco_frozen_prefix import TAPS, place
from tco_native_stalls_quality_capacity_protocol import GSPLAT
from tco_one_percent_protocol import ALLOCATOR, ROOT


from run_tco_coordinate_model import (
    STEPS, GRADIENT_STEPS, CoordinateAdamAudit, autocast, dtype, native_pose_observer,
)


class ComponentAdamAudit(CoordinateAdamAudit):
    def __init__(self, model, seed):
        super().__init__(model, seed)
        self.initial_values = None
        self.displacement = None
        self.displacement_capture_seconds = 0.0

    def factor_signature(self):
        if self.updates == 0:
            # Reuse the CPU arrays the parent audit already transfers to hash the seed.
            self.initial_values = {row["name"]: export(self.factors[row["name"]]) for row in self.order}
            return signature(self.initial_values)
        return super().factor_signature()

    def after(self, opt, args, kwargs):
        super().after(opt, args, kwargs)
        if self.updates == 1:
            started = time.perf_counter()
            current = torch.cat([self.factors[row["name"]].detach().reshape(-1) for row in self.order])
            initial = np.concatenate([self.initial_values[row["name"]].reshape(-1) for row in self.order])
            self.displacement = current.cpu().numpy() - initial
            self.initial_values = None
            self.displacement_capture_seconds = time.perf_counter() - started


ARMS = ("stock", "stable", "target_only", "pose_only")
POSE_OPTIONS = dict(canonicalize_to_first_view=True, pose_type="abs",
                    rot_loss_type="angle", trans_loss_type="normed_l1")


def stock_target(wrapped_w2c):
    """The released absolute, canonicalized target through its stored dtype."""
    from utils.geometry import invert_se3, to_homogeneous

    gt_poses = invert_se3(to_homogeneous(wrapped_w2c))
    return invert_se3(gt_poses[:, :1]) @ gt_poses


def evaluate_pose(arm, encoding, pose_args, relative64, observe, native_pose):
    from utils.geometry import extrinsics_to_se3, invert_se3, pose_encoding_to_extri_intri

    candidate = pose_args["predicted_poses"]
    if arm == "stock":
        rotation, translation = native_pose_observer(native_pose, observe, **pose_args)
        return candidate, rotation, translation, None
    if any(pose_args[key] != value for key, value in POSE_OPTIONS.items()):
        raise ValueError("Released pose objective changed")
    target = None
    if arm == "pose_only":
        target = stock_target(pose_args["gt_extrinsics"])
    if arm == "target_only":
        # Under the active autocast scope, the released target's final
        # canonicalization matmul materializes in the autocast dtype.
        device = candidate.device.type
        storage = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else candidate.dtype
        target = relative64.to(dtype=storage, device=candidate.device)
        rotation, translation = pose_energy(candidate, target, observe)
        return candidate, rotation, translation, target
    with torch.autocast(candidate.device.type, enabled=False):
        e, _ = pose_encoding_to_extri_intri(encoding.float(), build_intrinsics=False)
        candidate = invert_se3(extrinsics_to_se3(e))
        if arm == "stable":
            target = relative64
        rotation, translation = stable_pose_energy(candidate, target, observe=observe)
    return candidate, rotation, translation, target


def replay_camera_gradients(arm, encoding, wrapped_w2c, relative_target, raster_shape, native_pose):
    """Differentiate both camera terms at the frozen first-step encoding."""
    from utils.geometry import extrinsics_to_se3, invert_se3, pose_encoding_to_extri_intri

    encoding = encoding.detach().requires_grad_(True)
    observed = {}
    device = encoding.device.type
    with torch.enable_grad(), torch.autocast(device, dtype=torch.bfloat16):
        e, _ = pose_encoding_to_extri_intri(encoding, image_size_hw=raster_shape, build_intrinsics=True)
        stock_candidate = invert_se3(extrinsics_to_se3(e))
        candidate, rotation, translation, _ = evaluate_pose(
            arm, encoding, dict(POSE_OPTIONS, predicted_poses=stock_candidate, gt_extrinsics=wrapped_w2c),
            relative_target, observed.update, native_pose)
        weighted_translation = 2 * translation
    rotation_gradient, = torch.autograd.grad(rotation, encoding, retain_graph=True)
    translation_gradient, = torch.autograd.grad(weighted_translation, encoding)
    return dict(stock_candidate=stock_candidate.detach(), candidate=candidate.detach(),
                target=observed["gt_poses"].detach(), rotation=rotation.detach(),
                translation=translation.detach(), signed_rotation_pose_encoding_gradient=rotation_gradient,
                signed_weighted_translation_pose_encoding_gradient=translation_gradient)


def run(job, packet, out):
    from gsplat.cuda._backend import _C
    arm, seed, origin = job["arm"], job["seed"], job["origin_m"]
    if (arm not in ARMS or job["steps"] != STEPS or len(set(job["frames"])) != 5
            or job.get("rank", 4) != 4 or origin not in ([0, 0, 0], [1, 1, 1])
            or sha(_C.__file__) != GSPLAT or Path("/reference").exists()):
        raise ValueError("Unexpected coordinate fit, objective or model mounts")
    fraction = warm_local()
    seed_model(seed)
    supplied, input_id = inputs(packet, job["input_file_sha256"], fixed=False)
    if input_id != job["input_sha256"] or tuple(supplied["images"].shape[-2:]) != (392, 518):
        raise ValueError("Decoded input or five-view raster differs")
    cfg = dict(base.OmegaConf.load(ROOT / "configs/7scenes_baseline.yaml"))
    cfg.update(tco_steps=STEPS, tco_lr=0.0003, lambda_depth=0)
    del cfg["device"], cfg["seed"]
    expected = dict(lambda_pose=1, pose_translation_weight=2, lambda_intrinsics=0.01,
                    lambda_mv_consistency=0.2, mv_rgb_weight=1, mv_depth_weight=0,
                    mv_normal_weight=0, lambda_redundancy=0, lora_rank=4, lora_alpha=16,
                    lora_dropout=0, pose_rot_loss_type="angle", pose_trans_loss_type="normed_l1")
    if any(cfg[key] != value for key, value in expected.items()):
        raise ValueError("Changed Full10 objective or LoRA settings")

    original = torch.from_numpy(supplied["extrs"]).unsqueeze(0)
    transformed64 = shift_w2c(original, origin)
    wrapped_w2c = transformed64.to(original.dtype) if any(origin) else original
    relative64 = relative_pose_fp64(transformed64)
    original_relative64 = relative_pose_fp64(original)
    relative_delta = relative64 - original_relative64
    translation_error_m = float(relative_delta[..., :3, 3].norm(dim=-1).max())
    rotation_error = float(relative_delta[..., :3, :3].abs().max())
    if translation_error_m > 1e-12 or rotation_error > 1e-12:
        raise ValueError("The FP64 coordinate change altered the physical rig")
    input_arrays = dict(rgb=supplied["images"].numpy(), intrinsics=supplied["intrs"],
                        original_w2c=original.numpy()[0], transformed_w2c_fp64=transformed64.numpy()[0],
                        model_w2c=wrapped_w2c.numpy()[0], relative_c2w_fp64=relative64.numpy()[0])
    input_digests = {key: signature({key: value}) for key, value in input_arrays.items()}

    cold = time.perf_counter()
    model = base.tco_module.TCO_VGGT_LoRA.from_pretrained(CHECKPOINT, enable_track=False).eval()
    loaded = time.perf_counter()
    start_free, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    audit = ComponentAdamAudit(model, seed)
    place(model, audit.path)
    placement = clock() - start
    torch.cuda.manual_seed(seed)

    images = supplied["images"].cuda().unsqueeze(0)
    prior = wrapped_w2c.cuda()
    K = torch.from_numpy(supplied["intrs"]).cuda().unsqueeze(0)
    target = relative64.float().cuda() if arm == "stable" else (
        relative64.cuda() if arm == "target_only" else None)

    native_loss = base.tco_module.compute_tco_losses
    native_pose = tco_loss.direct_pose_energy
    native_render = tco_loss.depth_multiview_consistency_energy
    native_perm = torch.randperm
    native_clip = torch.nn.utils.clip_grad_norm_
    losses, pose_calls, render_calls, orders, camera_calls = [], [], [], [], []
    boundaries = {}
    first_pose = {}

    def permutation(*args, **kwargs):
        value = native_perm(*args, **kwargs)
        if value.is_cuda and value.numel() == 5:
            orders.append(value.detach())
        return value

    def clip(*args, **kwargs):
        norm = native_clip(*args, **kwargs)
        audit.preclip.append(norm.detach())
        return norm

    def renderer(**kwargs):
        render_calls.append(dict(autocast=autocast(), **{key: dtype(kwargs[key]) for key in
                                 ("depth", "camera_poses", "intrinsics", "rgb_images")}))
        return native_render(**kwargs)

    def loss(**kwargs):
        if kwargs["depths"] is not None or kwargs["depth_masks"] is not None:
            raise ValueError("Dense supervision reached the Full10 fit")
        if kwargs["gt_extrinsics"] is not prior or kwargs["gt_intrinsics"] is not K:
            raise ValueError("Unexpected camera prior substitution")
        pred = kwargs["predictions"]
        step = len(losses) + 1

        def pose(**pose_args):
            candidate, narrowed = (pose_args[key] for key in ("predicted_poses", "gt_extrinsics"))
            record = dict(step=step, autocast_before_intervention=autocast(), live_pose_encoding=dtype(pred["pose_enc"]),
                          live_w2c=dtype(pred["extrinsics"]), live_c2w=dtype(candidate),
                          packet_w2c=dtype(prior), wrapped_w2c=dtype(narrowed), gt_intrinsics=dtype(K),
                          predicted_intrinsics=dtype(pred["intrinsics"]))

            def observe(tensors):
                record.update(autocast_in_pose=autocast(),
                              pose_arithmetic={key: dtype(value) for key, value in tensors.items()})
                if step in GRADIENT_STEPS:
                    boundaries[f"target_c2w_step_{step}"] = tensors["gt_poses"].detach()

            candidate, rotation, translation, stored = evaluate_pose(
                arm, pred["pose_enc"], pose_args, target, observe, native_pose)
            if step == 1:
                consumed = boundaries["target_c2w_step_1"]
                stored = consumed if stored is None else stored
                first_pose.update(stored_target=stored.detach(), wrapped_w2c=narrowed.detach(),
                                  stock_candidate=pose_args["predicted_poses"].detach())
                record["stored_target_dtype"] = dtype(stored)
            record.update(loss_candidate_c2w=dtype(candidate), pose_rotation=dtype(rotation),
                          pose_translation=dtype(translation))
            pose_calls.append(record)
            if step in GRADIENT_STEPS:
                boundaries[f"pose_encoding_step_{step}"] = pred["pose_enc"].detach()
                boundaries[f"candidate_c2w_step_{step}"] = candidate.detach()
            return rotation, translation

        with (patch.object(tco_loss, "direct_pose_energy", pose),
              patch.object(torch, "randperm", permutation)):
            value, terms = native_loss(**kwargs)
        losses.append({"total": value.detach(), **terms})
        return value, terms

    def count_camera(_module, _args, _outputs):
        camera_calls.append(audit.updates)

    hook = model.camera_head.register_forward_hook(count_camera)
    try:
        with (patch.object(base.tco_module, "compute_tco_losses", loss),
              patch.object(tco_loss, "depth_multiview_consistency_energy", renderer),
              patch.object(torch.nn.utils, "clip_grad_norm_", clip),
              torch.autocast("cuda", dtype=torch.bfloat16)):
            pred = model(images, gt_extrinsics=prior, gt_intrinsics=K, sample_idx=1,
                         scene_name=job["room"].replace("/", "-"), **cfg)
    finally:
        hook.remove()
    model_end = clock()
    depth, conf, w2c, intr = (pred[key].detach() for key in ("depth", "depth_conf", "extrinsics", "intrinsics"))
    del pred
    canonical = cloud(depth, w2c, intr)
    end = clock()
    allocated, reserved = peaks()
    end_free, _ = torch.cuda.mem_get_info()
    stats = torch.cuda.memory_stats()

    prediction = dict(canonical=canonical, depth=export(depth), depth_conf=export(conf),
                      extrinsics=export(w2c), intrinsics=export(intr))
    readouts = dict(canonical_native=canonical)
    gradients = audit.gradients
    adam_counts = audit.finish()
    final_lora = audit.factor_signature()
    preclip = [float(norm) for norm in audit.preclip]
    view_orders = [order.cpu().tolist() for order in orders]
    loss_rows = [{key: float(value) for key, value in row.items()} for row in losses]
    boundary_arrays = {key: export(value) for key, value in boundaries.items()}
    extra = {key: export(value) for key, value in first_pose.items()}
    # Replay only the small detached camera graph after fit/readout timing and
    # peak metrics. It shares no autograd graph, gradient or state with Adam.
    replay_started = time.perf_counter()
    replay = replay_camera_gradients(
        arm, boundaries["pose_encoding_step_1"], first_pose["wrapped_w2c"], target,
        tuple(images.shape[-2:]), native_pose)
    recorded = dict(stock_candidate=first_pose["stock_candidate"], candidate=boundaries["candidate_c2w_step_1"],
                    target=boundaries["target_c2w_step_1"], rotation=losses[0]["pose_rot_loss"],
                    translation=losses[0]["pose_trans_loss"])
    if any(replay[key].dtype != value.dtype or not torch.equal(replay[key], value)
           for key, value in recorded.items()):
        raise ValueError("Detached camera replay differed at a first-step boundary")
    extra_dtypes = {key: dtype(value) for key, value in first_pose.items()}
    for key in ("signed_rotation_pose_encoding_gradient", "signed_weighted_translation_pose_encoding_gradient"):
        extra[key] = export(replay[key])
        extra_dtypes[key] = dtype(replay[key])
    camera_replay_seconds = time.perf_counter() - replay_started
    extra["first_adam_displacement"] = audit.displacement
    if not all(np.isfinite(value).all() for value in extra.values()):
        raise ValueError("Nonfinite first-step boundary or Adam displacement")
    np.savez_compressed(out / "component_boundaries.npz", **extra)
    if (audit.updates != STEPS or audit.steps != [384] * STEPS or len(camera_calls) != STEPS + 2
            or any(len(rows) != STEPS for rows in (preclip, view_orders, loss_rows, pose_calls, render_calls))
            or any(sorted(order) != list(range(5)) for order in view_orders)
            or set(gradients) != {f"step_{step}" for step in GRADIENT_STEPS}
            or len(boundary_arrays) != 3 * len(GRADIENT_STEPS)
            or audit.initial == final_lora or not 0 < allocated <= reserved <= CAP
            or canonical.shape != (5, 392, 518, 3) or canonical.dtype != np.float32
            or not all(np.isfinite(value).all() for value in
                       (*prediction.values(), *gradients.values(), *boundary_arrays.values(), preclip))
            or not all(np.isfinite(list(row.values())).all() for row in loss_rows)):
        raise ValueError("Invalid native geometry, signed gradient data, view schedule, memory or Adam receipt")

    for filename, arrays in (("prediction", prediction), ("readouts", readouts),
                             ("lora_gradients", gradients), ("pose_boundaries", boundary_arrays)):
        np.savez_compressed(out / (filename + ".npz"), **arrays)
    step_gradients = {}
    for name, vector in gradients.items():
        step = int(name.removeprefix("step_"))
        step_gradients[name] = dict(sha256=hashlib.sha256(vector.tobytes()).hexdigest(),
                                    preclip_norm=preclip[step - 1],
                                    applied_norm=float(np.linalg.norm(vector.astype(np.float64))),
                                    count=vector.size, dtype=str(vector.dtype))
    result = dict(job)
    result.update(input_sha256=input_id, model_input_array_sha256=input_digests,
                  fp64_relative_pose_max_translation_difference_m=translation_error_m,
                  fp64_relative_pose_max_rotation_element_difference=rotation_error,
                  predictions_sha256=sha(out / "prediction.npz"), output_sha256=signature(prediction),
                  readouts_sha256=sha(out / "readouts.npz"), readouts_array_sha256=signature(readouts),
                  lora_gradients_sha256=sha(out / "lora_gradients.npz"),
                  component_boundaries_sha256=sha(out / "component_boundaries.npz"),
                  component_boundaries={key: dict(shape=list(value.shape), dtype=str(value.dtype),
                      live_dtype=extra_dtypes.get(key, "float32"),
                      sha256=hashlib.sha256(value.tobytes()).hexdigest()) for key, value in extra.items()},
                  camera_gradient_replay_wall_seconds=camera_replay_seconds,
                  camera_gradient_scope="Signed direct camera terms at the first pose encoding; rotation x1, translation x2",
                  adam_displacement_capture_wall_seconds=audit.displacement_capture_seconds,
                  pose_boundaries_sha256=sha(out / "pose_boundaries.npz"),
                  pose_boundary_layout={key: dict(shape=list(value.shape), live_dtype=dtype(value),
                                                   saved_dtype=str(boundary_arrays[key].dtype))
                                        for key, value in boundaries.items()},
                  completed_adam_updates=audit.updates, adam_state_counts=adam_counts, active_counts=audit.steps,
                  lora_initial_sha256=audit.initial, lora_final_sha256=final_lora,
                  lora_gradient_order=audit.order, lora_gradient_steps=step_gradients, lora_preclip_norms=preclip,
                  rank=4, alpha=16, lora_lr=0.0003, retained_taps=list(TAPS), raster_shape=list(images.shape[1:]),
                  camera_head_calls=len(camera_calls), pose_loss_calls=pose_calls, render_calls=render_calls,
                  view_permutations=view_orders,
                  view_schedule_sha256=signature(dict(orders=np.asarray(view_orders, dtype=np.int64))),
                  losses=loss_rows, scene_seconds=end - start, cold_seconds=end - cold,
                  checkpoint_seconds=loaded - cold, placement_seconds=placement, model_seconds=model_end - start,
                  primary_readout_seconds=end - model_end, gradient_capture_wall_seconds=audit.capture_seconds,
                  peak_allocated=allocated, peak_reserved=reserved, cap_mib=8960, cap_bytes=CAP,
                  cuda_free_before=start_free, cuda_free_after=end_free, cuda_device_total=total,
                  allocation_retries=stats.get("num_alloc_retries"), oom_count=stats.get("num_ooms"),
                  runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                               allocator=ALLOCATOR, fraction=fraction, gsplat_sha256=GSPLAT,
                               float32_matmul_precision=torch.get_float32_matmul_precision()),
                  rental_compute_usd=0)
    write_new(out / "complete.json", result)
    print(job["id"], "complete", audit.updates, "updates,", round(end - start, 3), "seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    faulthandler.dump_traceback_later(150, repeat=True)
    try:
        run(job, args.inputs, args.out)
    except Exception as exc:
        write_new(args.out / "failed.json", dict(id=job["id"], error_type=type(exc).__name__,
                                                message=str(exc), rental_compute_usd=0))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
