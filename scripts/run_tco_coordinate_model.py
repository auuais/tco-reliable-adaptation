"""Run one registered local Full10 camera-origin fit with the native readout."""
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
from tco_coordinate_pose import relative_pose_fp64, shift_w2c, stable_pose_energy
from tco_frozen_prefix import TAPS, place
from tco_native_stalls_quality_capacity_protocol import GSPLAT
from tco_one_percent_protocol import ALLOCATOR, ROOT
from tco_two_track_hybrid import HybridAdamAudit


STEPS = 10
GRADIENT_STEPS = (1, 3, 10)


def dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def autocast():
    return dict(enabled=torch.is_autocast_enabled("cuda"),
                dtype=str(torch.get_autocast_dtype("cuda")).removeprefix("torch."))


class CoordinateAdamAudit(HybridAdamAudit):
    def __init__(self, model, seed):
        super().__init__(model, "Full10", seed, "clean")
        self.order = []
        self.gradients = {}
        self.preclip = []
        self.capture_seconds = 0.0

    def factor_signature(self):
        arrays = {entry["name"]: export(self.factors[entry["name"]]) for entry in self.order}
        return signature(arrays)

    def before(self, opt, args, kwargs):
        super().before(opt, args, kwargs)
        step = self.updates + 1
        if step not in GRADIENT_STEPS:
            return
        started = time.perf_counter()
        if step == 1:
            offset = 0
            for name, parameter in sorted(self.factors.items()):
                if parameter.dtype != torch.float32 or parameter.grad.dtype != torch.float32:
                    raise ValueError("Unexpected LoRA parameter or gradient dtype")
                count = parameter.numel()
                self.order.append(dict(name=name, offset=offset, count=count, shape=list(parameter.shape)))
                offset += count
            self.initial = self.factor_signature()
        # Adam's pre-hook runs after the upstream clipping call. Preserve all signs
        # and values in a single bulk CPU transfer in the documented factor order.
        vector = torch.cat([self.factors[row["name"]].grad.detach().reshape(-1) for row in self.order])
        self.gradients[f"step_{step}"] = vector.cpu().numpy()
        self.capture_seconds += time.perf_counter() - started

    def after(self, opt, args, kwargs):
        super().after(opt, args, kwargs)
        print("TCO_ADAM_UPDATE", self.updates, *peaks(), flush=True)


def native_pose_observer(native, observe, **kwargs):
    """Read stock dtypes inside the released kernel while leaving its operations intact."""
    def profile(frame, event, result):
        if frame.f_code is native.__code__ and event == "return" and result is not None:
            observe({key: frame.f_locals[key] for key in ("gt_poses", "RtR", "trace", "t_gt")})

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        return native(**kwargs)
    finally:
        sys.setprofile(previous)


def run(job, packet, out):
    from gsplat.cuda._backend import _C
    from utils.geometry import extrinsics_to_se3, invert_se3, pose_encoding_to_extri_intri

    arm, seed, origin = job["arm"], job["seed"], job["origin_m"]
    if (arm not in ("stock", "stable") or job["steps"] != STEPS or len(set(job["frames"])) != 5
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
    audit = CoordinateAdamAudit(model, seed)
    place(model, audit.path)
    placement = clock() - start
    torch.cuda.manual_seed(seed)

    images = supplied["images"].cuda().unsqueeze(0)
    prior = wrapped_w2c.cuda()
    K = torch.from_numpy(supplied["intrs"]).cuda().unsqueeze(0)
    target = relative64.float().cuda() if arm == "stable" else None

    native_loss = base.tco_module.compute_tco_losses
    native_pose = tco_loss.direct_pose_energy
    native_render = tco_loss.depth_multiview_consistency_energy
    native_perm = torch.randperm
    native_clip = torch.nn.utils.clip_grad_norm_
    losses, pose_calls, render_calls, orders, camera_calls = [], [], [], [], []
    boundaries = {}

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

            if arm == "stable":
                if not (pose_args["canonicalize_to_first_view"] and pose_args["pose_type"] == "abs"
                        and pose_args["rot_loss_type"] == "angle" and pose_args["trans_loss_type"] == "normed_l1"):
                    raise ValueError("Released pose objective changed")
                with torch.autocast("cuda", enabled=False):
                    e, _ = pose_encoding_to_extri_intri(pred["pose_enc"].float(), build_intrinsics=False)
                    candidate = invert_se3(extrinsics_to_se3(e))
                    rotation, translation = stable_pose_energy(candidate, target, observe=observe)
            else:
                rotation, translation = native_pose_observer(native_pose, observe, **pose_args)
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
