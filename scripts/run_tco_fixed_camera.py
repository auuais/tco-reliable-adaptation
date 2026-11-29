"""Run one sealed, five-view, same-update TCO case. Only RGB and camera priors enter this process."""
import argparse
from contextlib import ExitStack
import faulthandler
import json
import math
import os
from pathlib import Path
import resource
import time
from unittest.mock import patch

import numpy as np
import torch
import run_experiment as base
import tco_loss
from run_profiled_d0 import sha, write_new
from run_tco_courtyard_camera import seed_model
from run_tco_final_ln_model import CAP, inputs, warm_local
from run_tco_frozen_prefix import CHECKPOINT, export, signature
from tco_fixed_camera_policy import FIXED, STEPS, FixedRig, gauge, homogeneous, prefix_digest, visibility_observer
from tco_frozen_prefix import place
from tco_native_stalls_quality_capacity_protocol import GSPLAT
from tco_one_percent_protocol import ALLOCATOR, ROOT
from tco_two_track_hybrid import HybridAdamAudit
from utils.geometry import extrinsics_to_se3, pose_encoding_to_extri_intri, unproject_depth_to_world_points_torch


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def peaks():
    return torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()


@torch.no_grad()
def cloud(depth, extr, intr):
    with torch.autocast("cuda", enabled=False):
        return unproject_depth_to_world_points_torch(depth.float(), extr.float(), intr.float())[0].cpu().numpy()


def series(values):
    return [float(x) for x in values]


def run(job, packet, out, gradient_fixture=None):
    import gsplat
    from gsplat.cuda._backend import _C
    arm, steps, seed = job["arm"], job["steps"], job["seed"]
    engineering = job.get("profile", "clean") == "engineering"
    fixed = arm in FIXED
    auxiliary = arm == "Fixed10FrozenScaleAux"
    skip = job.get("skip_camera_head", fixed and not auxiliary)
    reuse = job.get("reuse_prefix", True)
    if (arm not in STEPS or sha(_C.__file__) != GSPLAT or len(set(job["frames"])) != 5
            or job.get("profile", "clean") not in ("clean", "engineering")
            or (engineering and (not fixed or steps not in (1, 2, 10)))
            or (not engineering and (steps != STEPS[arm] or not reuse or skip != (fixed and not auxiliary)))
            or skip and (not fixed or auxiliary)):
        raise ValueError("Unexpected arm, engineering variant, frames or rasterizer")
    if engineering:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    vjp = None
    if job.get("gradient_fixture_mode") is not None:
        from tco_fixed_camera_vjp import RendererVjp
        vjp = RendererVjp(job, gradient_fixture)
    elif gradient_fixture is not None:
        raise ValueError("A renderer VJP input is restricted to registered replay jobs")
    fraction = warm_local()
    seed_model(seed)
    supplied, input_id = inputs(packet, job["input_file_sha256"], fixed=False)
    if input_id != job["input_sha256"]:
        raise ValueError("Decoded model packet differs")
    cfg = dict(base.OmegaConf.load(ROOT / "configs/7scenes_baseline.yaml"))
    cfg.update(tco_steps=steps, tco_lr=0.0003, lambda_depth=0)
    del cfg["device"], cfg["seed"]
    if fixed and not auxiliary:
        cfg.update(lambda_pose=0.0, lambda_intrinsics=0.0)
    if (cfg["lambda_mv_consistency"] != 0.2 or cfg["mv_rgb_weight"] != 1 or cfg["mv_depth_weight"]
            or cfg["mv_normal_weight"] or cfg["lambda_redundancy"] or cfg["lora_rank"] != 4
            or cfg["lora_alpha"] != 16 or cfg["lora_dropout"] != 0):
        raise ValueError("Changed TCO objective or LoRA configuration")
    cold = time.perf_counter()
    model = base.tco_module.TCO_VGGT_LoRA.from_pretrained(CHECKPOINT, enable_track=False).eval()
    loaded = time.perf_counter()
    prefix_before = prefix_digest(model) if engineering else None
    native_loss = base.tco_module.compute_tco_losses
    native_perm = torch.randperm
    camera_head = model.camera_head
    calls, history, orders, visibility = [], [], [], []
    initial = {}
    render_state = {}
    start_free, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    audit = HybridAdamAudit(model, "Cache10" if fixed else arm, seed, "fixed" if engineering else "clean")
    path = audit.path
    if fixed:
        path.reuse = reuse
    place(model, path)
    placement = clock() - start
    torch.cuda.manual_seed(seed)
    images = supplied["images"].cuda().unsqueeze(0)
    prior = torch.from_numpy(supplied["extrs"]).cuda().unsqueeze(0)
    K = torch.from_numpy(supplied["intrs"]).cuda().unsqueeze(0)
    rig = FixedRig(prior, K, learned_scale=arm == "Fixed10") if fixed else None
    original_forward = model.forward_original_vggt

    def get_initial(rgb):
        tokens, pred = original_forward(rgb)
        initial["w2c"] = pred["extrinsics"].detach()
        if fixed:
            rig.initialize(initial["w2c"])
            if skip:
                # The graph omits the camera and every dependent native point readout.
                # Only the final diagnostic will run this head again.
                model.camera_head = None
                initial["tokens"] = tokens
        return tokens, pred

    def permutation(*args, **kwargs):
        value = native_perm(*args, **kwargs)
        if value.is_cuda and value.numel() == 5:
            orders.append(value.detach())
        return value

    def loss(*args, **kwargs):
        if kwargs["depths"] is not None or kwargs["depth_masks"] is not None:
            raise ValueError("Dense supervision reached adaptation")
        pred = kwargs["predictions"]
        step = len(history) + 1
        if vjp is not None:
            raw_boundary = vjp.observe(step, pred, rig.a)
        if skip:
            # Upstream selects its VGGT branch by testing these keys. The fixed
            # renderer supplies its own rays, and auxiliary losses are disabled.
            kwargs["predictions"] = {**pred, "camera_poses": rig.c2w, "intrinsics": rig.K}
        if engineering:
            render_state["raw"] = pred["depth"].detach()
        with patch.object(torch, "randperm", permutation):
            if vjp is not None and vjp.mode == "replay":
                with torch.no_grad():
                    value, terms = native_loss(*args, **kwargs)
                value = vjp.surrogate(step, value, raw_boundary)
            else:
                value, terms = native_loss(*args, **kwargs)
        history.append(value.detach())
        return value, terms

    def capture_camera(_model, _args, _outputs):
        calls.append(audit.updates)

    with ExitStack() as stack:
        stack.callback(camera_head.register_forward_hook(capture_camera).remove)
        stack.enter_context(patch.object(model, "forward_original_vggt", get_initial))
        if fixed:
            setup = model.backbone_peft_setup

            def with_scalar(*args, **kwargs):
                optimizer, params = setup(*args, **kwargs)
                rig.attach_scale(optimizer)
                return optimizer, params

            stack.enter_context(patch.object(model, "backbone_peft_setup", with_scalar))
            physical_renderer = rig.renderer(tco_loss.depth_multiview_consistency_energy)
            stack.enter_context(patch.object(tco_loss, "depth_multiview_consistency_energy", physical_renderer))
        if engineering:
            observed = visibility_observer(gsplat.rasterization_2dgs, lambda: rig.metric(render_state["raw"]),
                                           lambda: orders[-1], visibility)
            stack.enter_context(patch.object(gsplat, "rasterization_2dgs", observed))
            # Same saved-tensor placement in all untimed qualification twins.
            stack.enter_context(torch.autograd.graph.save_on_cpu(pin_memory=False))
        stack.enter_context(patch.object(base.tco_module, "compute_tco_losses", loss))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(images, gt_extrinsics=prior, gt_intrinsics=K, sample_idx=1,
                         scene_name=job["room"].replace("/", "-"), **cfg)

    raw, confidence = pred["depth"].detach(), pred["depth_conf"].detach()
    pred_extr, pred_intr = pred.get("extrinsics"), pred.get("intrinsics")
    del pred
    # Native model pass is common to both readouts for the traditional arms.
    # Branch the isolated readout stopwatch here; never sum two deployments.
    branch = clock()
    shared_peak = peaks()
    cache = None if path is None else dict(builds=path.builds, hits=path.hits,
                        prefix_stages=path.prefix_stages, bytes=path.cached_bytes)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        if fixed:
            z, extr, intr = rig.metric(raw), rig.w2c, rig.K
        else:
            z, extr, intr = raw, pred_extr, pred_intr
        canonical = cloud(z, extr, intr)
    primary_end = clock()
    allocated, reserved = map(max, zip(shared_peak, peaks()))
    end_free, _ = torch.cuda.mem_get_info()
    stats = torch.cuda.memory_stats()
    readouts = {}
    if fixed:
        supplied_seconds, supplied_alloc, supplied_res = primary_end-start, allocated, reserved
        final_scale_metric = None
        readouts["canonical_supplied"] = canonical
    else:
        torch.cuda.reset_peak_memory_stats()
        alt = clock()
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            w2c = homogeneous(prior.float())
            scale, final_scale_metric = gauge(w2c, pred_extr)
            readouts["canonical_supplied"] = cloud(scale * raw.float(), w2c, K)
        supplied_seconds = (branch - start) + (clock() - alt)
        supplied_alloc, supplied_res = map(max, zip(shared_peak, peaks()))
    diagnostic_start = clock()
    with torch.no_grad():
        if skip:
            model.camera_head = camera_head
            # Recompute the final tokens in its native mixed-precision context;
            # no diagnostic token copies or extra final-camera call enter primary time.
            B, S, _, H, W = images.shape
            with torch.autocast("cuda", dtype=torch.bfloat16):
                taps, _ = model.aggregate_with_patch_tokens(initial["tokens"], B, S, H, W, use_checkpoint=False)
            with torch.autocast("cuda", enabled=False):
                enc = camera_head(taps)[-1]
                e, pred_intr = pose_encoding_to_extri_intri(enc, image_size_hw=(H,W), build_intrinsics=True)
                pred_extr = extrinsics_to_se3(e)
            del taps
        w2c = homogeneous(prior.float())
        if fixed:
            s0, initial_scale = rig.s0, rig.scale_report
            scale, final_scale_metric = gauge(w2c, pred_extr)
            readouts["canonical_native"] = cloud(z.float() / scale, pred_extr, pred_intr)
        else:
            s0, initial_scale = gauge(w2c, initial["w2c"])
            readouts["canonical_native"] = canonical
        readouts["canonical_shared_s0"] = cloud(raw.float() * s0, w2c, K)
    diagnostic_seconds = clock()-diagnostic_start
    arrays = dict(canonical=canonical, depth=export(z), depth_conf=export(confidence),
                  extrinsics=export(extr), intrinsics=export(intr))
    verify = audit.finish()
    prefix_after = prefix_digest(model) if engineering else None
    scalar = series(rig.trajectory) if fixed else []
    scalar_grad = series(rig.scalar_gradients) if fixed else []
    adam_a = int(audit.optimizer.state[rig.a]["step"]) if arm == "Fixed10" else 0
    view_orders = [order.cpu().tolist() for order in orders]
    losses = series(history)
    if (audit.updates != steps or len(losses) != steps or len(view_orders) != steps
            or any(sorted(v) != list(range(5)) for v in view_orders)
            or fixed and (rig.calls != steps or len(scalar) != steps+1 or audit.steps != [192]*steps)
            or (arm == "Fixed10" and (adam_a != steps or len(scalar_grad) != steps))
            or (engineering and (prefix_before != prefix_after or len(visibility) != steps))
            or (not 0 < allocated <= CAP or not 0 < supplied_alloc <= CAP)
            or len(calls) != (1 if skip or arm == "ZERO" else steps+2)
            or canonical.shape != (5, *supplied["images"].shape[-2:], 3) or canonical.dtype != np.float32
            or any(not np.isfinite(v).all() for v in (*arrays.values(), *readouts.values()))
            or not all(map(math.isfinite, losses+scalar+scalar_grad))):
        raise ValueError("Invalid geometry, signed update, camera count, support, gauge, cap or optimizer receipt")
    np.savez_compressed(out/"prediction.npz", **arrays)
    np.savez_compressed(out/"readouts.npz", **readouts)
    signed_sha = None
    if engineering:
        np.savez_compressed(out/"fixed_signed_gradients.npz", **audit.signed)
        signed_sha = sha(out/"fixed_signed_gradients.npz")
    result = dict(job)
    if vjp is not None:
        result.update(vjp.finish(out, rig.scalar_gradients))
    result.update(input_sha256=input_id, predictions_sha256=sha(out/"prediction.npz"), output_sha256=signature(arrays),
        readouts_sha256=sha(out/"readouts.npz"), readouts_array_sha256=signature(readouts),
        completed_adam_updates=audit.updates, adam_state_counts=verify, active_counts=audit.steps,
        rank=4, alpha=16, lora_lr=0.0003, scalar_lr=0.0003 if arm=="Fixed10" else None,
        initial_scale=initial_scale, final_predicted_scale=final_scale_metric, scalar_trajectory=scalar,
        scalar_gradient_trajectory=scalar_grad, scalar_adam_updates=adam_a, provided_renderer_calls=rig.calls if fixed else 0,
        camera_head_calls=len(calls), diagnostic_camera_calls=int(skip), signed_qualification=engineering,
        fixed_signed_gradients_sha256=signed_sha, lora_initial_sha256=audit.initial if engineering else None,
        prefix_immutable=prefix_before==prefix_after if engineering else None, prefix_before_sha256=prefix_before,
        prefix_after_sha256=prefix_after, view_permutations=view_orders, losses=losses,
        per_view_visibility=[dict(positive_weight=row[0].tolist(),mean_weight=row[1].tolist(),
                                  valid_depth_fraction=row[2].tolist()) for row in visibility],
        depth_range_mm=[float(arrays["depth"].min()*1000),float(arrays["depth"].max()*1000)] if fixed else None,
        depth_range=[float(arrays["depth"].min()),float(arrays["depth"].max())],
        confidence_per_view=arrays["depth_conf"].reshape(5,-1).mean(1,dtype=np.float64).tolist(),
        valid_fraction_per_view=(arrays["depth"].reshape(5,-1)>0).mean(1).tolist(),
        cache=cache,
        raster_shape=list(supplied["images"].shape), scene_seconds=primary_end-start,
        cold_seconds=primary_end-cold, checkpoint_seconds=loaded-cold, placement_seconds=placement,
        shared_model_seconds=branch-start, primary_readout_seconds=primary_end-branch,
        supplied_scene_seconds=supplied_seconds, supplied_readout_seconds=supplied_seconds-(branch-start),
        diagnostic_seconds=diagnostic_seconds, peak_allocated=allocated, peak_reserved=reserved,
        supplied_peak_allocated=supplied_alloc,supplied_peak_reserved=supplied_res,
        cap_bytes=CAP,cap_mib=8960,cuda_free_before=start_free,cuda_free_after=end_free,cuda_device_total=total,
        allocation_retries=stats.get("num_alloc_retries"),oom_count=stats.get("num_ooms"),
        host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                     allocator=ALLOCATOR,fraction=fraction,gsplat_sha256=GSPLAT),rental_compute_usd=0)
    write_new(out/"complete.json", result)
    print(job["id"], "complete", steps, "updates,", round(primary_end-start,3), "seconds",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--gradient-fixture", type=Path, help="Sealed renderer VJPs, required only for replay")
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    faulthandler.dump_traceback_later(150,repeat=True)
    try:
        run(job,args.inputs,args.out,args.gradient_fixture)
    except Exception as exc:
        write_new(args.out/"failed.json",dict(id=job["id"],error_type=type(exc).__name__,message=str(exc),rental_compute_usd=0))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
