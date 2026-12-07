"""Run one independent six120 A40 model job and export predicted-camera geometry."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch


STEPS = {"FrozenVGGT": 0, "TCO10": 10, "TCO40": 40,
         "PackedStorage10": 10, "PackedStorage40": 40}
RASTERS = ((154, 518), (392, 518))
LORA_TENSORS = 384


def validate_job(job):
    arm = job["arm"]
    profile = job["execution_profile"]
    if (arm not in STEPS or type(job["steps"]) is not int or job["steps"] != STEPS[arm]
            or type(job["seed"]) is not int or job["seed"] not in (7, 42)
            or tuple(job["raster"]) not in RASTERS):
        raise ValueError("Unregistered six120 model arm, update count, seed or raster")
    if arm == "FrozenVGGT":
        valid = profile == "frozen" and job["lr"] is None and job["seed"] == 7
    elif arm.startswith("PackedStorage"):
        valid = profile == "packed_storage" and job["lr"] in (0.0003, 0.001)
    elif profile == "common_retained_taps":
        valid = job["lr"] == 0.0003 and job["seed"] == 7
    else:
        valid = profile == "strict_native" and job["lr"] in (0.0003, 0.001)
    if not valid or job["seed"] == 42 and job["lr"] != 0.001:
        raise ValueError("Unregistered six120 model profile, learning rate or seed")


def progress(stage):
    print(f"TCO_PROGRESS {stage}", flush=True)


def packet_inputs(job, packet):
    # run_experiment sets the upstream import paths used by the existing loader.
    import run_experiment  # noqa: F401
    from run_tco_final_ln_model import inputs

    data, digest = inputs(packet, job["input_file_sha256"], fixed=False)
    if (digest != job["input_sha256"] or list(data["images"].shape[-2:]) != list(job["raster"])
            or (data["intrs"][:, (0, 1), (0, 1)] <= 0).any()):
        raise ValueError("Decoded arrays or raster differ from the registered window")
    return data, digest


def frozen_points(model, images):
    import torch
    from run_tco_frozen_prefix import export
    from utils.geometry import (extrinsics_to_se3, pose_encoding_to_extri_intri,
                                unproject_depth_to_world_points_torch)

    # Only the RGB tensor reaches the model. Both exports use this one forward.
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        prediction = model(images.cuda().unsqueeze(0))
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        extr, intr = pose_encoding_to_extri_intri(prediction["pose_enc"], image_size_hw=images.shape[-2:],
                                                  build_intrinsics=True)
        points = unproject_depth_to_world_points_torch(prediction["depth"].float(),
                                                      extrinsics_to_se3(extr).float(), intr.float())
        return dict(direct=export(prediction["world_points"][0]), depth=export(points[0]))


def configure_adaptation(model, packed, bridge, seed, tapes):
    from run_tco_official_7scenes_a40_model import bind_common_lifetimes
    from tco_frozen_prefix import install
    from tco_frontier_depth_storage import install_storage_backward
    from tco_frontier_projection import pack_model, use_direct_restore

    if bridge:
        install(model, "four", seed)
    if not packed:
        return {}
    bind_common_lifetimes(model)
    # Keep native setup and emulate its initialization directly in FP32 before
    # any random draw can depend on the packed base dtype.
    native_setup = model.setup_lora_adapters
    packing = pack_model(model)
    model.setup_lora_adapters = native_setup
    use_direct_restore(model)
    install_storage_backward(model.depth_head, tapes.append, views=5)
    return packing


def adapted_points(model, data, cfg, packing, bridge):
    import run_experiment as base
    import torch
    from peft.lora import LoRALayer
    from tco_frontier_projection import AmpLinear

    updates = 0
    permutations = []
    state = {}
    native_setup = model.backbone_peft_setup
    native_loss = base.tco_module.compute_tco_losses
    native_perm = torch.randperm
    native_reset = LoRALayer.reset_parameters

    def reset_in_fp32(layer):
        if isinstance(layer.original_layer, AmpLinear):
            for name in ("lora_A", "lora_B"):
                setattr(layer, name, torch.nn.Parameter(getattr(layer, name).float()))
            packing["fp32_factors_reinitialized"] += 2
        native_reset(layer)

    def rng_digest():
        return {device: hashlib.sha256(value.numpy().tobytes()).hexdigest() for device, value in
                (("cpu", torch.get_rng_state()), ("cuda", torch.cuda.get_rng_state()))}

    def updated(*_args):
        nonlocal updates
        updates += 1
        progress(f"adam {updates}")

    def setup(*args, **kwargs):
        state["rng_before"] = rng_digest()
        optimizer, params = native_setup(*args, **kwargs)
        if (type(optimizer) is not torch.optim.Adam or len(params) != LORA_TENSORS
                or any(p.dtype != torch.float32 or 4 not in p.shape for p in params)
                or any(group["lr"] != cfg.tco_lr for group in optimizer.param_groups)
                or kwargs["lora_rank"] != 4 or kwargs["lora_alpha"] != 16 or kwargs["lora_dropout"] != 0):
            raise ValueError("Unexpected full-decoder LoRA or Adam configuration")
        state["optimizer"] = optimizer
        state["rng_after"] = rng_digest()
        initial_values = torch.cat([p.detach().reshape(-1) for p in params]).cpu().numpy()
        state["initial"] = hashlib.sha256(initial_values.tobytes()).hexdigest()
        optimizer.register_step_post_hook(updated)
        progress("adapter_setup " + json.dumps({key: state[key] for key in ("initial", "rng_before", "rng_after")},
                                               sort_keys=True))
        return optimizer, params

    def perm(*args, **kwargs):
        order = native_perm(*args, **kwargs)
        if order.is_cuda and order.numel() == 5 and kwargs.get("generator") is None:
            permutations.append(order.detach())
        return order

    def loss(*args, **kwargs):
        if kwargs["depths"] is not None or kwargs["depth_masks"] is not None:
            raise ValueError("Reference depth reached the model")
        with patch.object(torch, "randperm", perm):
            return native_loss(*args, **kwargs)

    if bridge:
        # Replay the archived renderer RNG boundary and name-seeded adapters.
        torch.cuda.manual_seed(cfg.seed)
    reset_context = patch.object(LoRALayer, "reset_parameters", reset_in_fp32) if packing else nullcontext()
    with reset_context, patch.object(model, "backbone_peft_setup", setup), \
            patch.object(base.tco_module, "compute_tco_losses", loss):
        points = base.infer_mv_pointclouds_w_priors_v2(data, model, cfg)
    torch.cuda.synchronize()
    end = time.perf_counter()
    orders = [order.cpu().tolist() for order in permutations]
    counts = [int(value["step"]) for value in state["optimizer"].state.values()]
    if (updates != cfg.tco_steps or counts != [cfg.tco_steps] * LORA_TENSORS
            or len(orders) != cfg.tco_steps or any(sorted(order) != list(range(5)) for order in orders)):
        raise ValueError("Incomplete optimizer updates or view permutations")
    return dict(pred_pts=points), end, dict(completed_adam_updates=updates, optimizer_tensors=len(counts),
        lora_initial_sha256=state["initial"],
        lora_rng_before_sha256=state["rng_before"], lora_rng_after_sha256=state["rng_after"],
        lora_initializer="archived_name_seeded" if bridge else "upstream", view_permutations=orders)


def run(job, packet, out, checkpoint, local=False):
    import numpy as np
    import run_experiment as base
    import torch
    from run_profiled_d0 import sha, write_new
    from run_tco_courtyard_camera import seed_model
    from run_tco_final_ln_model import CAP, warm_local
    from run_tco_official_7scenes_a40_model import warm_a40
    from tco_frozen_prefix import TAPS
    from tco_native_stalls_quality_capacity_protocol import GSPLAT
    from vggt.models.vggt import VGGT

    validate_job(job)
    if any((out / name).exists() for name in ("prediction.npz", "prediction.part", "complete.json",
                                             "complete.json.part", "failed.json")):
        raise ValueError("Model outputs already exist for this attempt")
    data, input_digest = packet_inputs(job, packet)
    frozen = job["arm"] == "FrozenVGGT"
    packed = job["execution_profile"] == "packed_storage"
    bridge = job["execution_profile"] == "common_retained_taps"
    common = packed or bridge
    if not frozen:
        from gsplat.cuda._backend import _C

        if sha(_C.__file__) != GSPLAT:
            raise ValueError("Unregistered sm_86 renderer binary")
    fraction = warm_local() if local else warm_a40()
    seed_model(job["seed"])
    progress("warmup")
    cfg = None
    if not frozen:
        cfg = base.OmegaConf.load(base.ROOT / "configs/7scenes_baseline.yaml")
        cfg.tco_steps, cfg.tco_lr, cfg.seed = job["steps"], job["lr"], job["seed"]
    free, total = torch.cuda.mem_get_info()
    cold = time.perf_counter()
    model_type = VGGT if frozen else base.tco_module.TCO_VGGT_LoRA
    model = model_type.from_pretrained(str(checkpoint), enable_track=False).eval()
    loaded = time.perf_counter()
    progress("checkpoint")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tapes = []
    packing = {} if frozen else configure_adaptation(model, packed, bridge, job["seed"], tapes)
    model.cuda()
    torch.cuda.synchronize()
    placed = time.perf_counter()
    progress("placement")
    if frozen:
        arrays = frozen_points(model, data["images"])
        torch.cuda.synchronize()
        end = time.perf_counter()
        audit = dict(completed_adam_updates=0, optimizer_tensors=0, lora_initial_sha256=None,
                     lora_rng_before_sha256=None, lora_rng_after_sha256=None,
                     lora_initializer=None, view_permutations=[])
    else:
        arrays, end, audit = adapted_points(model, data, cfg, packing, bridge)
    progress("reconstruction")

    shape = (5, *job["raster"], 3)
    if any(value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all()
           for value in arrays.values()):
        raise ValueError("Invalid native FP32 point cloud")
    path_counts = Counter(tape["path"] for tape in tapes)
    if packed and (len(tapes) != job["steps"] or packing["fp32_factors_reinitialized"] != LORA_TENSORS
                   or set(path_counts) - {"compressed", "dense_fallback", "zero"}
                   or any(tape["native_views"] != 5 for tape in tapes)):
        raise ValueError("Incomplete native source-storage backward or FP32 packing receipt")

    artifact = out / "prediction.npz"
    partial = out / "prediction.part"
    with partial.open("xb") as handle:
        np.savez(handle, **arrays)
    partial.replace(artifact)
    memory = torch.cuda.memory_stats()
    receipt = dict(job=job, **audit, input_sha256=input_digest, predictions_sha256=sha(artifact),
        raster_shape=list(data["images"].shape), pointcloud_shape=list(shape),
        exported_arrays=list(arrays), complete_decoder_stages=24,
        retained_taps=list(TAPS if common else range(24)), packing=packing, direct_parameter_restore=packed,
        frozen_patch_embed_released_after_native_extraction=common,
        depth_backward=None if frozen else "source_storage" if packed else "ordinary",
        depth_storage_tapes=tapes, depth_storage_path_counts=dict(path_counts),
        configuration=None if cfg is None else base.OmegaConf.to_container(cfg, resolve=True),
        timing_scope="placement through both frozen point exports" if frozen else
                     "placement including packing through native predicted-camera point export",
        cold_seconds=end-cold, checkpoint_seconds=loaded-cold, scene_seconds=end-start,
        placement_seconds=placed-start, inference_seconds=end-placed,
        peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
        cuda_free_bytes_before=free, cuda_total_bytes=total, allocation_retries=memory["num_alloc_retries"],
        oom_count=memory["num_ooms"], gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
        cuda_version=torch.version.cuda, cap_bytes=CAP if local else None, cap_fraction=fraction,
        gsplat_sha256=None if frozen else GSPLAT, autocast_dtype="bfloat16")
    completion = out / "complete.json.part"
    write_new(completion, receipt)
    completion.replace(out / "complete.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("/data/checkpoints/VGGT-1B"))
    parser.add_argument("--local", action="store_true", help="Use the qualified RTX 3080 preflight profile")
    parser.add_argument("--validate-inputs", action="store_true", help="Check job and packet on CPU without a model")
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    if args.validate_inputs:
        validate_job(job)
        _, digest = packet_inputs(job, args.packet)
        print(digest)
        return
    try:
        run(job, args.packet, args.job.parent, args.checkpoint, local=args.local)
    except Exception as error:
        import torch
        from run_profiled_d0 import write_new

        failed = args.job.parent / "failed.json"
        if not failed.exists() and not (args.job.parent / "complete.json").exists():
            write_new(failed, dict(type=type(error).__name__, message=str(error),
                peak_allocated=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,
                peak_reserved=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None))
        raise


if __name__ == "__main__":
    main()
