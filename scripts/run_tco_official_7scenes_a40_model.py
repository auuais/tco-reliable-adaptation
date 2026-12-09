"""Produce the official native VGGT point array from one RGB/camera-only packet."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import run_experiment as base
from run_profiled_d0 import sha, write_new
from run_tco_courtyard_camera import seed_model
from run_tco_final_ln_model import CAP, warm_local
from tco_frozen_prefix import SceneAggregator, TAPS
from tco_frontier_depth_storage import install_storage_backward
from tco_frontier_projection import AmpLinear, pack_model, use_direct_restore
from tco_native_stalls_quality_capacity_protocol import GSPLAT
from tco_one_percent_protocol import ALLOCATOR
from peft.lora import LoRALayer


def bind_common_lifetimes(model):
    """Retain the four native taps consumed by the camera and depth heads."""
    model.point_head = None
    model.aggregate_with_patch_tokens = SceneAggregator(model, start=0, reuse=False, stream=False)
    extract = model.extract_patch_tokens
    initial_forward = model.forward_original_vggt

    def extract_and_release(images):
        tokens = extract(images)
        model.aggregator.patch_embed.to("cpu")
        torch.clear_autocast_cache()
        torch.cuda.empty_cache()
        return tokens

    def clear_initial_operands(images):
        outputs = initial_forward(images)
        torch.clear_autocast_cache()
        torch.cuda.empty_cache()
        return outputs

    model.extract_patch_tokens = extract_and_release
    model.forward_original_vggt = clear_initial_operands


def warm_a40(*, capped=False):
    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA A40"
            or torch.cuda.get_device_capability() != (8, 6) or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_device_properties(0).total_memory < 44 * 2**30
            or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != ALLOCATOR):
        raise ValueError("Expected one NVIDIA A40 with BF16 and the registered allocator")
    # A fresh-model comparison may construct multiple workers in one process.
    # Accept an already-installed matching cap, but reject unrelated allocator settings.
    fraction = CAP / torch.cuda.get_device_properties(0).total_memory if capped else 1.0
    previous = torch.cuda.get_per_process_memory_fraction()
    if previous != 1.0 and abs(previous - fraction) > 1e-7:
        raise ValueError("Unexpected initial A40 allocator fraction")
    if capped:
        torch.cuda.set_per_process_memory_fraction(fraction)
    if abs(torch.cuda.get_per_process_memory_fraction() - fraction) > 1e-7:
        raise ValueError("A40 allocator cap readback failed")
    warm = torch.ones((256, 256), device="cuda")
    (warm @ warm).sum().item()
    del warm
    torch.cuda.empty_cache()
    return torch.cuda.get_per_process_memory_fraction()


def run(job, packet, out, checkpoint):
    from gsplat.cuda._backend import _C

    cloud = job.get("device_profile") == "a40"
    common = job["execution_profile"] == "common_retained_taps"
    packed = job["arm"].startswith("PackedStorage")
    strict = cloud and job["execution_profile"] == "strict_native" and job["arm"] == "TCO40"
    if (sha(_C.__file__) != GSPLAT or sha(packet) != job["input_file_sha256"]
            or not (common or strict)):
        raise ValueError("Mismatched native rasterizer or model packet")
    fraction = warm_a40() if cloud else warm_local()

    def progress(stage):
        if cloud:
            print(f"TCO_PROGRESS {stage}", flush=True)

    progress("warmup")
    with np.load(packet, allow_pickle=False) as saved:
        if set(saved.files) != {"images", "extrs", "intrs", "ind"}:
            raise ValueError("Expected only RGB, camera priors and keyframe IDs")
        if saved["ind"].tolist() != job["frames"]:
            raise ValueError("Unexpected keyframe IDs")
        input_data = {key: saved[key] for key in ("images", "extrs", "intrs")}
    rgb = input_data["images"]
    if (rgb.shape[:2] != (len(job["frames"]), 3) or rgb.shape[-1] != 518
            or any(not np.isfinite(value).all() for value in input_data.values())):
        raise ValueError("Invalid official model inputs")
    input_data["images"] = torch.from_numpy(rgb)
    cfg = base.OmegaConf.load(base.ROOT / "configs/7scenes_baseline.yaml")
    cfg.tco_steps, cfg.seed = job["steps"], job["seed"]
    seed_model(cfg.seed)
    timings, state, permutations, tapes = [], {}, [], []
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    cold = time.perf_counter()
    model = base.tco_module.TCO_VGGT_LoRA.from_pretrained(
        str(checkpoint), enable_track=False).eval()
    loaded = time.perf_counter()
    progress("checkpoint")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if common:
        bind_common_lifetimes(model)
    packing = {}
    if packed:
        native_setup = model.setup_lora_adapters
        packing = pack_model(model)
        model.setup_lora_adapters = native_setup
        use_direct_restore(model)
        install_storage_backward(model.depth_head, tapes.append, views=len(job["frames"]))
    model.to("cuda")
    torch.cuda.synchronize()
    placed = time.perf_counter()
    progress("placement")
    native_reset = LoRALayer.reset_parameters
    native_setup = model.backbone_peft_setup
    native_loss = base.tco_module.compute_tco_losses
    native_randperm = torch.randperm

    def reset_in_fp32(layer):
        if isinstance(layer.original_layer, AmpLinear):
            for name in ("lora_A", "lora_B"):
                setattr(layer, name, torch.nn.Parameter(getattr(layer, name).float()))
            packing["fp32_factors_reinitialized"] += 2
        native_reset(layer)

    def audited_setup(*args, **kwargs):
        state["rng_before"] = dict(cpu=torch.get_rng_state().tolist(), cuda=torch.cuda.get_rng_state().tolist())
        optimizer, params = native_setup(*args, **kwargs)
        if (len(params) != 384 or any(p.dtype != torch.float32 or 4 not in p.shape for p in params)
                or kwargs["lr"] != 0.001 or kwargs["lora_rank"] != 4 or kwargs["lora_alpha"] != 16):
            raise ValueError("Unexpected official full-scope LoRA/Adam setup")
        state["optimizer"] = optimizer
        state["rng_after"] = dict(cpu=torch.get_rng_state().tolist(), cuda=torch.cuda.get_rng_state().tolist())
        state["initial"] = torch.cat([p.detach().reshape(-1) for p in params])
        def updated(*_args):
            timings.append(time.perf_counter())
            progress(f"adam {len(timings)}")

        optimizer.register_step_post_hook(updated)
        progress("adapter setup")
        return optimizer, params

    def audited_perm(*args, **kwargs):
        order = native_randperm(*args, **kwargs)
        if order.is_cuda and order.numel() == len(job["frames"]) and kwargs.get("generator") is None:
            permutations.append(order.detach())
        return order

    def audited_loss(*args, **kwargs):
        if kwargs["depths"] is not None or kwargs["depth_masks"] is not None:
            raise ValueError("Reference depth reached the model")
        with patch.object(torch, "randperm", audited_perm):
            return native_loss(*args, **kwargs)

    reset_context = patch.object(LoRALayer, "reset_parameters", reset_in_fp32) if packed else nullcontext()
    with reset_context, patch.object(model, "backbone_peft_setup", audited_setup), \
            patch.object(base.tco_module, "compute_tco_losses", audited_loss):
        pred = base.infer_mv_pointclouds_w_priors_v2(
            input_data, model, cfg, sample_idx=job["sequence_index"], scene_name=job["sequence"].replace("/", "-"))
    torch.cuda.synchronize()
    end = time.perf_counter()
    progress("reconstruction")
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    memory = torch.cuda.memory_stats()
    orders = [order.cpu().tolist() for order in permutations]
    adam_steps = [int(value["step"]) for value in state["optimizer"].state.values()]
    initial = hashlib.sha256(state["initial"].cpu().numpy().tobytes()).hexdigest()
    if (len(timings) != cfg.tco_steps or adam_steps != [cfg.tco_steps] * 384
            or len(orders) != cfg.tco_steps
            or any(sorted(order) != list(range(len(job["frames"]))) for order in orders)
            or pred.shape != (rgb.shape[0], *rgb.shape[2:], 3) or pred.dtype != np.float32
            or not np.isfinite(pred).all()
            or (packed and (len(tapes) != cfg.tco_steps or packing["fp32_factors_reinitialized"] != 384))):
        raise ValueError("Incomplete native reconstruction, optimizer, or tape receipt")
    artifact = out / "prediction.npz"
    np.savez(artifact, pred_pts=pred)
    rng = out / "lora_rng.json"
    write_new(rng, dict(seed=cfg.seed, before=state["rng_before"], after=state["rng_after"]))
    write_new(out / "complete.json", dict(
        job, completed_adam_updates=len(timings), optimizer_tensors=len(adam_steps),
        lora_initial_sha256=initial, lora_rng_sha256=sha(rng), view_permutations=orders,
        packing=packing, direct_parameter_restore=packed, depth_storage_tapes=tapes,
        depth_storage_path_counts=dict(Counter(tape["path"] for tape in tapes)),
        retained_taps=list(TAPS) if common else list(range(24)), complete_decoder_stages=24,
        frozen_patch_embed_released_after_native_extraction=common,
        configuration=base.OmegaConf.to_container(cfg, resolve=True), raster_shape=list(rgb.shape),
        pointcloud_shape=list(pred.shape), predictions_sha256=sha(artifact),
        cold_seconds=end-cold, checkpoint_seconds=loaded-cold, scene_seconds=end-start,
        placement_seconds=placed-start, inference_seconds=end-placed,
        peak_allocated=allocated, peak_reserved=reserved, cap_bytes=None if cloud else CAP, cap_fraction=fraction,
        cuda_free_bytes_before=free, cuda_total_bytes=total, allocation_retries=memory["num_alloc_retries"],
        oom_count=memory["num_ooms"], gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
        cuda_version=torch.version.cuda, gsplat_sha256=GSPLAT,
        **({"autocast_dtype": "bfloat16"} if cloud else {"rental_compute_usd": 0})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("/data/checkpoints/VGGT-1B"))
    args = parser.parse_args()
    try:
        run(json.loads(args.job.read_text(encoding="utf-8")), args.packet, args.job.parent, args.checkpoint)
    except Exception as error:
        write_new(args.job.parent / "failed.json", dict(
            type=type(error).__name__, message=str(error),
            peak_allocated=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,
            peak_reserved=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None))
        raise
