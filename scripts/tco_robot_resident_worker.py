"""Run independent ten-update VGGT adaptation windows with an optionally resident checkpoint."""
import argparse
from contextlib import ExitStack, contextmanager
import gc
import hashlib
import inspect
import json
from pathlib import Path
import re
import signal
import textwrap
import time
import types
from unittest.mock import patch

import numpy as np
import torch

import run_tco_fixed_camera as native
from run_tco_final_ln_model import CAP, inputs, warm_local
from run_tco_frozen_prefix import CHECKPOINT, export, signature
from tco_frontier_depth_storage import install_storage_backward
from tco_frontier_projection import pack_model, use_direct_restore
from tco_fixed_camera_policy import gauge, homogeneous
from tco_two_track_hybrid import HybridAdamAudit


STEPS = 10
SEED = 7
DEADLINE = 210
ARMS = ("TCO10", "PackedStorage10")
DEVICE_PROFILES = ("rtx3080", "a40-full", "a40-8960mib")


class WindowTimeout(BaseException):
    pass


def abort(_signum, _frame):
    raise WindowTimeout("Window exceeded 210 seconds after checkpoint initialization")


def parameters(model):
    return {name: (p._version, p.dtype, str(p.device))
            for name, p in model.named_parameters()}


def cache_entries(model):
    return [storage for module in model.modules()
            for name in ("frequency_cache", "position_cache")
            if isinstance((storage := getattr(module, name, None)), dict)] + [
                model.aggregator.position_getter.position_cache
            ]


def forward_with_callback(model, after_backward):
    method = model.forward
    if after_backward is None:
        return method
    function = method.__func__
    # PackedStorage's direct restoration is already an upstream source transform.
    # Apply both edits to the original upstream source for this diagnostic path.
    source = textwrap.dedent(inspect.getsource(type(model).forward))
    if function is not type(model).forward:
        old = [
            "prev_requires_grad.append((name, p.requires_grad))",
            "for name, req in prev_requires_grad:\n        param = dict(self.named_parameters())[name]",
        ]
        new = ["prev_requires_grad.append((p, p.requires_grad))", "for param, req in prev_requires_grad:"]
        for before, after in zip(old, new):
            if source.count(before) != 1:
                raise RuntimeError("Upstream restoration site changed")
            source = source.replace(before, after)
    source, changed = re.subn(r"(?m)^([ ]*)loss\.backward\(\)$",
                              r"\1loss.backward()\n\1_robot_after_backward()", source)
    if changed != 1:
        raise RuntimeError("Upstream backward hook site changed")
    namespace = dict(type(model).forward.__globals__, _robot_after_backward=after_backward)
    exec(compile(source, "<TCO after-backward hook>", "exec"), namespace)
    return types.MethodType(namespace[function.__name__], model)


class ResidentWorker:
    """Reuse frozen weights only. Optimizer, adapters, RNG and scene state die every window."""

    def __init__(self, arm, *, resident_patch_embed=True, device_profile="rtx3080", checkpoint=None):
        if arm not in ARMS or device_profile not in DEVICE_PROFILES:
            raise ValueError(f"Unregistered arm/device: {arm}, {device_profile}")
        if device_profile != "rtx3080" and (
                not checkpoint or not Path(checkpoint).is_absolute() or not Path(checkpoint).is_dir()):
            raise ValueError("An A40 plan requires an absolute path to the staged VGGT checkpoint directory")
        from gsplat.cuda._backend import _C
        if native.sha(_C.__file__) != native.GSPLAT:
            raise ValueError("Unexpected gsplat build")
        self.arm = arm
        self.resident_patch_embed = resident_patch_embed
        self.device_profile = device_profile
        if device_profile == "rtx3080":
            self.fraction = warm_local()
        else:
            from run_tco_official_7scenes_a40_model import warm_a40
            self.fraction = warm_a40(capped=device_profile == "a40-8960mib")
        gpu = torch.cuda.get_device_properties(0)
        self.cap_bytes = gpu.total_memory if device_profile == "a40-full" else CAP
        self.runtime = dict(device_profile=device_profile, gpu=gpu.name, allocator_fraction=self.fraction,
                            cap_bytes=self.cap_bytes, cap_mib=self.cap_bytes / 2**20,
                            torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                            gsplat_sha256=native.GSPLAT)
        start = time.perf_counter()
        native.seed_model(SEED)
        torch.cuda.reset_peak_memory_stats()
        model = native.base.tco_module.TCO_VGGT_LoRA.from_pretrained(checkpoint or CHECKPOINT, enable_track=False).eval()
        self.checkpoint_seconds = time.perf_counter() - start
        self.tapes = []
        self.packed = {}
        if arm == "PackedStorage10":
            self.packed = pack_model(model)
            use_direct_restore(model)
            install_storage_backward(model.depth_head, self.tapes.append)
        model.point_head = None
        model.cuda()
        if not resident_patch_embed:
            model.aggregator.patch_embed.cpu()
        self.init_seconds = native.clock() - start
        self.init_allocated, self.init_reserved = native.peaks()
        self.model = model
        self.window_count = 0
        self.initial_factor_sha256 = None
        self.frozen = parameters(model)
        self.frozen_gpu_bytes = sum(p.numel()*p.element_size() for p in model.parameters() if p.is_cuda)
        self.frozen_cpu_bytes = sum(p.numel()*p.element_size() for p in model.parameters() if not p.is_cuda)
        if resident_patch_embed and self.frozen_cpu_bytes:
            raise RuntimeError("Fully resident mode left checkpoint parameters on CPU")
        self.cfg = dict(native.base.OmegaConf.load(native.ROOT / "configs/7scenes_baseline.yaml"))
        self.cfg.update(tco_steps=STEPS, tco_lr=0.0003, lambda_depth=0)
        del self.cfg["device"], self.cfg["seed"]

    def run(self, job, packet_path, out_path=None, **hooks):
        packet_ready = time.perf_counter()
        supplied, digest = inputs(packet_path, job["input_file_sha256"], fixed=False)
        if digest != job["input_sha256"]:
            raise ValueError("Decoded model packet differs")
        return self.run_prepared(job, supplied, out_path, packet_ready=packet_ready, **hooks)

    @contextmanager
    def fresh_scene(self):
        model = self.model
        model.reset_lora_adapters(merge_weights=False)
        torch.clear_autocast_cache()
        for entries in cache_entries(model):
            entries.clear()
        if self.frozen != parameters(model):
            raise RuntimeError("Frozen parameters changed")
        before = self.window_count
        self.window_count += 1
        self.tapes.clear()
        try:
            yield before
        finally:
            model.reset_lora_adapters(merge_weights=False)
            torch.clear_autocast_cache()
            for entries in cache_entries(model):
                entries.clear()
            if not self.resident_patch_embed:
                model.aggregator.patch_embed.cpu()
            gc.collect()
            if self.frozen != parameters(model):
                raise RuntimeError("Frozen parameters changed during the window")

    def run_prepared(self, job, supplied, out_path=None, *, after_backward=None, window_context=None,
                     packet_ready=None):
        readout = job.get("readout", "native")
        if readout not in ("native", "supplied") or job.get("seed", SEED) != SEED:
            raise ValueError("Expected a native/supplied comparison at seed 7")
        if out_path is not None:
            out_path = Path(out_path)
            out_path.mkdir(parents=True, exist_ok=False)
        start = native.clock()
        packet_ready = start if packet_ready is None else packet_ready
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()
        free, total = torch.cuda.mem_get_info()
        start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start_event.record()
        prior_signal = signal.signal(signal.SIGALRM, abort)
        signal.setitimer(signal.ITIMER_REAL, DEADLINE)
        try:
            with self.fresh_scene() as previous:
                arrays, result = self.adapt(job, supplied, readout, after_backward, window_context)
                allocated, reserved = native.peaks()
                end_event.record()
                validated = native.clock()
                ready = result["map_cpu_ready_at"]
                stats = torch.cuda.memory_stats()
                result.update(window_index=previous, seconds=ready-start,
                              validated_seconds=validated-start, gpu_event_through_audit_seconds=start_event.elapsed_time(end_event)/1000,
                              packet_ready_seconds=ready-packet_ready, decode_seconds=start-packet_ready,
                              service_started_at=start, packet_available_at=packet_ready,
                              peak_allocated=allocated, peak_reserved=reserved, cuda_free_before=free,
                              cuda_free_after=torch.cuda.mem_get_info()[0], cuda_device_total=total,
                              **self.runtime, allocation_retries=stats["num_alloc_retries"],
                              oom_count=stats["num_ooms"],
                              init_seconds=self.init_seconds, checkpoint_seconds=self.checkpoint_seconds,
                              init_peak_allocated=self.init_allocated, init_peak_reserved=self.init_reserved,
                              frozen_gpu_bytes=self.frozen_gpu_bytes, frozen_cpu_bytes=self.frozen_cpu_bytes,
                              resident_patch_embed=self.resident_patch_embed)
                if validated-start > DEADLINE or not 0 < allocated <= reserved <= self.cap_bytes:
                    raise RuntimeError("Window exceeded timing or memory contract")
            result.update(service_through_reset_seconds=native.clock()-start, frozen_state_restored=True)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prior_signal)
        result.update(output_sha256=signature(arrays), packed_projections=dict(self.packed),
                      depth_storage_paths=[t["path"] for t in self.tapes])
        if out_path is not None:
            if self.device_profile != "rtx3080":
                print("window_compute_end", job["id"], flush=True)
            np.savez_compressed(out_path / "prediction.npz", **arrays)
            native.write_new(out_path / "complete.json", result)
        return dict(result, **{f"canonical_{readout}": arrays["canonical"]})

    def adapt(self, job, supplied, readout, after_backward, window_context):
        model = self.model
        native.seed_model(SEED)
        if not self.resident_patch_embed:
            model.aggregator.patch_embed.cuda()
        images = supplied["images"].cuda().unsqueeze(0)
        prior = torch.from_numpy(supplied["extrs"]).cuda().unsqueeze(0)
        intrinsics = torch.from_numpy(supplied["intrs"]).cuda().unsqueeze(0)
        transfer = native.clock()
        loss_native = native.base.tco_module.compute_tco_losses
        native_randperm = torch.randperm
        camera_calls = []
        history = []
        orders = []
        evidence = {}

        def permutation(*args, **kwargs):
            value = native_randperm(*args, **kwargs)
            if value.is_cuda and value.numel() == 5:
                orders.append(value.detach())
            return value

        def loss(*args, **kwargs):
            if kwargs["depths"] is not None or kwargs["depth_masks"] is not None:
                raise ValueError("Reference depths reached adaptation")
            with patch.object(torch, "randperm", permutation):
                value, terms = loss_native(*args, **kwargs)
            history.append(value.detach())
            return value, terms

        with ExitStack() as stack:
            stack.enter_context(patch.object(model, "extract_patch_tokens", model.extract_patch_tokens))
            stack.enter_context(patch.object(model, "forward_original_vggt", model.forward_original_vggt))
            stack.enter_context(patch.object(model, "aggregate_with_patch_tokens", model.aggregate_with_patch_tokens))
            stack.enter_context(patch.object(model, "backbone_peft_setup", model.backbone_peft_setup))
            original_extract = model.extract_patch_tokens
            audit = HybridAdamAudit(model, "Full10", SEED, "clean")
            if self.resident_patch_embed:
                model.extract_patch_tokens = original_extract
            setup_native = model.backbone_peft_setup

            def setup(*args, **kwargs):
                optimizer, factors = setup_native(*args, **kwargs)
                ordered = list(audit.factors.items())
                flat = torch.cat([factor.detach().reshape(-1) for _, factor in ordered]).cpu().numpy()
                digest = hashlib.sha256(flat.tobytes()).hexdigest()
                if self.initial_factor_sha256 not in (None, digest):
                    raise RuntimeError("Window adapter initialization changed")
                self.initial_factor_sha256 = digest
                state_count = len(optimizer.state)
                if state_count != 0:
                    raise RuntimeError("Fresh optimizer has existing moments")
                evidence.update(initial_factor_sha256=digest, initial_optimizer_states=state_count)
                return optimizer, factors

            model.backbone_peft_setup = setup
            if window_context is not None:
                stack.enter_context(window_context(model))
            stack.callback(model.camera_head.register_forward_hook(lambda *_: camera_calls.append(1)).remove)
            stack.enter_context(patch.object(native.base.tco_module, "compute_tco_losses", loss))
            forward = forward_with_callback(model, after_backward)
            stack.enter_context(patch.object(model, "forward", forward))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(images, gt_extrinsics=prior, gt_intrinsics=intrinsics, sample_idx=1,
                             scene_name=job["room"].replace("/", "-"), **self.cfg)
            depth = pred["depth"].detach()
            confidence = pred["depth_conf"].detach()
            extr = pred["extrinsics"].detach()
            intr = pred["intrinsics"].detach()
            del pred
            if readout == "supplied":
                w2c = homogeneous(prior.float())
                scale, _ = gauge(w2c, extr)
                depth, extr, intr = scale * depth.float(), w2c, intrinsics
            arrays = dict(canonical=native.cloud(depth, extr, intr), depth=export(depth),
                          depth_conf=export(confidence), extrinsics=export(extr), intrinsics=export(intr))
            map_ready = native.clock()

        result = dict(job, **evidence, arm=self.arm, completed_adam_updates=audit.updates,
                      active_counts=audit.steps, adam_state_counts=audit.finish(),
                      view_permutations=[x.cpu().tolist() for x in orders], losses=native.series(history),
                      camera_head_calls=len(camera_calls), h2d_completed_at=transfer,
                      map_cpu_ready_at=map_ready,
                      cache=dict(builds=audit.path.builds, hits=audit.path.hits, bytes=audit.path.cached_bytes),
                      seed=SEED, steps=STEPS, lora_lr=self.cfg["tco_lr"], rank=self.cfg["lora_rank"],
                      alpha=self.cfg["lora_alpha"], readout=readout)
        if (result["completed_adam_updates"] != STEPS or result["active_counts"] != [384]*STEPS
                or result["adam_state_counts"] != {"prefix_10":192, "suffix_10":192}
                or len(camera_calls) != STEPS+2 or len(result["view_permutations"]) != STEPS
                or any(sorted(x) != list(range(5)) for x in result["view_permutations"])
                or any(result["cache"].values()) or not all(np.isfinite(v).all() for v in arrays.values())
                or self.arm == "PackedStorage10" and (len(self.tapes) != STEPS
                    or self.packed["fp32_factors_reinitialized"] != 384)):
            raise RuntimeError("Native adaptation/readout receipt changed")
        return arrays, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    worker = None
    for index, window in enumerate(plan["windows"]):
        job = window["job"]
        directory = args.out / job["id"]
        try:
            if worker is None or (not plan["resident"] and index > 0):
                del worker
                gc.collect()
                torch.cuda.empty_cache()
                worker = ResidentWorker(plan["arm"], resident_patch_embed=plan.get("resident_patch_embed", True),
                                        device_profile=plan.get("device_profile", "rtx3080"),
                                        checkpoint=plan.get("checkpoint"))
            print("window_begin", job["id"], flush=True)
            worker.run(job, Path(window["packet"]), directory)
            print("window_end", job["id"], flush=True)
        except (Exception, WindowTimeout) as exc:
            directory.mkdir(parents=True, exist_ok=True)
            native.write_new(directory / "failed.json", dict(id=job["id"], error_type=type(exc).__name__,
                            message=str(exc), peak_allocated=torch.cuda.max_memory_allocated(),
                            peak_reserved=torch.cuda.max_memory_reserved()))
            raise


if __name__ == "__main__":
    main()
