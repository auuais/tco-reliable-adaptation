"""Read the last and mean-effective LoRA states after one PackedStorage10 trajectory."""
import argparse
from contextlib import contextmanager
import faulthandler
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from run_tco_packed_effective_average_model import EffectiveAverage, TRAINING_RANK
from tco_final_ln_protocol import read


def average_score_job(job):
    return dict(job, id=job["id"] + "_average", diagnostic_readout="effective_mean")


@contextmanager
def replay_rng(rng, device):
    python, numpy = random.getstate(), np.random.get_state()
    torch_cpu, torch_cuda, replay_python, replay_numpy = rng
    try:
        with torch.random.fork_rng(devices=[device]):
            torch.set_rng_state(torch_cpu)
            torch.cuda.set_rng_state(torch_cuda, device)
            random.setstate(replay_python)
            np.random.set_state(replay_numpy)
            yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)


@torch.no_grad()
def replay(boundary, packet, model, stock):
    """Run only the final decoder and native FP32 heads on the same token tensor."""
    args, kwargs, aggregate, images, rng, token_version = boundary
    if args[0]._version != token_version or model.training:
        raise ValueError("Final decoder input or evaluation mode changed")
    device = images.device.index
    _, _, _, height, width = images.shape
    with replay_rng(rng, device):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            taps, offset = aggregate(*args, **kwargs)
            with torch.autocast("cuda", enabled=False):
                pose = model.camera_head(taps)[-1]
                ext, intr = stock.pose_encoding_to_extri_intri(pose, image_size_hw=(height, width),
                                                               build_intrinsics=True)
                ext = stock.extrinsics_to_se3(ext)
                depth, confidence = model.depth_head(taps, images=images, patch_start_idx=offset)
        del taps
    supplied = stock.homogeneous(torch.from_numpy(packet["extrs"]).to(images.device).unsqueeze(0).float())
    supplied_intr = torch.from_numpy(packet["intrs"]).to(images.device).unsqueeze(0)
    scale, report = stock.gauge(supplied, ext)
    initial_scale = depth.new_tensor(packet["initial_scale"], dtype=torch.float32)
    native = stock.cloud(depth, ext, intr)
    readouts = dict(canonical_native=native, canonical_supplied=stock.cloud(scale * depth.float(), supplied, supplied_intr),
                    canonical_shared_s0=stock.cloud(initial_scale * depth.float(), supplied, supplied_intr))
    prediction = dict(canonical=native, depth=stock.export(depth), depth_conf=stock.export(confidence),
                      extrinsics=stock.export(ext), intrinsics=stock.export(intr))
    return prediction, readouts, report


def run(job, packet, out):
    import run_tco_frontier_depth_storage_model as packed_worker

    if (job["arm"], job["seed"], job["steps"], job.get("diagnostic_readout")) != (
            "PackedStorage10", 7, 10, "last_update"):
        raise ValueError("Unexpected shared-trajectory diagnostic job")
    stock = packed_worker.worker
    average = EffectiveAverage()
    state = SimpleNamespace(boundary=None, model=None, baseline=None, deployments=0)
    place, load, write = stock.place, stock.inputs, stock.write_new

    def load_packet(*args, **kwargs):
        result = load(*args, **kwargs)
        state.packet = result[0]
        return result

    def place_and_observe(model, path):
        place(model, path)
        state.model = model
        average.attach(model)
        initialize = model.forward_original_vggt
        aggregate = model.aggregate_with_patch_tokens

        def initial(images):
            state.images = images
            return initialize(images)

        def observe(*args, **kwargs):
            if average.updates == 10 and not kwargs["use_checkpoint"]:
                if (state.boundary is not None or torch.is_grad_enabled()
                        or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16):
                    raise ValueError("Unexpected final decoder boundary")
                rng = (torch.get_rng_state(), torch.cuda.get_rng_state(args[0].device),
                       random.getstate(), np.random.get_state())
                state.boundary = args, kwargs, aggregate, state.images, rng, args[0]._version
            return aggregate(*args, **kwargs)

        model.forward_original_vggt = initial
        model.aggregate_with_patch_tokens = observe

    def save_baseline(file, value):
        if file.name == "complete.json":
            state.baseline = value
        else:
            write(file, value)

    def defer_deployment():
        state.deployments += 1

    with patch.object(stock, "place", place_and_observe), patch.object(stock, "inputs", load_packet), \
            patch.object(stock, "write_new", save_baseline), patch.object(average, "deploy", defer_deployment):
        packed_worker.run(job, packet, out)

    baseline = state.baseline
    if (baseline is None or state.boundary is None or state.deployments != 1 or average.updates != 10
            or baseline["completed_adam_updates"] != 10 or baseline["camera_head_calls"] != 12
            or baseline["adam_state_counts"] != {"prefix_10": 192, "suffix_10": 192}):
        raise ValueError("Expected one completed ten-update trajectory")
    state.packet["initial_scale"] = baseline["initial_scale"]["scale"]
    factors = [tensor for layer in average.factors for tensor in (layer.lora_A, layer.lora_B)]
    versions = [p._version for p in factors]
    last_match = []
    for layer, (pa, pb) in average.factors.items():
        last_match.extend(((layer.lora_A == pa[-TRAINING_RANK:]).all(),
                           (layer.lora_B == pb[:, -TRAINING_RANK:]).all()))
    if len(last_match) != 384 or not torch.stack(last_match).all().item():
        raise ValueError("Live update-10 factors differ from captured update 10")

    prediction, readouts, gauge = replay(state.boundary, state.packet, state.model, stock)
    parity = dict(prediction=stock.signature(prediction) == baseline["output_sha256"],
                  readouts=stock.signature(readouts) == baseline["readouts_array_sha256"],
                  gauge=gauge == baseline["final_predicted_scale"])
    if not all(parity.values()):
        raise ValueError(f"Stock final-readout replay changed: {parity}")
    del prediction, readouts
    torch.cuda.reset_peak_memory_stats()
    started = stock.clock()
    average.deploy()
    prediction, readouts, gauge = replay(state.boundary, state.packet, state.model, stock)
    elapsed = stock.clock() - started
    peak_allocated, peak_reserved = stock.peaks()
    if average.updates != 10 or versions != [p._version for p in factors]:
        raise ValueError("Replay mutated trained factors or performed another update")
    if not 0 < peak_allocated <= baseline["cap_bytes"]:
        raise ValueError("Diagnostic replay exceeded the local CUDA cap")
    output_shape = (5, *baseline["raster_shape"][-2:], 3)
    if (any(value.shape != output_shape or value.dtype != np.float32 for value in readouts.values())
            or any(not np.isfinite(value).all() for value in (*prediction.values(), *readouts.values()))):
        raise ValueError("Invalid averaged final prediction")
    evidence = dict(completed_adam_updates=10, training_trajectories=1, final_factor_tensors_equal_to_step_10=384,
                    final_factor_versions_unchanged=True, rng_restored_before_each_replay=True,
                    stock_last_readout_replay_parity=parity, average=average.receipt())
    nested = out / "average" / "model"
    nested.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(nested / "prediction.npz", **prediction)
    np.savez_compressed(nested / "readouts.npz", **readouts)
    averaged = dict(baseline, **average_score_job(job))
    averaged.update(predictions_sha256=stock.sha(nested / "prediction.npz"),
                    readouts_sha256=stock.sha(nested / "readouts.npz"),
                    output_sha256=stock.signature(prediction), readouts_array_sha256=stock.signature(readouts),
                    final_predicted_scale=gauge, diagnostic_shared_trajectory=evidence,
                    scene_seconds=elapsed, supplied_scene_seconds=elapsed,
                    peak_allocated=peak_allocated, peak_reserved=peak_reserved,
                    supplied_peak_allocated=peak_allocated, supplied_peak_reserved=peak_reserved,
                    depth_range=[float(prediction["depth"].min()), float(prediction["depth"].max())],
                    valid_fraction_per_view=(prediction["depth"].reshape(5, -1) > 0).mean(1).tolist(),
                    confidence_per_view=prediction["depth_conf"].reshape(5, -1).mean(1, dtype=np.float64).tolist())
    write(nested / "complete.json", averaged)
    write(out / "complete.json", dict(baseline, diagnostic_shared_trajectory=evidence,
                                      average_receipt_sha256=stock.sha(nested / "complete.json")))


if __name__ == "__main__":
    from run_profiled_d0 import write_new

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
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
