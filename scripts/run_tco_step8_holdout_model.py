"""Run a shared-readout trajectory or a standalone PackedStorage deployment."""
import argparse
from contextlib import ExitStack, contextmanager
import faulthandler
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import run_tco_frontier_depth_storage_model as packed
from run_tco_packed_effective_average_model import EffectiveAverage, TRAINING_RANK
from run_tco_packed_shared_trajectory_model import replay
from tco_final_ln_protocol import read

METHODS = ("step8", "effective_mean", "final10")


def branch_job(job, method):
    return dict(job, id=job["id"] + "_" + method, method=method,
                readout_update=8 if method == "step8" else 10)


def short_deployment(job, packet, out):
    """Load the identical production path with the upstream loop ending at update eight."""
    stock = packed.worker
    place, write = stock.place, stock.write_new
    tapes = []

    def install(model, path):
        nonlocal policy
        if path.start != 0:
            raise ValueError("Expected the complete adaptable decoder")
        policy = packed.pack_model(model)
        packed.use_direct_restore(model)
        packed.install_storage_backward(model.depth_head, tapes.append)
        place(model, path)

    def save(file, value):
        if file.name == "complete.json":
            if (len(tapes) != 8 or value["active_counts"] != [384] * 8
                    or policy["fp32_factors_reinitialized"] != 384
                    or any(tape["native_views"] != 5 for tape in tapes)):
                raise ValueError("Unexpected eight-update deployment")
            permutations = value["view_permutations"]
            value = dict(value, arm=job["arm"], depth_storage_tapes=tapes, packed_projections=policy,
                         forecasts_matching_renderer=sum(t["forecast"] == p[0] for t, p in zip(tapes, permutations)),
                         actual_single_source_renderer_matches=sum(t["actual"] == [p[0]]
                                                                    for t, p in zip(tapes, permutations)))
        return write(file, value)

    policy = {}
    with patch.dict(stock.STEPS, Full10=8), patch.object(stock, "place", install),             patch.object(stock, "write_new", save):
        stock.run(dict(job, arm="Full10"), packet, out)


def rng_state(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device), random.getstate(), np.random.get_state()


def same_rng(a, b):
    return (torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2]
            and a[3][0] == b[3][0] and np.array_equal(a[3][1], b[3][1]) and a[3][2:] == b[3][2:])


@contextmanager
def step8_factors(average):
    """Use the stock rank-four expression without writing into the trained parameters."""
    calls = dict.fromkeys(average.factors, 0)

    def forward(x, layer, a, b):
        if torch.is_grad_enabled():
            raise ValueError("The step-eight adapter is restricted to read-only replay")
        calls[layer] += 1
        result = layer.original_layer(x)
        update = layer.dropout(x) @ a.t()
        return result + (update @ b.t()) * layer.scaling

    with ExitStack() as stack:
        start = average.captured.index(8) * TRAINING_RANK
        end = start + TRAINING_RANK
        for layer, (pa, pb) in average.factors.items():
            a, b = pa[start:end].contiguous(), pb[:, start:end].contiguous()
            stack.enter_context(patch.object(layer, "forward", lambda x, l=layer, a=a, b=b: forward(x, l, a, b)))
        yield
    if set(calls.values()) != {1}:
        raise ValueError("Step-eight replay missed a decoder projection")


def shared_readouts(job, packet, out):
    stock = packed.worker
    average = EffectiveAverage()
    state = SimpleNamespace(boundary=None, base=None)
    place, load, write = stock.place, stock.inputs, stock.write_new

    def capture(layers):
        original_capture(layers)
        if average.updates in (8, 10):
            device = layers[0].lora_A.device
            state.rng[average.updates] = rng_state(device)

    def load_packet(*args, **kwargs):
        value = load(*args, **kwargs)
        state.packet = value[0]
        return value

    def install(model, path):
        place(model, path)
        state.model = model
        average.attach(model)
        initial, aggregate = model.forward_original_vggt, model.aggregate_with_patch_tokens

        def first(images):
            state.images = images
            return initial(images)

        def observe(*args, **kwargs):
            if average.updates == 10 and not kwargs["use_checkpoint"]:
                if state.boundary is not None or torch.is_grad_enabled() or model.training:
                    raise ValueError("Expected a single final evaluation boundary")
                rng = rng_state(args[0].device)
                if not same_rng(rng, state.rng[10]):
                    raise ValueError("RNG changed between the final Adam update and final decoder")
                state.boundary = args, kwargs, aggregate, state.images, rng, args[0]._version
            return aggregate(*args, **kwargs)

        model.forward_original_vggt = first
        model.aggregate_with_patch_tokens = observe

    def save(file, value):
        if file.name == "complete.json":
            state.base = value
        else:
            write(file, value)

    state.rng = {}
    original_capture = average.capture
    with patch.object(average, "capture", capture), patch.object(average, "deploy", lambda: None),             patch.object(stock, "place", install), patch.object(stock, "inputs", load_packet),             patch.object(stock, "write_new", save):
        packed.run(job, packet, out)

    base = state.base
    if (base is None or state.boundary is None or average.updates != 10 or len(average.factors) != 192
            or base["adam_state_counts"] != {"prefix_10": 192, "suffix_10": 192}):
        raise ValueError("The scoring branches require one completed ten-update optimizer trajectory")
    state.packet["initial_scale"] = base["initial_scale"]["scale"]
    factors = [tensor for layer in average.factors for tensor in (layer.lora_A, layer.lora_B)]
    versions = [p._version for p in factors]
    matches = []
    for layer, (a, b) in average.factors.items():
        matches.extend(((layer.lora_A == a[-TRAINING_RANK:]).all(),
                        (layer.lora_B == b[:, -TRAINING_RANK:]).all()))
    if not torch.stack(matches).all().item():
        raise ValueError("Captured update ten differs from the final trained factors")

    torch.cuda.reset_peak_memory_stats()
    prediction, readouts, gauge = replay(state.boundary, state.packet, state.model, stock)
    parity = dict(prediction=stock.signature(prediction) == base["output_sha256"],
                  readouts=stock.signature(readouts) == base["readouts_array_sha256"],
                  gauge=gauge == base["final_predicted_scale"])
    if not all(parity.values()):
        raise ValueError(f"Stock final-readout replay changed: {parity}")
    del prediction, readouts

    args, kwargs, aggregate, images, _, version = state.boundary
    step8_boundary = args, kwargs, aggregate, images, state.rng[8], version
    with step8_factors(average):
        early = replay(step8_boundary, state.packet, state.model, stock)
    with ExitStack() as stack:
        for layer in average.factors:
            stack.enter_context(patch.object(layer, "forward", layer.forward))
        average.deploy()
        averaged = replay(state.boundary, state.packet, state.model, stock)
    if (versions != [p._version for p in factors] or average.updates != 10
            or torch.cuda.max_memory_allocated() > base["cap_bytes"]):
        raise ValueError("Read-only replay changed the training factors, update count or CUDA budget")

    evidence = dict(training_trajectories=1, completed_adam_updates=10, step8_factors=384, final_factors=384,
                    final_factor_versions_unchanged=True, readout_rng_forked=True, step8_rng_at_adam_update=8,
                    final_rng_matches_post_update_10=True, stock_final_parity=parity, average=average.receipt())
    receipts = {}
    for method, (prediction, readouts, gauge) in (("step8", early), ("effective_mean", averaged)):
        branch = out / method / "model"
        branch.mkdir(parents=True, exist_ok=False)
        if (any(v.shape != tuple(base["raster_shape"][:1] + base["raster_shape"][-2:] + [3])
                or v.dtype != np.float32 for v in readouts.values())
                or any(not np.isfinite(v).all() for v in (*prediction.values(), *readouts.values()))):
            raise ValueError("Invalid shared-trajectory readout arrays")
        np.savez_compressed(branch / "prediction.npz", **prediction)
        np.savez_compressed(branch / "readouts.npz", **readouts)
        value = dict(base, **branch_job(job, method))
        value.update(predictions_sha256=stock.sha(branch / "prediction.npz"),
                     readouts_sha256=stock.sha(branch / "readouts.npz"), output_sha256=stock.signature(prediction),
                     readouts_array_sha256=stock.signature(readouts), final_predicted_scale=gauge,
                     shared_trajectory=evidence,
                     depth_range=[float(prediction["depth"].min()), float(prediction["depth"].max())],
                     valid_fraction_per_view=(prediction["depth"].reshape(5, -1) > 0).mean(1).tolist(),
                     confidence_per_view=prediction["depth_conf"].reshape(5, -1).mean(1, dtype=np.float64).tolist())
        write(branch / "complete.json", value)
        receipts[method] = stock.sha(branch / "complete.json")
    # The ordinary root receipt also attests to successful delivery of both supplemental branches.
    write(out / "complete.json", dict(base, shared_trajectory=evidence, branch_receipt_sha256=receipts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    args.out.mkdir(parents=True, exist_ok=False)
    faulthandler.dump_traceback_later(145, repeat=True)
    try:
        if job["arm"] != "PackedStorage10" or job["profile"] != "clean":
            raise ValueError("Unexpected model contract")
        if job["phase"] == "quality" and job["steps"] == 10:
            shared_readouts(job, args.inputs, args.out)
        elif job["phase"] == "resource" and (job["method"], job["steps"]) == ("step8", 8):
            short_deployment(job, args.inputs, args.out)
        else:
            raise ValueError("Unexpected shared/short study job")
    except Exception as exc:
        packed.worker.write_new(args.out / "failed.json",
                                dict(id=job["id"], error_type=type(exc).__name__, message=str(exc),
                                     rental_compute_usd=0))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()



