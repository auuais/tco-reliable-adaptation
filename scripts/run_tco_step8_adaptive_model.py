"""Run the fixed post-Adam-8 decision or its paired same-trajectory comparator."""
import argparse
import faulthandler
import inspect
from pathlib import Path
import textwrap
import time
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch

import run_tco_frontier_depth_storage_model as packed
from run_tco_packed_shared_trajectory_model import replay_rng
from run_tco_step8_holdout_model import rng_state, same_rng
from tco_final_ln_protocol import read
from tco_step8_depth_agreement import evaluate_step8

stock = packed.worker


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Pinned source boundary changed: {old}")
    return source.replace(old, new)


def compile_adaptive_forward(original, boundary):
    """Use the stock loop and restore logic, with one decision after Adam update 8."""
    source = textwrap.dedent(inspect.getsource(original))
    source = replace_once(source, "prev_requires_grad.append((name, p.requires_grad))",
                          "prev_requires_grad.append((p, p.requires_grad))")
    source = replace_once(source, "for name, req in prev_requires_grad:\n        param = dict(self.named_parameters())[name]",
                          "for param, req in prev_requires_grad:")
    source = replace_once(source, "    # Run TCO optimization steps",
                          "    early_prediction = None\n    # Run TCO optimization steps")
    source = replace_once(source, "    # Restore requires_grad flags", """        if step == 7:
            # The completed backward released saved tensors. Drop dead locals
            # before the extra decoder so training outputs need not coexist.
            del aggregated_tokens_list, predictions, loss, loss_dict
            early_prediction = adaptive_boundary(self, optimizer, patch_tokens, images, predictions_orig, gt_extrinsics,
                                                 gt_intrinsics)
            if early_prediction is not None:
                break

    # Restore requires_grad flags""")
    source = replace_once(source, "    # Final forward pass with adapted model",
                          "    if early_prediction is not None:\n        return early_prediction\n\n"
                          "    # Final forward pass with adapted model")
    factory = ("def bind(adaptive_boundary):\n" + textwrap.indent(source, "    ")
               + "\n    return " + original.__name__)
    namespace = {}
    exec(compile(factory, "<pinned TCO post-update gate>", "exec"), original.__globals__, namespace)
    return namespace["bind"](boundary)


def compile_adaptive_worker(original):
    """Preserve production timing and geometry, checking the actual update/call counts."""
    source = textwrap.dedent(inspect.getsource(original))
    source = replace_once(source, '    raw, confidence = pred["depth"].detach(),',
                          '    steps = adaptive_updates()\n    raw, confidence = pred["depth"].detach(),')
    source = replace_once(source, 'len(calls) != (1 if skip or arm == "ZERO" else steps+2)',
                          'len(calls) != adaptive_camera_calls()')
    # Resolve all production symbols dynamically so pack/place/write patches are shared.
    namespace = {}
    exec(compile(source, "<pinned TCO adaptive resource receipt>", "exec"), original.__globals__, namespace)
    return namespace[original.__name__]


@torch.no_grad()
def native_head(model, patch_tokens, images):
    """Run the same five-view final decoder, camera and depth heads at update 8."""
    batch, views, _, height, width = images.shape
    if (batch, views) != (1, 5) or model.training:
        raise ValueError("Unexpected step-eight readout contract")
    taps, offset = model.aggregate_with_patch_tokens(patch_tokens, batch, views, height, width,
                                                      register_token_override=None, use_checkpoint=False)
    with torch.autocast("cuda", enabled=False):
        pose = model.camera_head(taps)[-1]
        ext, intr = stock.pose_encoding_to_extri_intri(pose, image_size_hw=(height, width),
                                                       build_intrinsics=True)
        ext = stock.extrinsics_to_se3(ext)
        depth, confidence = model.depth_head(taps, images=images, patch_start_idx=offset)
    return dict(depth=depth, depth_conf=confidence, extrinsics=ext, intrinsics=intr)


def versions(tensors):
    return tuple((id(tensor), tensor._version) for tensor in tensors)


class Boundary:
    def __init__(self, shared):
        self.shared = shared
        self.decision = None
        self.diagnostic = None
        self.cached = {}
        self.gate_inputs = None
        self.updates = None
        self.timings = {}
        self.evidence = {}

    def __call__(self, model, optimizer, tokens, images, initial, supplied, intrinsics):
        if self.decision is not None:
            raise ValueError("Step-eight gate invoked twice")
        start = time.perf_counter()
        synced = stock.clock()
        rng = rng_state(images.device)
        if self.shared:
            self.evidence["buffer_tensor_count"] = len(tuple(model.buffers()))
            tensors = lambda: (*model.parameters(), *model.buffers(), tokens,
                               *(value for state in optimizer.state.values() for value in state.values()))
            before = versions(tensors())
            self.evidence["tracked_state_tensor_count"] = len(before)
        with replay_rng(rng, images.device.index):
            outputs = native_head(model, tokens, images)
        decoded = stock.clock()
        arrays = {name: stock.export(outputs[name]) for name in ("depth", "extrinsics", "intrinsics")}
        transferred = time.perf_counter()
        self.decision = evaluate_step8(arrays["depth"], arrays["extrinsics"], arrays["intrinsics"])
        if not self.shared:
            self.gate_inputs = arrays
        self.updates = 8 if self.decision["stop_at_8"] and not self.shared else 10
        if self.updates == 8:
            # The production finalizer receives these same tensors and can share
            # the already exported FP32 NumPy arrays used by the decision.
            self.cached = {outputs[name].data_ptr(): array for name, array in arrays.items()}
        self.timings = dict(boundary_sync_seconds=synced-start, decoder_camera_depth_seconds=decoded-synced,
                            cpu_transfer_seconds=transferred-decoded,
                            cpu_gate_seconds=time.perf_counter()-transferred)
        self.timings["total_seconds"] = time.perf_counter()-start
        if self.shared:
            self.evidence["rng_restored"] = same_rng(rng, rng_state(images.device))
            self.evidence["parameter_buffer_adam_token_versions_unchanged"] = before == versions(tensors())
            if not all(self.evidence[key] for key in ("rng_restored", "parameter_buffer_adam_token_versions_unchanged")):
                raise ValueError("Read-only gate changed training state")
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                depth, ext, intr = (outputs[name] for name in ("depth", "extrinsics", "intrinsics"))
                w2c = stock.homogeneous(supplied.float())
                final_scale, gauge = stock.gauge(w2c, ext)
                initial_scale, _ = stock.gauge(w2c, initial["extrinsics"])
                native = stock.cloud(depth, ext, intr)
                readouts = dict(canonical_native=native,
                                canonical_supplied=stock.cloud(final_scale * depth.float(), w2c, intrinsics),
                                canonical_shared_s0=stock.cloud(initial_scale * depth.float(), w2c, intrinsics))
                self.diagnostic = (dict(canonical=native, depth_conf=stock.export(outputs["depth_conf"]), **arrays),
                                   readouts, gauge)
        return outputs if self.updates == 8 else None


def branch_job(job):
    return dict(job, id=job["id"] + "_step8", method="step8", steps=8, readout_update=8)


def run(job, packet, out):
    shared = job["phase"] == "quality"
    if (job["arm"], job["profile"], job["steps"], job["method"]) != (
            "PackedStorage10", "clean", 10, "shared" if shared else "adaptive"):
        raise ValueError("Unexpected adaptive or shared protocol")
    boundary = Boundary(shared)
    place, write, export = stock.place, stock.write_new, stock.export
    tapes = []
    packing = None
    cached_exports = 0

    def install(model, path):
        nonlocal packing
        if path.start != 0:
            raise ValueError("Expected complete PackedStorage decoder")
        packing = packed.pack_model(model)
        func = compile_adaptive_forward(type(model).forward, boundary)
        model.forward = MethodType(func, model)
        packed.install_storage_backward(model.depth_head, tapes.append)
        place(model, path)

    def export_output(tensor):
        nonlocal cached_exports
        if tensor.data_ptr() in boundary.cached:
            cached_exports += 1
            return boundary.cached[tensor.data_ptr()]
        return export(tensor)

    def save(file, value):
        if file.name != "complete.json":
            return write(file, value)
        updates = boundary.updates
        if (updates not in (8, 10) or len(tapes) != updates or value["active_counts"] != [384] * updates
                or packing["fp32_factors_reinitialized"] != 384 or any(t["native_views"] != 5 for t in tapes)
                or value["adam_state_counts"] != {f"prefix_{updates}": 192, f"suffix_{updates}": 192}
                or cached_exports != (3 if updates == 8 else 0)):
            raise ValueError("Unexpected gate deployment, cache or optimizer counts")
        permutations = value["view_permutations"]
        result = dict(value, arm=job["arm"], decision=boundary.decision, gate_timings=boundary.timings,
                      gate_before_update=9, reused_gate_exports=cached_exports, depth_storage_tapes=tapes,
                      packed_projections=packing,
                      forecasts_matching_renderer=sum(t["forecast"] == p[0] for t, p in zip(tapes, permutations)),
                      actual_single_source_renderer_matches=sum(t["actual"] == [p[0]] for t, p in zip(tapes, permutations)))
        if not shared:
            archive_start = time.perf_counter()
            gate_path = out / "gate_prediction.npz"
            # The arrays already exist on the CPU. Archive outside model time.
            np.savez(gate_path, **boundary.gate_inputs)
            result["gate_prediction_sha256"] = stock.sha(gate_path)
            result["gate_archive_seconds"] = time.perf_counter() - archive_start
        if shared:
            prediction, readouts, gauge = boundary.diagnostic
            branch = out / "step8/model"
            branch.mkdir(parents=True, exist_ok=False)
            if (prediction["canonical"].shape != (5, *job["raster"], 3)
                    or any(not np.isfinite(v).all() or v.dtype != np.float32
                           for v in (*prediction.values(), *readouts.values()))):
                raise ValueError("Invalid step-eight geometry")
            np.savez_compressed(branch / "prediction.npz", **prediction)
            np.savez_compressed(branch / "readouts.npz", **readouts)
            early = dict(result, **branch_job(job))
            early.update(predictions_sha256=stock.sha(branch / "prediction.npz"),
                         readouts_sha256=stock.sha(branch / "readouts.npz"), output_sha256=stock.signature(prediction),
                         readouts_array_sha256=stock.signature(readouts), final_predicted_scale=gauge,
                         completed_adam_updates=8, active_counts=[384]*8, view_permutations=permutations[:8],
                         losses=result["losses"][:8], adam_state_counts={"prefix_8": 192, "suffix_8": 192},
                         depth_storage_tapes=tapes[:8], shared_trajectory=boundary.evidence,
                         camera_head_calls=10,
                         forecasts_matching_renderer=sum(t["forecast"] == p[0] for t, p in zip(tapes[:8], permutations[:8])),
                         actual_single_source_renderer_matches=sum(t["actual"] == [p[0]]
                                                                  for t, p in zip(tapes[:8], permutations[:8])),
                         depth_range=[float(prediction["depth"].min()), float(prediction["depth"].max())],
                         valid_fraction_per_view=(prediction["depth"].reshape(5, -1) > 0).mean(1).tolist(),
                         confidence_per_view=prediction["depth_conf"].reshape(5, -1).mean(1, dtype=np.float64).tolist())
            write(branch / "complete.json", early)
            result.update(shared_trajectory=boundary.evidence, step8_receipt_sha256=stock.sha(branch / "complete.json"))
        write(file, result)

    def update_count():
        return boundary.updates

    def camera_count():
        return 10 if boundary.updates == 8 else 13

    worker = compile_adaptive_worker(stock.run)
    with patch.object(stock, "place", install), patch.object(stock, "write_new", save), \
            patch.object(stock, "export", export_output), \
            patch.dict(stock.__dict__, adaptive_updates=update_count, adaptive_camera_calls=camera_count):
        worker(dict(job, arm="Full10"), packet, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    args.out.mkdir(parents=True, exist_ok=False)
    faulthandler.dump_traceback_later(145, repeat=True)
    try:
        run(job, args.inputs, args.out)
    except Exception as exc:
        stock.write_new(args.out / "failed.json", dict(id=job["id"], error_type=type(exc).__name__,
                                                      message=str(exc), rental_compute_usd=0))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
