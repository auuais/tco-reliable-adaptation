"""Measure the native full-scope TCO updates for a sealed five-view packet."""
import argparse
from collections import Counter
from contextlib import ExitStack
import faulthandler
import inspect
from pathlib import Path
import textwrap
import time
import types
from unittest.mock import patch

from tco_final_ln_protocol import read, sha


PHASES = ("transformer_forward", "heads_forward", "rendering_loss",
          "backward", "optimizer_clip_zero", "other")
SAMPLE = 3


def instrument(source, traced):
    boundaries = [
        ("    for step in range(tco_steps):", 'fixed("loop_start")'),
        ("    # Restore requires_grad flags", 'fixed("loop_end")'),
        ("    # Final forward pass with adapted model", 'fixed("restore_end")'),
        ("        return predictions\n", 'fixed("forward_end")'),
    ]
    if traced:
        boundaries += [
            ("        with torch.amp.autocast(device_type='cuda', enabled=True):\n            aggregated_tokens_list",
             "begin_update(step + 1)"),
            ("        with torch.amp.autocast(device_type='cuda', enabled=True):\n            # Get predictions",
             'transition("heads_forward")'),
            ("        # Compute supervision losses (from known priors like depth, pose)", 'transition("rendering_loss")'),
            ("        # Extract individual loss components", 'transition("other")'),
            ("        # Optimization step for LoRA parameters and heads", 'transition("optimizer_clip_zero")'),
            ("            loss.backward()", 'transition("backward")'),
            ("            # Gradient clipping for LoRA parameters", 'transition("optimizer_clip_zero")'),
            ('    self._tco_update_profile.fixed("loop_end")', "end_update()"),
        ]
    for anchor, marker in boundaries:
        anchor = "\n" + anchor
        if source.count(anchor) != 1:
            raise ValueError(f"Pinned TCO timing boundary changed: {anchor!r}")
        indent = anchor[1:len(anchor) - len(anchor.lstrip())]
        source = source.replace(anchor, f"\n{indent}self._tco_update_profile.{marker}{anchor}", 1)
    return source


def instrumented_forward(original, packed, traced):
    def compile_forward(source, filename, mode):
        return compile(instrument(source, traced), filename, mode)

    if packed:
        # Reuse the production source transformation before adding boundaries.
        import tco_frontier_projection as projection

        with patch.object(projection, "compile", compile_forward, create=True):
            return projection.direct_restore(original)
    namespace = {}
    source = textwrap.dedent(inspect.getsource(original))
    exec(compile_forward(source, "<TCO update profile>", "exec"), original.__globals__, namespace)
    return namespace[original.__name__]


class UpdateProfile:
    def __init__(self, traced, cuda, clock=time.perf_counter):
        self.traced = traced
        self.cuda = cuda
        self.clock = clock
        self.fixed_marks = {}
        self.rows = []
        self.phase = None
        self.update = 0
        self.recompute = []
        self.checkpoint_inventory = Counter()

    def fixed(self, label):
        self.fixed_marks[label] = self.clock()

    def boundary(self):
        now = self.clock()
        event = self.cuda.Event(enable_timing=True)
        event.record(self.cuda.current_stream())
        return now, event

    def begin_update(self, step):
        self.update = step
        if self.rows:
            self.end_update()
        else:
            self.first = self.last = self.boundary()
        self.rows.append([])
        self.phase = "transformer_forward"

    def transition(self, phase):
        end = self.boundary()
        self.rows[-1].append((self.phase, self.last, end))
        self.last = end
        self.phase = phase

    def end_update(self):
        self.transition(None)

    def checkpoint(self, native, groups):
        def invoke(function, *args, **kwargs):
            if self.update != SAMPLE:
                return native(function, *args, **kwargs)
            group = groups[id(function)]
            self.checkpoint_inventory[group] += 1

            def traced_block(*block_args, **block_kwargs):
                if self.phase != "backward":
                    return function(*block_args, **block_kwargs)
                start = self.boundary()
                try:
                    return function(*block_args, **block_kwargs)
                finally:
                    # Non-reentrant checkpoint early-stop exits through this boundary.
                    self.recompute.append((group, start, self.boundary()))

            return native(traced_block, *args, **kwargs)
        return invoke

    @staticmethod
    def duration(begin, end):
        return end[0] - begin[0], begin[1].elapsed_time(end[1]) / 1000

    def receipt(self, native, end, artifact_export_start):
        marks = self.fixed_marks
        fixed = dict(
            checkpoint_load=native["checkpoint_seconds"], placement=native["placement_seconds"],
            model_initial_setup=marks["loop_start"] - marks["model_start"],
            parameter_restore=marks["restore_end"] - marks["loop_end"],
            final_model_forward_host=marks["forward_end"] - marks["restore_end"],
            primary_readout=native["primary_readout_seconds"],
            supplied_readout=native["supplied_readout_seconds"], diagnostic=native["diagnostic_seconds"],
            artifact_export_and_receipt=end - artifact_export_start,
        )
        result = dict(mode="trace" if self.traced else "clean", fixed_seconds=fixed,
                      loop_host_seconds=marks["loop_end"] - marks["loop_start"],
                      loop_stream_seconds=None, updates=[], checkpoint_sample_update=None,
                      native_workflow_before_complete_write_seconds=end - marks["workflow_start"])
        if not self.traced:
            return result
        if self.checkpoint_inventory != {"frame": 24, "global": 24} or not self.recompute:
            raise ValueError("Checkpoint diagnostic did not traverse all frame and global sites")
        # The runner's native post-forward CUDA barrier already completed the events.
        result["loop_stream_seconds"] = self.duration(self.first, self.last)[1]
        result["checkpoint_sample_update"] = SAMPLE
        for index, row in enumerate(self.rows, start=1):
            host, gpu, by_group = Counter(), Counter(), {}
            for phase, begin, finish in row:
                elapsed_host, elapsed_stream = self.duration(begin, finish)
                host[phase] += elapsed_host
                gpu[phase] += elapsed_stream
            if set(host) != set(PHASES):
                raise ValueError(f"Unexpected trace phases on update {index}")
            if index == SAMPLE:
                for group, begin, finish in self.recompute:
                    elapsed_host, elapsed_stream = self.duration(begin, finish)
                    entry = by_group.setdefault(group, dict(calls=0, host_seconds=0., stream_seconds=0.))
                    entry["calls"] += 1
                    entry["host_seconds"] += elapsed_host
                    entry["stream_seconds"] += elapsed_stream
            result["updates"].append(dict(
                update=index, host_seconds=dict(host), stream_seconds=dict(gpu),
                checkpoint_recompute_calls=sum(x["calls"] for x in by_group.values()),
                checkpoint_recompute_host_seconds=sum(x["host_seconds"] for x in by_group.values()),
                checkpoint_recompute_stream_seconds=sum(x["stream_seconds"] for x in by_group.values()),
                checkpoint_recompute_by_group=by_group,
            ))
        return result


def checked_receipt(job, receipt, tapes, packed):
    steps = job["steps"]
    orders = receipt["view_permutations"]
    if (receipt["arm"] != "Full10" or receipt["steps"] != steps
            or receipt["completed_adam_updates"] != steps or receipt["active_counts"] != [384] * steps
            or receipt["adam_state_counts"] != {f"prefix_{steps}": 192, f"suffix_{steps}": 192}
            or receipt["provided_renderer_calls"] != 0 or receipt["camera_head_calls"] != steps + 2
            or receipt["diagnostic_camera_calls"] != 0 or len(receipt["losses"]) != steps
            or len(orders) != steps or any(sorted(p) != list(range(5)) for p in orders)
            or receipt["cache"] != dict(builds=0, hits=0, prefix_stages=0, bytes=0)
            or receipt["cap_mib"] != 8960 or receipt["lora_lr"] != 0.0003
            or receipt["alpha"] != 16 or receipt["rank"] != 4 or receipt["seed"] != job["seed"]):
        raise ValueError("Native TCO update, optimizer, camera, input schedule or allocation contract changed")
    compound = job["arm"] == f"PackedStorage{steps}"
    if compound:
        if (packed.get("packed_projection_modules") != 192 or packed.get("fp32_factors_reinitialized") != 384
                or len(tapes) != steps or any(t["native_views"] != 5 or t["path"] not in
                                              ("compressed", "dense_fallback", "zero") for t in tapes)):
            raise ValueError("Incomplete frozen projection or native depth tape receipt")
    elif tapes or packed:
        raise ValueError("Ordinary control unexpectedly installed a packing method")
    return dict(receipt, arm=job["arm"], profile=job["profile"], policy_arm="Full10",
                depth_storage_tapes=tapes, packed_projections=packed,
                depth_storage_path_counts=dict(Counter(t["path"] for t in tapes)),
                forecasts_matching_renderer=sum(t["forecast"] == p[0] for t, p in zip(tapes, orders)),
                actual_single_source_renderer_matches=sum(t["actual"] == [p[0]] for t, p in zip(tapes, orders)),
                direct_parameter_restore=compound, depth_backward="source_storage" if compound else "ordinary")


def run(job, packet, out):
    import torch
    import run_tco_fixed_camera as native
    from tco_frontier_depth_storage import install_storage_backward
    from tco_frontier_projection import pack_model

    steps = job["steps"]
    if (steps not in (10, 20, 40) or job["arm"] not in (f"Full{steps}", f"PackedStorage{steps}")
            or job["profile"] not in ("clean", "trace") or job["model_worker_sha256"] != sha(__file__)):
        raise ValueError("Unexpected profiling case or worker identity")
    compound = job["arm"] == f"PackedStorage{steps}"
    traced = job["profile"] == "trace"
    original = native.base.tco_module.TCO_VGGT_LoRA.forward
    forward = instrumented_forward(original, compound, traced)
    place, write, export = native.place, native.write_new, native.export
    recorder = UpdateProfile(traced, torch.cuda)
    tapes, packed = [], {}
    artifact_export_start = None

    def timed_forward(model, *args, **kwargs):
        recorder.fixed("model_start")
        return forward(model, *args, **kwargs)

    def place_checked(model, path):
        nonlocal packed
        if path.start != 0:
            raise ValueError("Both arms require the complete adaptable decoder")
        if compound:
            packed = pack_model(model)
            install_storage_backward(model.depth_head, tapes.append)
        model._tco_update_profile = recorder
        model.forward = types.MethodType(timed_forward, model)
        if traced:
            groups = {id(block): label for label, blocks in (
                ("frame", model.aggregator.frame_blocks), ("global", model.aggregator.global_blocks)
            ) for block in blocks}
            module = native.base.tco_module
            stack.enter_context(patch.object(module, "checkpoint", recorder.checkpoint(module.checkpoint, groups)))
        return place(model, path)

    def export_timed(*args, **kwargs):
        nonlocal artifact_export_start
        if artifact_export_start is None:
            artifact_export_start = time.perf_counter()
        return export(*args, **kwargs)

    def write_checked(file, value):
        if file.name == "complete.json":
            end = time.perf_counter()
            value = checked_receipt(job, value, tapes, packed)
            value["update_profile"] = recorder.receipt(value, end, artifact_export_start)
            if traced and len(value["update_profile"]["updates"]) != steps:
                raise ValueError("Trace row count differs from Adam updates")
        return write(file, value)

    with ExitStack() as stack:
        stack.enter_context(patch.dict(native.STEPS, {"Full10": steps}))
        stack.enter_context(patch.object(native, "place", place_checked))
        stack.enter_context(patch.object(native, "write_new", write_checked))
        stack.enter_context(patch.object(native, "export", export_timed))
        recorder.fixed("workflow_start")
        native.run(dict(job, arm="Full10", profile="clean"), packet, out)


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
