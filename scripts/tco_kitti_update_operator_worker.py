"""Capture CUDA operator self time only during one native update's backward."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import tco_kitti_update_profile_worker as primary
from tco_final_ln_protocol import read, sha


def family(operator, kernel):
    op, name = operator.lower(), kernel.lower()
    attention = ("scaled_dot_product", "flash_attention", "efficient_attention", "memory_efficient_attention")
    if any(term in op or term in name for term in attention):
        return "sdpa_attention"
    norm = ("layer_norm", "group_norm", "batch_norm", "rms_norm", "layernorm")
    if any(term in op or term in name for term in norm):
        return "normalization"
    matrices = {"aten::mm", "aten::bmm", "aten::addmm", "aten::matmul", "aten::linear", "aten::addbmm"}
    if op in matrices or any(term in name for term in ("gemm", "gemv", "matmul")):
        return "matmuls_linear"
    transfers = {"aten::copy_", "aten::_to_copy", "aten::clone", "aten::contiguous", "aten::to"}
    if op in transfers or any(term in name for term in ("memcpy", "copy_kernel", "direct_copy")):
        return "copies"
    if "memset" in name or op in {"aten::zero_", "aten::fill_"}:
        return "initialization"
    if any(term in op or term in name for term in ("convolution", "cudnn", "conv2d")):
        return "convolutions"
    if "gsplat" in name or "rasterize" in name or "rasterize" in op:
        return "rasterization"
    return "other"


def interval_union(intervals):
    end = None
    total = 0.
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def summarize(events):
    # Kineto provides CPU external IDs and CUDA launch/activity correlation IDs.
    # Assign each GPU activity once. Inclusive CPU op durations are never summed.
    cpu_ops = {}
    launches = {}
    scopes = []
    activities = []
    for item in events:
        category = item.get("cat")
        args = item.get("args", {})
        external = args.get("External id")
        correlation = args.get("correlation")
        if item.get("ph") != "X" or "dur" not in item:
            continue
        if category == "cpu_op" and external is not None:
            cpu_ops[external] = item["name"]
        elif category in ("cuda_runtime", "cuda_driver") and correlation is not None:
            launches[correlation] = (external, item["ts"], item["dur"])
        elif category in ("kernel", "gpu_memcpy", "gpu_memset"):
            activities.append(item)
        if (category in ("user_annotation", "cpu_op")
                and item["name"] == "tco_operator_backward_sample"):
            scopes.append(item)
    if len(scopes) != 1:
        return dict(status="unsupported", reason="Expected one backward user annotation in Kineto trace")
    window = scopes[0]
    start, end = window["ts"], window["ts"] + window["dur"]
    bins, ops, stream_counts = Counter(), Counter(), Counter()
    per_category_counts = Counter()
    intervals, launch_intervals = [], []
    unattributed, outside = 0., 0
    for item in activities:
        args = item.get("args", {})
        correlation = args.get("correlation")
        external = args.get("External id")
        launch = launches.get(correlation)
        if launch is None:
            # Correlation-free activities could be pre-existing queued work.
            continue
        if not start <= launch[1] <= end:
            outside += 1
            continue
        operator = cpu_ops.get(external) or cpu_ops.get(launch[0])
        duration = item["dur"]
        if operator is None:
            unattributed += duration
        group = family(operator or "", item["name"])
        bins[group] += duration
        per_category_counts[group] += 1
        ops[operator or "(no CPU operator)"] += duration
        stream_counts[str(args.get("stream", item.get("tid")))] += 1
        intervals.append((item["ts"], item["ts"] + duration))
        launch_intervals.append((launch[1], launch[1] + launch[2]))
    if not intervals:
        return dict(status="unsupported", reason="Kineto reported no GPU activities correlated to backward launches",
                    raw_gpu_activity_count=len(activities), backward_host_us=window["dur"])
    # A stream-span gap shows that sampled activities did not occupy the GPU at
    # that instant. It does not establish the cause of the gap.
    span = max(stop for _, stop in intervals) - min(begin for begin, _ in intervals)
    busy = interval_union(intervals)
    return dict(status="captured", backward_host_us=window["dur"],
                gpu_activity_self_us=dict(bins), gpu_activity_counts=dict(per_category_counts),
                total_gpu_activity_self_us=sum(bins.values()), gpu_activity_union_us=busy,
                gpu_activity_span_us=span, gpu_activity_span_gap_us=span-busy,
                cuda_launch_api_union_us=interval_union(launch_intervals),
                gpu_activity_stream_counts=dict(stream_counts),
                top_cpu_operators_by_owned_gpu_activity_us=dict(ops.most_common(20)),
                no_cpu_operator_gpu_activity_us=unattributed,
                raw_gpu_activity_count=len(activities), outside_backward_launches=outside,
                uncorrelated_gpu_activity_count=sum(
                    item.get("args", {}).get("correlation") not in launches for item in activities))


class Capture:
    def __init__(self, torch):
        self.torch = torch
        self.profiler = None
        self.scope = None
        self.failure = None
        self.recompute_components = defaultdict(list)

    def start(self):
        profiler = self.torch.profiler
        try:
            if profiler.ProfilerActivity.CUDA not in profiler.supported_activities():
                self.failure = "CUDA profiling activity unavailable in the pinned runtime"
                return
            self.profiler = profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA])
            self.profiler.__enter__()
            self.scope = profiler.record_function("tco_operator_backward_sample")
            self.scope.__enter__()
        except Exception as exc:
            self.failure = f"Kineto start failed ({type(exc).__name__})"
            self.profiler = None
            self.scope = None

    def stop(self):
        if self.profiler is None:
            return
        try:
            self.scope.__exit__(None, None, None)
            self.profiler.__exit__(None, None, None)
        except Exception as exc:
            self.failure = f"Kineto stop failed ({type(exc).__name__})"

    def write(self, path, receipt):
        if self.failure is not None:
            result = dict(status="unsupported", reason=self.failure)
        else:
            try:
                with TemporaryDirectory(prefix="tco-operator-") as temp:
                    raw = Path(temp) / "private_kineto.json"
                    self.profiler.export_chrome_trace(str(raw))
                    result = summarize(json.loads(raw.read_text(encoding="utf-8"))["traceEvents"])
            except Exception as exc:
                result = dict(status="unsupported", reason=f"Kineto export or parse failed ({type(exc).__name__})")
        row = receipt["update_profile"]["updates"][primary.SAMPLE-1]
        result["checkpoint_recompute"] = row["checkpoint_recompute_by_group"]
        result["checkpoint_components"] = {
            group: dict(calls=len(spans), stream_seconds=sum(begin.elapsed_time(end)/1000 for begin, end in spans))
            for group, spans in self.recompute_components.items()
        }
        result.update(update=primary.SAMPLE, method=receipt["method"], device=receipt["runtime"]["gpu"],
                      model_worker_sha256=receipt["model_worker_sha256"], complete_sha256=sha(path.parent / "complete.json"))
        with path.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")


def run(job, packet, out):
    import torch

    if (job["steps"] != 10 or job["window_ordinal"] != 1 or job["profile"] != "trace"
            or job["model_worker_sha256"] != sha(__file__)):
        raise ValueError("Unexpected supplemental worker identity or case")
    capture = Capture(torch)
    transition = primary.UpdateProfile.transition
    checkpoint = primary.UpdateProfile.checkpoint
    base_sha = primary.sha
    modifications = []

    def diagnostic_transition(recorder, phase):
        if recorder.update == primary.SAMPLE and recorder.phase == "backward":
            capture.stop()
        transition(recorder, phase)
        if recorder.update == primary.SAMPLE and phase == "backward":
            capture.start()

    def diagnostic_checkpoint(recorder, native, groups):
        invoke = checkpoint(recorder, native, groups)

        def submodule_forward(original, grouping):
            def measured(*args, **kwargs):
                if recorder.phase != "backward":
                    return original(*args, **kwargs)
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record(torch.cuda.current_stream())
                try:
                    return original(*args, **kwargs)
                finally:
                    end.record(torch.cuda.current_stream())
                    capture.recompute_components[grouping].append((begin, end))

            return measured

        def wrap(function, *args, **kwargs):
            if recorder.update == primary.SAMPLE:
                for attr in ("attn", "mlp"):
                    module = getattr(function, attr)
                    modification = patch.object(module, "forward", submodule_forward(
                        module.forward, f"{groups[id(function)]}_{attr}"))
                    modification.start()
                    modifications.append(modification)
            return invoke(function, *args, **kwargs)

        return wrap

    def verify_wrapper_identity(file):
        return job["model_worker_sha256"] if file == primary.__file__ else base_sha(file)

    try:
        with patch.object(primary.UpdateProfile, "transition", diagnostic_transition), \
                patch.object(primary.UpdateProfile, "checkpoint", diagnostic_checkpoint), \
                patch.object(primary, "sha", verify_wrapper_identity):
            primary.run(job, packet, out)
        capture.write(out / "backward_operators.json", read(out / "complete.json"))
    finally:
        for modification in reversed(modifications):
            modification.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    job = read(args.job)
    try:
        run(job, args.inputs, args.out)
    except Exception as exc:
        from run_profiled_d0 import write_new

        write_new(args.out / "failed.json", dict(id=job["id"], error_type=type(exc).__name__,
                                                 message=str(exc), rental_compute_usd=0))
        raise
