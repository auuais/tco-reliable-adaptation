"""Run the pinned full TCO path with projected weight storage and restore ablations."""
import argparse
from contextlib import ExitStack
import faulthandler
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from run_profiled_d0 import write_new
from tco_frontier_projection import ELEMENTS, pack_model, use_direct_restore


ARMS = ("Full10", "Packed10", "PackedDirect10")


def run(job, packet, out):
    if job["arm"] not in ARMS:
        raise ValueError("Unregistered arm")
    engineering = job["batch"] == "engineering"
    if engineering and job["steps"] != 2 or not engineering and job["steps"] != 10:
        raise ValueError("Unexpected step count")
    if engineering:
        import run_tco_two_track_a as worker
    else:
        import run_tco_fixed_camera as worker
    native_place = worker.place
    receipt = {}
    installed = {}

    def place(model, path):
        nonlocal installed
        if path.start != 0:
            raise ValueError("Full backbone must remain adaptable")
        start = time.perf_counter()
        if job["arm"] != "Full10":
            installed = pack_model(model)
        if job["arm"] == "PackedDirect10":
            use_direct_restore(model)
        receipt["pack_and_install_cpu_seconds"] = time.perf_counter() - start
        native_place(model, path)
        if engineering:
            states = {}
            receipt["representative_projection_calls"] = states
            for label, module in (("first_frame_qkv", model.aggregator.frame_blocks[0].attn.qkv),
                                  ("last_global_fc2", model.aggregator.global_blocks[-1].mlp.fc2)):
                def observe(layer, args, site=label):
                    device = args[0].device.type
                    stage = "before_LoRA" if not model._lora_setup_done else "with_LoRA"
                    key = "/".join((site, stage, "grad" if torch.is_grad_enabled() else "no_grad",
                                    "trainable_base" if layer.weight.requires_grad else "frozen_base",
                                    str(layer.weight.dtype),str(torch.get_autocast_dtype(device)),
                                    "amp" if torch.is_autocast_enabled(device) else "no_amp"))
                    states[key] = states.get(key,0)+1
                module.register_forward_pre_hook(observe)

    def record(path, data):
        if path.name == "complete.json":
            if job["arm"] != "Full10":
                # pack_model's mutable receipt is completed only after upstream
                # instantiates its FP32 LoRA factors.
                if installed["fp32_factors_reinitialized"] != 384 or installed["frozen_linear_elements"] != ELEMENTS:
                    raise ValueError("Missing packed base or preserved FP32 adapters")
                receipt.update(installed)
            if data["adam_state_counts"] != {f"prefix_{job['steps']}":192, f"suffix_{job['steps']}":192}:
                raise ValueError("A full decoder optimizer was not preserved")
            data = dict(data, **{"arm": job["arm"], "projection_policy": receipt,
                               "registration_profile": job["profile"]})
            if any(data.get(k) != v for k, v in job.items()):
                raise ValueError("Case does not match preregistered inputs")
        write_new(path, data)

    with ExitStack() as stack:
        stack.enter_context(patch.object(worker, "place", place))
        stack.enter_context(patch.object(worker, "write_new", record))
        inner = dict(job, arm="Full10")
        if engineering:
            worker.run(inner, packet, out, None)
        else:
            worker.run(inner, packet, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    job = json.loads(args.job.read_bytes())
    faulthandler.dump_traceback_later(150, repeat=True)
    try:
        run(job, args.inputs, args.out)
    except Exception as exc:
        write_new(args.out / "failed.json", dict(id=job["id"], error_type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
