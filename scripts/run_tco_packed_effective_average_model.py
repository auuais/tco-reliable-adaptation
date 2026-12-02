"""Run PackedStorage10 with the mean effective LoRA update from steps 6–10 at readout."""
import argparse
import faulthandler
from pathlib import Path
from unittest.mock import patch

import torch

from tco_final_ln_protocol import read


CAPTURE_STEPS = (6, 7, 8, 9, 10)
TRAINING_RANK = 4
LAYER_COUNT = 192


class EffectiveAverage:
    """Store paired FP32 factors by rank slice until the final decoder pass."""

    def __init__(self):
        self.updates = 0
        self.captured = []
        self.factors = {}
        self.readout_calls = {}

    def attach(self, model, expected_layers=LAYER_COUNT):
        setup = model.backbone_peft_setup
        disable = model.disable_lora_gradients

        def setup_with_capture(*args, **kwargs):
            optimizer, params = setup(*args, **kwargs)
            layers = [layer for wrapper in model.lora_wrappers for layer in wrapper.lora_layers.values()]
            factors = [factor for layer in layers for factor in (layer.lora_A, layer.lora_B)]
            if (not isinstance(optimizer, torch.optim.Adam) or len(layers) != expected_layers
                    or len(set(layers)) != expected_layers or len(params) != len(factors)
                    or set(map(id, params)) != set(map(id, factors))
                    or any(p.dtype != torch.float32 for p in factors)
                    or any(layer.rank != TRAINING_RANK or layer.scaling != 4
                           or not isinstance(layer.dropout, torch.nn.Identity) for layer in layers)):
                raise ValueError("Unexpected PackedStorage10 optimizer or factor contract")
            optimizer.register_step_post_hook(lambda *_: self.capture(layers))
            return optimizer, params

        def disable_and_deploy():
            disable()
            self.deploy()

        model.backbone_peft_setup = setup_with_capture
        model.disable_lora_gradients = disable_and_deploy

    @torch.no_grad()
    def capture(self, layers):
        self.updates += 1
        if self.updates not in CAPTURE_STEPS:
            return
        index = len(self.captured)
        width = TRAINING_RANK * len(CAPTURE_STEPS)
        start = index * TRAINING_RANK
        end = start + TRAINING_RANK
        for layer in layers:
            a, b = layer.lora_A, layer.lora_B
            if index == 0:
                self.factors[layer] = (a.new_empty((width, a.shape[1])), b.new_empty((b.shape[0], width)))
            packed_a, packed_b = self.factors[layer]
            packed_a[start:end].copy_(a)
            packed_b[:, start:end].copy_(b)
        self.captured.append(self.updates)

    def deploy(self):
        if tuple(self.captured) != CAPTURE_STEPS or self.updates != CAPTURE_STEPS[-1] or self.readout_calls:
            raise ValueError("Final decoder requires exactly the five registered post-Adam snapshots")
        for layer, (a, b) in self.factors.items():
            if layer.lora_A.requires_grad or layer.lora_B.requires_grad:
                raise ValueError("Effective averaging is restricted to the final decoder pass")
            scaling = layer.scaling / len(CAPTURE_STEPS)
            self.readout_calls[layer] = 0

            def averaged_forward(x, layer=layer, a=a, b=b, scaling=scaling):
                device = x.device.type
                if (torch.is_grad_enabled() or not torch.is_autocast_enabled(device)
                        or torch.get_autocast_dtype(device) != torch.bfloat16):
                    raise RuntimeError("Averaged readout requires the original no-grad BF16 decoder context")
                self.readout_calls[layer] += 1
                # Contiguous rank blocks yield sum_t B_t A_t, with no cross-step products.
                update = (x @ a.t()) @ b.t()
                return layer.original_layer(x) + update * scaling

            layer.forward = averaged_forward

    def receipt(self):
        if self.updates != CAPTURE_STEPS[-1] or self.readout_calls != dict.fromkeys(self.factors, 1):
            raise ValueError("Averaged factors did not reach every final decoder projection exactly once")
        return dict(post_adam_steps=self.captured, layers=len(self.factors),
                    training_rank=TRAINING_RANK, readout_rank=TRAINING_RANK * len(CAPTURE_STEPS),
                    snapshot_factor_dtype="float32", readout_autocast="bfloat16",
                    retained_factor_bytes=sum(p.numel() * p.element_size()
                                              for pair in self.factors.values() for p in pair),
                    final_decoder_calls_per_layer=1)


def run(job, packet, out):
    import run_tco_frontier_depth_storage_model as packed_worker

    if job["arm"] != "PackedStorage10" or job.get("effective_lora_average") is not True:
        raise ValueError("Expected a registered PackedStorage10 effective-average case")
    average = EffectiveAverage()
    worker = packed_worker.worker
    place, write = worker.place, worker.write_new

    def place_with_capture(model, path):
        place(model, path)
        average.attach(model)

    def write_with_receipt(file, value):
        if file.name == "complete.json":
            value = dict(value, effective_lora_average_receipt=average.receipt())
        return write(file, value)

    with patch.object(worker, "place", place_with_capture), patch.object(worker, "write_new", write_with_receipt):
        packed_worker.run(job, packet, out)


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
