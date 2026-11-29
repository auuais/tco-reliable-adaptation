"""Store only the BF16 operand of frozen decoder projections used by CUDA autocast."""
import inspect
import textwrap
import types

import torch
from torch import nn


SITES = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
ELEMENTS = 604422144


class AmpLinear(nn.Linear):
    """Linear with an explicit contract for its resident, already-rounded coefficients."""

    def forward(self, x):
        device = x.device.type
        if (not torch.is_autocast_enabled(device)
                or torch.get_autocast_dtype(device) != torch.bfloat16):
            raise RuntimeError("Packed transformer projections require BF16 autocast")
        return super().forward(x)


def pack_layer(layer):
    if type(layer) is not nn.Linear or any(p.dtype != torch.float32 for p in layer.parameters()):
        raise ValueError("Expected an unpacked vanilla FP32 decoder Linear")
    # Keep the registered object, ordering, dimensions and state-dict keys. The
    # assigned values go through the same IEEE rounding as native BF16 autocast.
    layer.requires_grad_(False)
    layer.to(dtype=torch.bfloat16)
    layer.__class__ = AmpLinear


def restore_factor_precision(wrappers, expected_count):
    count = 0
    for wrapper in wrappers:
        for name, layer in wrapper.lora_layers.items():
            if not isinstance(layer.original_layer, AmpLinear):
                raise ValueError(f"Unpacked LoRA base at {name}")
            for attr in ("lora_A", "lora_B"):
                value = getattr(layer, attr)
                if value.dtype != torch.bfloat16 or not value.requires_grad:
                    raise ValueError("Unexpected adapter before FP32 initialization")
                setattr(layer, attr, nn.Parameter(value.detach().float()))
                count += 1
    if count != expected_count:
        raise ValueError(f"Unexpected number of full-scope adapter tensors: {count}")
    return count


def pack_model(model):
    stages = (model.aggregator.frame_blocks, model.aggregator.global_blocks)
    if any(len(group) != 24 for group in stages):
        raise ValueError("Expected all 24 frame and all 24 global blocks")
    elements = 0
    for group in stages:
        for block in group:
            for site in SITES:
                layer = block.get_submodule(site)
                if layer.weight.device.type != "cpu":
                    raise ValueError("Pack the loaded CPU checkpoint inside the placement timer")
                elements += sum(p.numel() for p in layer.parameters())
                pack_layer(layer)
    if elements != ELEMENTS:
        raise ValueError(f"Unexpected frozen projection inventory: {elements}")
    native_setup = model.setup_lora_adapters
    receipt = dict(frozen_linear_elements=elements, packed_projection_modules=192,
                   persistent_weight_bytes_saved=elements * 2, fp32_factors_reinitialized=0)

    def setup(*args, **kwargs):
        native_setup(*args, **kwargs)
        # The original constructor chooses LoRA dtype from its frozen base.
        # Restore FP32 before the registered name-based A initialization and
        # before Adam takes references. B remains at its initial exact zero.
        receipt["fp32_factors_reinitialized"] = restore_factor_precision(model.lora_wrappers, 384)

    model.setup_lora_adapters = setup
    return receipt


def direct_restore(original):
    """Restore the exact parameter objects saved by the upstream freeze loop."""
    source = textwrap.dedent(inspect.getsource(original))
    old = [
        "prev_requires_grad.append((name, p.requires_grad))",
        "for name, req in prev_requires_grad:\n        param = dict(self.named_parameters())[name]",
    ]
    new = ["prev_requires_grad.append((p, p.requires_grad))", "for param, req in prev_requires_grad:"]
    for before, after in zip(old, new):
        if source.count(before) != 1:
            raise ValueError("The pinned TCO parameter restoration changed")
        source = source.replace(before, after)
    namespace = {}
    exec(compile(source, "<TCO direct flag restoration>", "exec"), original.__globals__, namespace)
    return namespace[original.__name__]


def use_direct_restore(model):
    model.forward = types.MethodType(direct_restore(type(model).forward), model)
