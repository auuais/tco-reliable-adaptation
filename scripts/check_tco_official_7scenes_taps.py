"""Check retained-tap parity using the pinned VGGT blocks on CPU."""

import argparse
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from tco_frozen_prefix import SceneAggregator, TAPS


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/TCO"


def check():
    sys.path[:0] = [str(UPSTREAM / "base_models/vggt"), str(UPSTREAM)]
    from vggt.models.aggregator import Aggregator, slice_expand_and_flatten

    LoRALayer = run_path(str(UPSTREAM / "peft/lora.py"))["LoRALayer"]
    native_source = (UPSTREAM / "tco_vggt_lora.py").read_bytes()
    native_methods = {"aggregate_with_patch_tokens", "_process_frame_attention", "_process_global_attention"}
    # Load these methods verbatim without importing the rasterizer used elsewhere in TCO.
    tree = ast.parse(native_source)
    native = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TCO_VGGT_LoRA")
    body = [node for node in native.body if isinstance(node, ast.FunctionDef) and node.name in native_methods]
    namespace = dict(torch=torch, checkpoint=checkpoint, slice_expand_and_flatten=slice_expand_and_flatten)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(UPSTREAM / "tco_vggt_lora.py"), "exec"), namespace)

    class MiniVGGT(nn.Module):
        def __init__(self):
            super().__init__()
            self.aggregator = Aggregator(img_size=42, embed_dim=32, num_heads=4, patch_embed="conv")
            self.depth_head = nn.Module()
            self.depth_head.intermediate_layer_idx = TAPS
            self.requires_grad_(False)
            for block in (*self.aggregator.frame_blocks, *self.aggregator.global_blocks):
                for parent, key in ((block.attn, "qkv"), (block.attn, "proj"), (block.mlp, "fc1"), (block.mlp, "fc2")):
                    adapter = LoRALayer(getattr(parent, key), rank=4, alpha=16)
                    with torch.no_grad():
                        adapter.lora_B.normal_(std=0.01)
                    setattr(parent, key, adapter)

    for key in native_methods:
        setattr(MiniVGGT, key, namespace[key])

    torch.set_num_threads(1)
    torch.manual_seed(93)
    original = MiniVGGT().eval()
    retained = deepcopy(original).eval()
    limited = SceneAggregator(retained, start=0, reuse=False, stream=False)
    cases = []
    for views in (3, 5):
        for bf16 in (False, True):
            sample = torch.randn(views, 6, 32)
            left, right = (sample.clone().requires_grad_() for _ in range(2))
            inputs_left = [left, *(p for p in original.parameters() if p.requires_grad)]
            inputs_right = [right, *(p for p in retained.parameters() if p.requires_grad)]
            with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
                full, start = original.aggregate_with_patch_tokens(left, 1, views, 28, 42, use_checkpoint=True)
                sparse, sparse_start = limited(right, 1, views, 28, 42, use_checkpoint=True)
            assert start == sparse_start == 5 and len(full) == len(sparse) == 24
            assert tuple(i for i, tap in enumerate(sparse) if tap is not None) == TAPS
            signed = [torch.randn_like(full[i]) for i in TAPS]
            assert all(torch.equal(full[i], sparse[i]) for i in TAPS)
            expected = torch.autograd.grad([full[i] for i in TAPS], inputs_left, grad_outputs=signed)
            observed = torch.autograd.grad([sparse[i] for i in TAPS], inputs_right, grad_outputs=signed)
            assert any((g > 0).any() and (g < 0).any() for g in expected)
            assert all(torch.equal(a, b) for a, b in zip(expected, observed))
            cases.append(dict(views=views, autocast="bfloat16" if bf16 else "disabled", taps=list(TAPS),
                              gradient_tensors=len(expected), gradient_max_abs=0.0, taps_bitwise_equal=True))
    return dict(passed=True, cpu_torch=torch.__version__, upstream_source_sha256=sha256(native_source).hexdigest(),
                retained_aggregator_sha256=sha256((ROOT / "scripts/tco_frozen_prefix.py").read_bytes()).hexdigest(),
                frame_attention_blocks=24, global_attention_blocks=24, lora_rank=4, checkpointed=True, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(check(), indent=2) + "\n", encoding="utf-8")
