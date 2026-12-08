"""CPU validation against native non-reentrant checkpoint on PyTorch 2.7.1."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from tco_robot_projection import MIB, ProjectionDispatch, install_projection_policy, select_plan


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(8, 8)
        self.attn.proj = nn.Linear(8, 8)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(8, 16)
        self.mlp.fc2 = nn.Linear(16, 8)
        self.drop = nn.Dropout(0.15)

    def forward(self, value, pos=None):
        value = value + self.attn.proj(self.attn.qkv(value).tanh())
        return value + self.mlp.fc2(self.drop(torch.nn.functional.gelu(self.mlp.fc1(value))))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = nn.Module()
        self.aggregator.use_reentrant = False
        self.aggregator.aa_block_size = 1
        self.aggregator.frame_blocks = nn.ModuleList([Block()])
        self.aggregator.global_blocks = nn.ModuleList([Block()])

    def _process_frame_attention(self, value):
        return checkpoint(self.aggregator.frame_blocks[0], value, None, use_reentrant=False)

    def _process_global_attention(self, value):
        return checkpoint(self.aggregator.global_blocks[0], value, None, use_reentrant=False)

    def forward(self, value):
        return self._process_global_attention(self._process_frame_attention(value))


class ProjectionPolicyTest(unittest.TestCase):
    KEY = 'global:0/attn.qkv/aten.addmm.default/0'
    SECOND_KEY = 'frame:0/mlp.fc1/aten.addmm.default/0'

    def setUp(self):
        torch.manual_seed(1017)
        self.model = Model()
        self.inputs = torch.randn(2, 7, 8)

    def evaluate(self):
        torch.manual_seed(1729)
        self.model.zero_grad(set_to_none=True)
        value = self.inputs.detach().requires_grad_()
        with torch.autocast('cpu', torch.bfloat16):
            result = self.model(value)
        result.square().mean().backward()
        return [result.detach(), value.grad, *(parameter.grad for parameter in self.model.parameters())]

    def test_exact_forward_and_signed_gradients(self):
        expected = self.evaluate()
        with install_projection_policy(self.model, plan=(self.KEY, self.SECOND_KEY), budget_mib=1) as policy:
            for _ in range(2):
                actual = self.evaluate()
                policy.validate_update()
                for old, new in zip(expected, actual):
                    torch.testing.assert_close(old, new, atol=0, rtol=0)
        self.assertEqual(len(policy.report()['updates']), 2)
        for row in policy.report()['updates']:
            self.assertEqual(row['hits'], sorted((self.KEY, self.SECOND_KEY)))
            self.assertEqual(row['retained_bytes'], 2 * 7 * (8 + 16) * 2)
        for old, new in zip(expected, self.evaluate()):
            torch.testing.assert_close(old, new, atol=0, rtol=0)

    def test_missing_fails_validation(self):
        target = 'global:0/attn.qkv/aten.addmm.default/1'
        with self.assertRaisesRegex(RuntimeError, 'Missing forward'):
            with install_projection_policy(self.model, plan=(target,), budget_mib=1) as policy:
                self.evaluate()
                policy.validate_update()

    def test_forward_hit_without_replay_fails_validation(self):
        target = 'global:0/mlp.fc2/aten.addmm.default/0'
        with self.assertRaisesRegex(RuntimeError, 'Missing replay'):
            with install_projection_policy(self.model, plan=(target,), budget_mib=1) as policy:
                self.evaluate()
                self.assertEqual(policy.saved, {target})
                self.assertEqual(policy.hits, set())
                policy.validate_update()

    def test_window_exit_requires_validating_cached_updates(self):
        with self.assertRaisesRegex(RuntimeError, 'without validating'):
            with install_projection_policy(self.model, plan=(self.KEY,), budget_mib=1):
                self.evaluate()

    def test_budget_uses_full_unique_storage(self):
        with self.assertRaisesRegex(RuntimeError, 'would exceed'):
            with install_projection_policy(self.model, plan=(self.KEY, self.SECOND_KEY), budget_mib=400 / MIB) as policy:
                self.evaluate()
        self.assertEqual(policy.cached_bytes, 0)

    def test_diagnostic_marks_native_replay_and_early_stop(self):
        with install_projection_policy(self.model, diagnostic=True) as policy:
            self.evaluate()
            policy.validate_update()
        by_key = {row['key']: row for row in policy.report()['candidates']}
        self.assertTrue(by_key[self.KEY]['replayed'])
        self.assertGreater(by_key[self.KEY]['bytes'], 0)
        self.assertFalse(by_key['global:0/mlp.fc2/aten.addmm.default/0']['replayed'])

    def test_ranking_uses_worst_scene_storage_and_matched_replay(self):
        def row(key, size, time, replayed=True):
            return dict(key=key, bytes=size, replay_cuda_ms=time, replayed=replayed)

        reports = [dict(candidates=[row('one', MIB, 4), row('two', MIB, 3), row('missing', MIB, 8)]),
                   dict(candidates=[row('one', 2 * MIB, 4), row('two', MIB, 3), row('missing', MIB, 8, False)])]
        self.assertEqual(select_plan(reports, 2)['plan'], ['two'])


class PinnedProjectionTest(unittest.TestCase):
    def test_resident_original_layer_survives_lora_wrapping(self):
        root = Path(__file__).resolve().parents[1] / 'third_party' / 'TCO'
        sys.path.insert(0, str(root))
        sys.path.insert(0, str(root / 'base_models' / 'vggt'))
        from peft.lora import LoRAWrapper
        from vggt.layers.block import Block as NativeBlock
        from tco_frontier_projection import pack_layer, restore_factor_precision

        def prepare():
            torch.manual_seed(7)
            model = Model().eval()
            blocks = [NativeBlock(8, 2, qk_norm=True), NativeBlock(8, 2, qk_norm=True)]
            model.aggregator.frame_blocks[0], model.aggregator.global_blocks[0] = blocks
            for block in blocks:
                block.requires_grad_(False)
                for path in ('attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2'):
                    pack_layer(block.get_submodule(path))
            return model, blocks

        def evaluate(model, blocks):
            torch.manual_seed(19)
            wrappers = [LoRAWrapper(block) for block in blocks]
            restore_factor_precision(wrappers, 16)
            factors = [p for wrapper in wrappers for p in wrapper.get_lora_parameters()]
            inputs = torch.randn(2, 7, 8, requires_grad=True)
            with torch.autocast('cpu', torch.bfloat16):
                output = model(inputs)
            output.square().mean().backward()
            return [output.detach(), inputs.grad, *(p.grad for p in factors)]

        native, native_blocks = prepare()
        expected = evaluate(native, native_blocks)
        plan = ('global:0/attn.qkv/aten.addmm.default/0', 'frame:0/mlp.fc1/aten.addmm.default/0')
        for scope in ('checkpoint', 'projection'):
            with self.subTest(scope=scope):
                candidate, candidate_blocks = prepare()
                operators = set()
                native_dispatch = ProjectionDispatch.__torch_dispatch__

                def observe(mode, func, types, args=(), kwargs=None):
                    operators.add(str(func))
                    return native_dispatch(mode, func, types, args, kwargs)

                with (patch.object(ProjectionDispatch, '__torch_dispatch__', observe),
                      install_projection_policy(candidate, plan=plan, budget_mib=1, verify_values=True,
                                                scope=scope) as policy):
                    actual = evaluate(candidate, candidate_blocks)
                    policy.validate_update()
                self.assertEqual(policy.report()['updates'][0]['exact_replay_values'], 2)
                self.assertIn('aten.addmm.default', operators)
                self.assertEqual('aten.gelu.default' in operators, scope == 'checkpoint')
                for old, new in zip(expected, actual):
                    torch.testing.assert_close(old, new, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
