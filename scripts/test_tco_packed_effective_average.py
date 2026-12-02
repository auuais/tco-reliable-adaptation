"""CPU fixtures for post-Adam effective averaging and the PackedStorage10 worker bridge."""
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from run_tco_packed_effective_average_model import CAPTURE_STEPS, EffectiveAverage, run


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AverageTests(unittest.TestCase):
    def test_actual_adam_captures_and_readout(self):
        gen = torch.Generator().manual_seed(17)
        upstream = Path(__file__).resolve().parents[1] / "third_party/TCO/peft/lora.py"
        lora = load_module("upstream_lora", upstream)
        layer = lora.LoRALayer(torch.nn.Linear(7, 9), rank=4, alpha=16)
        factors = (layer.lora_A, layer.lora_B)
        optimizer = torch.optim.Adam(factors, lr=0.07)
        model = SimpleNamespace(
            backbone_peft_setup=lambda: (optimizer, factors),
            disable_lora_gradients=lambda: layer.requires_grad_(False),
            lora_wrappers=[SimpleNamespace(lora_layers={"proj": layer})],
        )
        average = EffectiveAverage()
        average.attach(model, expected_layers=1)
        model.backbone_peft_setup()
        expected = []
        x = torch.randn((2, 5, 3, 7), generator=gen)
        for step in range(1, 11):
            for p in factors:
                p.grad = torch.randn(p.shape, generator=gen)
            optimizer.step()
            if step in CAPTURE_STEPS:
                expected.append(tuple(p.detach().clone() for p in factors))
            self.assertEqual(average.captured, [s for s in CAPTURE_STEPS if s <= step])
            self.assertEqual(layer.forward.__func__, type(layer).forward)

        a, b = average.factors[layer]
        torch.testing.assert_close(a, torch.cat([pair[0] for pair in expected], dim=0), rtol=0, atol=0)
        torch.testing.assert_close(b, torch.cat([pair[1] for pair in expected], dim=1), rtol=0, atol=0)
        effective = torch.stack([bp @ ap for ap, bp in expected]).mean(dim=0) * layer.scaling
        separate_means = b.reshape(9, 5, 4).mean(1) @ a.reshape(5, 4, 7).mean(0) * layer.scaling
        torch.testing.assert_close((b @ a) * (layer.scaling / 5), effective)
        self.assertFalse(torch.allclose(separate_means, effective))
        self.assertFalse(torch.allclose(expected[-1][1] @ expected[-1][0] * layer.scaling, effective))

        model.disable_lora_gradients()
        self.assertIs(layer.lora_A, factors[0])
        self.assertIs(layer.lora_B, factors[1])
        self.assertTrue(all(int(optimizer.state[p]["step"]) == 10 for p in factors))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            observed = layer(x)
            target = layer.original_layer(x) + ((x @ a.t()) @ b.t()) * (layer.scaling / 5)
        self.assertEqual(observed.dtype, torch.bfloat16)
        self.assertEqual(observed.shape, (2, 5, 3, 9))
        torch.testing.assert_close(observed, target, rtol=0, atol=0)
        self.assertEqual(average.receipt(), dict(
            post_adam_steps=[6, 7, 8, 9, 10], layers=1,
            training_rank=4, readout_rank=20, snapshot_factor_dtype="float32",
            readout_autocast="bfloat16", retained_factor_bytes=20 * (7 + 9) * 4,
            final_decoder_calls_per_layer=1,
        ))

    def test_missing_update_and_missing_readout_rejected(self):
        average = EffectiveAverage()
        with self.assertRaises(ValueError):
            average.deploy()
        with self.assertRaises(ValueError):
            average.receipt()

    def test_historical_bridge_passes_the_same_job_and_preserves_readout_metadata(self):
        native = SimpleNamespace(place=lambda *_: None, write_new=lambda *_: None)
        job = dict(arm="PackedStorage10", profile="clean", steps=10, effective_lora_average=True)
        model, path, packet = SimpleNamespace(depth_head=object()), SimpleNamespace(start=0), Path("room.npz")
        frames = (5, 28, 42, 3)
        out = Path("test")
        orders = [[0, 2, 1, 3, 4]] * 10
        shared = dict(active_counts=[384] * 10, view_permutations=orders, steps=10)
        tapes = [dict(native_views=5, forecast=0, actual=[0])] * 10
        projections = {"fp32_factors_reinitialized": 384}

        def execute(run_job, run_packet, run_out):
            self.assertEqual(run_job, dict(job, arm="Full10"))
            self.assertEqual((run_packet, run_out), (packet, out))
            native.place(model, path)
            for tape in tapes:
                record_tape(tape)
            np.savez_compressed(out / "readouts.npz", canonical_native=np.ones(frames),
                                canonical_supplied=np.zeros(frames), canonical_shared_s0=np.zeros(frames))
            native.write_new(out / "complete.json", shared)

        def storage(head, callback):
            self.assertIs(head, model.depth_head)
            nonlocal record_tape
            record_tape = callback

        record_tape = None
        native.run = execute
        source = Path(__file__).with_name("run_tco_frontier_depth_storage_model.py")
        with patch.dict(sys.modules, {"run_tco_fixed_camera": native}):
            packed = load_module("historical_packed_worker", source)
        receipt = {}
        native.write_new = lambda _, value: receipt.update(value)
        with patch.dict(sys.modules, {"run_tco_frontier_depth_storage_model": packed}), \
                patch.object(packed, "pack_model", return_value=projections), \
                patch.object(packed, "use_direct_restore"), \
                patch.object(packed, "install_storage_backward", storage), \
                patch.object(np, "savez_compressed") as save_readouts, \
                patch.object(EffectiveAverage, "attach") as attach, \
                patch.object(EffectiveAverage, "receipt", return_value={"ok": True}):
            run(job, packet, out)
        attach.assert_called_once_with(model)
        self.assertEqual(receipt, dict(shared, arm="PackedStorage10", depth_storage_tapes=tapes,
                                       packed_projections=projections, forecasts_matching_renderer=10,
                                       actual_single_source_renderer_matches=10,
                                       effective_lora_average_receipt={"ok": True}))
        self.assertEqual(save_readouts.call_args.args, (out / "readouts.npz",))
        readouts = save_readouts.call_args.kwargs
        self.assertEqual(readouts["canonical_native"].shape, frames)
        self.assertEqual(readouts["canonical_supplied"].shape, frames)


if __name__ == "__main__":
    unittest.main()
