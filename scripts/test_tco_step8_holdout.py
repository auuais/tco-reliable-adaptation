"""Regression checks for the step-eight registration and saved adapter readout."""
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_tco_step8_holdout as study


class Registration(unittest.TestCase):
    def test_complete_counterbalanced_design(self):
        roster = dict(fresh=[dict(slug=str(i), site_group=str(i)) for i in range(4)],
                      office=dict(slug="office"))
        jobs = study.make_jobs(roster)
        self.assertEqual(len(jobs), 40)
        self.assertEqual(len({j["id"] for j in jobs}), 40)
        positions = defaultdict(Counter)
        for start in range(0, 40, 4):
            *resource, quality = jobs[start:start + 4]
            self.assertEqual({(r["slug"], r["seed"]) for r in resource}, {(quality["slug"], quality["seed"])})
            self.assertEqual({r["method"] for r in resource}, set(study.METHODS))
            self.assertEqual(quality["steps"], 10)
            for row in resource:
                positions[row["method"]][row["within_block_position"]] += 1
                self.assertEqual(row["steps"], 8 if row["method"] == "step8" else 10)
        self.assertTrue(all(set(counts.values()) == {3, 4} for counts in positions.values()))

    def test_branch_names_keep_the_complete_trajectory_size(self):
        trajectory = dict(id="quality", steps=10, method="final10", readout_update=10)
        self.assertIs(study.branch_job(trajectory, "final10"), trajectory)
        self.assertEqual(study.branch_job(trajectory, "step8"),
                         dict(id="quality_step8", steps=10, method="step8", readout_update=8))


class Readout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Path("/workspace/third_party/TCO").is_dir():
            raise unittest.SkipTest("Run decoder fixture checks inside the pinned research Docker image")
        import torch
        import run_tco_step8_holdout_model
        cls.torch, cls.worker = torch, run_tco_step8_holdout_model

    def test_post_eight_slice_is_used_without_writing_to_parameters(self):
        torch, worker = self.torch, self.worker
        layer = torch.nn.Linear(3, 2)
        original = layer.forward
        layer.original_layer = torch.nn.Linear(3, 2)
        layer.dropout = torch.nn.Identity()
        layer.scaling = 4
        a = torch.arange(60, dtype=torch.float32).reshape(20, 3)
        b = torch.arange(40, dtype=torch.float32).reshape(2, 20)
        deploy = SimpleNamespace(factors={layer: (a, b)}, captured=[6, 7, 8, 9, 10])
        inputs = torch.ones(5, 3)
        live_versions = [p._version for p in layer.parameters()]
        with worker.step8_factors(deploy), torch.no_grad():
            got = layer(inputs)
        expected = layer.original_layer(inputs) + (inputs @ a[8:12].t() @ b[:, 8:12].t()) * 4
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        self.assertEqual(layer.forward, original)
        self.assertEqual([p._version for p in layer.parameters()], live_versions)

    def test_standalone_stops_at_eight_and_uses_native_readout(self):
        worker = self.worker
        fake_path = SimpleNamespace(start=0)
        packet, out = object(), Path("out")
        job = dict(steps=8, arm=study.ARM)
        sample = dict(active_counts=[384] * 8, view_permutations=[[0, 1, 2, 3, 4]] * 8)
        stock = worker.packed.worker
        packing_receipt = {"fp32_factors_reinitialized": 0}

        def run(case, inputs, target):
            self.assertEqual(case, dict(job, arm="Full10"))
            self.assertEqual(stock.STEPS["Full10"], 8)
            self.assertIs(inputs, packet)
            self.assertIs(target, out)
            stock.place(SimpleNamespace(depth_head=object()), fake_path)
            packing_receipt["fp32_factors_reinitialized"] = 384
            stock.write_new(out / "complete.json", sample)

        def storage(_head, record):
            for _ in range(8):
                record(dict(native_views=5, forecast=0, actual=[0]))

        with patch.object(stock, "run", run), patch.object(stock, "place"),                 patch.object(stock, "write_new") as write, patch.object(worker.packed, "use_direct_restore"),                 patch.object(worker.packed, "install_storage_backward", storage),                 patch.object(worker.packed, "pack_model", return_value=packing_receipt):
            worker.short_deployment(job, packet, out)
        self.assertEqual(stock.STEPS["Full10"], 10)
        receipt = write.call_args.args[1]
        self.assertEqual(receipt["arm"], study.ARM)
        self.assertEqual(receipt["actual_single_source_renderer_matches"], 8)
        self.assertNotIn("effective_lora_average_receipt", receipt)


if __name__ == "__main__":
    unittest.main()

