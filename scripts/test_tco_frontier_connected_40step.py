"""Check the alternate-context control roster and local launch boundary without a GPU."""
import unittest
from unittest.mock import patch

import run_tco_frontier_connected_40step as connected
from tco_final_ln_protocol import read


def synthetic_packet():
    return dict(dataset="eth3d", room="courtyard", slug="courtyard_bridge", frames=[0, 15, 20, 33, 35],
                raster=[350, 518], input_sha256="new input", input_file_sha256="model file",
                reference_sha256="new reference", reference_file_sha256="reference file")


class ConnectedControlTests(unittest.TestCase):
    def setUp(self):
        self.reg = read(connected.original.REGISTER)

    def test_changes_only_context_and_keeps_original_optimizer(self):
        parents = {j["id"]: j for j in self.reg["jobs"]}
        rows = connected.paired_jobs(self.reg, synthetic_packet())
        for j in rows:
            parent = parents[j["original_context_id"]]
            for key in ("seed", "arm", "steps", "raster", "paired_preset_sha256", "model_worker_sha256"):
                self.assertEqual(j[key], parent[key])
            self.assertEqual(j["common_frames"], [0, 15, 20])
            self.assertNotEqual(j["input_sha256"], parent["input_sha256"])
            self.assertNotIn("original_10_id", j)
        self.assertEqual([(j["seed"], j["arm"]) for j in rows], [
            (17, "Full40"), (17, "PackedStorage40"), (117, "PackedStorage40"), (117, "Full40")])
        with self.assertRaises(ValueError):
            connected.paired_jobs(self.reg, dict(synthetic_packet(), frames=[0, 5, 10, 15, 20]))

    def test_same_watchdog_different_model_packet_and_receipt_root(self):
        rows = connected.paired_jobs(self.reg, synthetic_packet())
        fake = dict(jobs=rows, evaluation={"watchdog_seconds": 600})
        usual_private = connected.original.gpu.PRIVATE

        def dispatch(reg, limit, batch):
            self.assertEqual(limit, 2)
            self.assertIsNone(batch)
            self.assertEqual(connected.original.gpu.PREP, connected.PREP)
            self.assertEqual(connected.original.gpu.PRIVATE, connected.PRIVATE)
            self.assertEqual(connected.original.gpu.WORKER, connected.original.WORKER)
            connected.original.gpu.launch(reg["jobs"][0], reg)

        with patch.object(connected.original, "run", side_effect=dispatch), patch.object(
                connected.timed, "launch_short") as launch:
            connected.dispatch(fake, "run", 2)
            launch.assert_called_once_with(rows[0], fake, {"local_jobs": {j["id"]: 600 for j in rows}})
        self.assertEqual(connected.original.gpu.PRIVATE, usual_private)


if __name__ == "__main__":
    unittest.main()
