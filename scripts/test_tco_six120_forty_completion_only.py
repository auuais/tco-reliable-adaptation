"""CPU checks for the independently registered optional completion pass."""

import unittest
from unittest.mock import patch

import run_tco_six120_forty_completion_only as completion
from report_tco_six120_forty import NATIVE, PACKED
from run_tco_six120 import SEED


def scored():
    return dict(status="completed", score_status="scored")


class CompletionTests(unittest.TestCase):
    def test_eligible_only_when_no_pass_has_both_scores(self):
        group = {"schedule": [[{"slug": slug}, [NATIVE, PACKED]] for slug in ("first", "retry", "split", "error")]}
        first = {"first": {NATIVE: scored(), PACKED: scored()}, "split": {NATIVE: scored()},
                 "error": {NATIVE: scored(), PACKED: dict(status="completed", score_status="score_error")}}
        retry = {"retry": {NATIVE: scored(), PACKED: scored()}, "split": {PACKED: scored()}}
        self.assertEqual(completion.eligible_windows(dict(group=group, first=first, retry=retry)), ["split", "error"])
        self.assertIs(completion.earliest((first, retry), "status")["error"], first["error"])
        added = {"error": {NATIVE: scored(), PACKED: scored()}, "split": {NATIVE: scored(), PACKED: scored()}}
        self.assertIs(completion.earliest((first, retry, added), "score_status")["error"], added["error"])

    def test_keeps_primary_order_and_ordinals(self):
        group = {"schedule": [[{"slug": "kitti__window_a"}, [PACKED, NATIVE]],
                              [{"slug": "kitti__window_b"}, [NATIVE, PACKED]],
                              [{"slug": "kitti__window_c"}, [PACKED, NATIVE]]]}
        selected = ["kitti__window_c", "kitti__window_b"]
        jobs = list(completion.completion_jobs("kitti", group, completion.PHASE, selected))
        self.assertEqual([job["slug"] for job in jobs], ["kitti__window_b"] * 2 + ["kitti__window_c"] * 2)
        self.assertEqual([job["deployment"] for job in jobs], [NATIVE, PACKED, PACKED, NATIVE])
        self.assertEqual([job["window_ordinal"] for job in jobs], [2, 2, 3, 3])
        self.assertEqual([job["within_block_position"] for job in jobs], [1, 2, 1, 2])
        self.assertTrue(all(job["seed"] == SEED and job["steps"] == job["readout_update"] == 40
                            and job["id"].endswith("_completion") for job in jobs))

    def test_empty_eligibility_does_not_take_gpu_lock(self):
        with patch.object(completion.primary.runner.frontier, "host_lock", side_effect=AssertionError("GPU touched")):
            self.assertTrue(completion.run_pending({}, {}, {"kitti": []}))


if __name__ == "__main__":
    unittest.main()
