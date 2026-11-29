"""Exercise amended per-case cloud eligibility without owning any compute device."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import prepare_tco_frontier_3090_timeout as recovery
from tco_final_ln_protocol import read, seal, sha


class TimeoutSelectionTests(unittest.TestCase):
    def test_amended_and_original_windows_differ(self):
        reg = read(recovery.forty.REGISTER)
        policy = read(recovery.amended.POLICY)
        for job, budget in ((reg["jobs"][0], 3600), (reg["jobs"][2], 600)):
            for observed in (600, 3600):
                with self.subTest(job=job["id"], observed=observed), tempfile.TemporaryDirectory() as d:
                    attempt = Path(d) / "cases" / job["id"] / "attempt01"
                    start = dict(id=job["id"], timeout_seconds=observed, worker_sha256=job["model_worker_sha256"],
                                 registration_sha256=sha(recovery.forty.REGISTER), device="NVIDIA GeForce RTX 3080",
                                 rental_compute_usd=0)
                    seal(attempt / "job.json", job)
                    seal(attempt / "start.json", start)
                    with patch.object(recovery.forty, "PRIVATE", Path(d)), patch.object(
                            recovery.amended, "verified_policy", return_value=(reg, policy)):
                        with self.assertRaises(ValueError):
                            recovery.timeout_case(job["id"])
                        seal(attempt / "terminal.json", dict(id=job["id"], attempt=1, status="timeout",
                             complete_sha256=None, stopped=True, rental_compute_usd=0))
                        if observed != budget:
                            with self.assertRaises(ValueError):
                                recovery.timeout_case(job["id"])
                        else:
                            record = recovery.timeout_case(job["id"])
                            self.assertEqual(record["effective_watchdog_seconds"], budget)
                            self.assertEqual(record["deadline_amendment_sha256"], sha(recovery.amended.POLICY))
                            self.assertEqual(recovery.choose_cases(True, [], True), [job["id"], recovery.FIRE])

    def test_optional_and_default_order(self):
        self.assertEqual(recovery.choose_cases(False, [], False), list(recovery.OFFICE))
        self.assertEqual(recovery.choose_cases(False, [], True), [*recovery.OFFICE, recovery.FIRE])
        self.assertEqual(recovery.choose_cases(True, ["forty_case"], False), ["forty_case"])
        with self.assertRaises(ValueError):
            recovery.choose_cases(True, [recovery.FIRE], True)
        with self.assertRaises(ValueError):
            recovery.choose_cases(True, ["duplicate", "duplicate"], False)


if __name__ == "__main__":
    unittest.main()
