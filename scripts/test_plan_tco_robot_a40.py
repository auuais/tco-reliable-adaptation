"""CPU-only contract between the registered sessions and their three worker interfaces."""
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import unittest

from plan_tco_robot_a40 import build
from run_tco_robot_a40_session import session_inputs


class A40PlanTest(unittest.TestCase):
    def test_roster_order_and_worker_interfaces(self):
        schedule, files, _ = build(PurePosixPath("/workspace/tco-robot-a40-v1"))
        counts = {"a40-full": 0, "a40-8960mib": 0}
        seen = {}
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            plans = root / "plans"
            plans.mkdir()
            for name, data in files.items():
                (plans / name).write_text(json.dumps(data), encoding="utf-8")
            for session in schedule["sessions"]:
                key = session["id"]
                self.assertNotIn(key, seen)
                _, _, jobs, _, output = session_inputs(root, session)
                self.assertEqual(output, root / "outputs" / key)
                counts[session["profile"]] += len(jobs)
                if session["stage"] == "cache":
                    proof, = session["prerequisites"]
                    self.assertEqual(seen[proof]["stage"], "proof")
                    self.assertEqual(seen[proof]["profile"], session["profile"])
                    self.assertEqual(seen[proof]["scope"], session["scope"])
                    rows = [w for w in session["windows"] if w["role"] == "timed"]
                    first = [(w["scene"], w["budget_mib"]) for w in rows if w["repeat"] == 1]
                    second = [(w["scene"], w["budget_mib"]) for w in rows if w["repeat"] == 2]
                    self.assertEqual(first, second[::-1])
                seen[key] = session
        self.assertEqual(counts, {"a40-full": 116, "a40-8960mib": 21})


if __name__ == "__main__":
    unittest.main()
