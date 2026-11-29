"""Exercise gate and balanced confirmation roster without touching any dataset."""
import unittest

from lock_tco_fixed_camera_fresh import SEEDS, choose, job_list


def sample_rooms():
    return [dict(split="Validation", visit=i, site_group=i, frames=list(range(5)), input_sha256=str(i),
                 slug=f"room{i}", room=f"arkit/{i}/{i}") for i in range(6)]


class FreshLockTest(unittest.TestCase):
    def test_gate_decision_and_control(self):
        self.assertIsNone(choose(dict(selected=None)))
        name = "Fixed10/supplied"
        checks = {cohort: {"quality": {"passed": True}} for cohort in ("development", "stress", "office")}
        entry = dict(exposed_point_pass=True, ranking_inputs_complete=True, gates=checks,
                     time_match=dict(selected_steps=4))
        report = dict(selected=name, candidates={name: entry}, time_matched_baseline_available=True)
        self.assertEqual(choose(report), (name, "Full4"))
        checks["office"]["quality"]["passed"] = False
        with self.assertRaises(ValueError):
            choose(report)

    def test_both_nominees_use_one_frozen_per_visit_and_matched_seed_controls(self):
        rooms = sample_rooms()
        for selected, total in (("Fixed10/supplied", 78), ("Cache10/supplied", 60)):
            jobs = job_list(rooms, selected, "Full5")
            self.assertEqual(jobs, job_list(rooms, selected, "Full5"))
            self.assertEqual(len({j["id"] for j in jobs}), total)
            for room in rooms:
                block = [j for j in jobs if j["room"] == room["room"]]
                for arm in ("Full10", "Cache10", "Full5", "ZERO", "Fixed10"):
                    expected = set(SEEDS)
                    if arm == "ZERO":
                        expected = {7}
                    if arm == "Fixed10" and selected == "Cache10/supplied":
                        expected = set()
                    self.assertEqual({j["seed"] for j in block if j["arm"] == arm}, expected)
            self.assertEqual({j["steps"] for j in jobs if j["arm"] == "Full5"}, {5})

    def test_duplicate_physical_site_fails(self):
        rooms = sample_rooms()
        rooms[4]["site_group"] = rooms[0]["site_group"]
        with self.assertRaises(ValueError):
            job_list(rooms, "Cache10/supplied", "Full4")


if __name__ == "__main__":
    unittest.main()
