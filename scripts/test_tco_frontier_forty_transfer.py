"""Verify the matched-horizon aggregates and fail-closed source-order checks."""
import unittest
from unittest.mock import patch

import numpy as np

import report_tco_frontier_forty_transfer as transfer


CASES = [("eth3d/courtyard", 17), ("eth3d/electro", 17)]


def fixtures():
    rows = []
    for case_index, (room, seed) in enumerate(CASES):
        dataset, name = room.split("/")
        for step, arms in transfer.ARMS.items():
            for arm_index, arm in enumerate(arms):
                for endpoint in transfer.OUTPUTS:
                    common = np.array([5., 12., 100., 10 * 2**30]) * (case_index + 1) * step
                    ratios = np.array([1.02 + .01 * case_index, .96, .4 + .2 * case_index, .75])
                    metrics = common * (ratios if arm_index else 1)
                    rows.append(dict(dataset=dataset, room=name, seed=seed, steps=step, arm=arm,
                                     id=f"{arm}-{name}", completed_adam_updates=step, readout=endpoint,
                                     status="completed", protocol="synthetic", emitted_points=200, valid_points=100,
                                     frames=[1, 2, 3, 4, 5], input_sha256=room, reference_sha256=name,
                                     model_receipt_sha256=arm, score_sha256=arm+endpoint, attempts=[1],
                                     allocation_retries=0, oom_count=0, view_permutations=[[0, 2, 1, 4, 3] for _ in range(step)],
                                     **dict(zip(transfer.FIELDS, metrics))))
    return rows


def release(rows):
    arms40 = transfer.ARMS[40]
    index = transfer.index_rows([({"rows": rows}, arms40)])
    available = [cell for cell in CASES if transfer.both(index, cell, 40)]
    aggregate = {ep:transfer.summarize(index, available, 40, ep, False) for ep in transfer.OUTPUTS}
    details = [dict(room=room, seed=seed, arms={a:dict(status=next(
        r["status"] for r in rows if r["room"] == room.split("/")[1] and r["arm"] == a)) for a in arms40})
        for room, seed in CASES]
    return dict(pair_details=details, by_stage={"pilot":{"available_comparisons":aggregate}})


class TransferTest(unittest.TestCase):
    def test_mixed_deadlines_leave_an_explicit_common_time_subset(self):
        cells=[(room,17) for room in transfer.NAMES]
        rows=[dict(row,dataset=room.split("/")[0],room=room.split("/",1)[1],input_sha256=room)
              for room,seed in cells for row in fixtures() if row["room"]=="courtyard"]
        index=transfer.index_rows([({"rows":rows},transfer.ARMS[40])])
        included=cells[1:]
        def summarize(c):
            return {ep:transfer.summarize(index,c,40,ep,False) for ep in transfer.OUTPUTS}
        details=[]
        for room,seed in cells:
            cap=3600 if room=="eth3d/courtyard" else 600
            details.append(dict(room=room,seed=seed,arms={arm:dict(status="completed",effective_watchdog_seconds=cap,
                attempts=[dict(watchdog_seconds=cap)]) for arm in transfer.ARMS[40]}))
        raw=dict(pair_details=details,deadline_amendment_sha256="synthetic amendment",by_stage={"pilot":dict(
            available_comparisons=summarize(cells),matched_by_600s_seeds=transfer.group(included),
            matched_by_600s_comparisons=summarize(included))})
        with patch.object(transfer,"DRAWS",20):
            a=transfer.analyze(5,raw,{"rows":rows},[({"rows":rows},transfer.ARMS[10])],{})
            self.assertEqual(len(a["deadlines"]["assigned_room_seeds"]["3600"]),1)
            self.assertEqual(a["deadlines"]["delivered_both_within_600s"],transfer.group(included))
            details[0]["arms"]["Full40"]["effective_watchdog_seconds"]=3600
            with self.assertRaisesRegex(ValueError,"deadline"):
                transfer.analyze(5,raw,{"rows":rows},[({"rows":rows},transfer.ARMS[10])],{})

    def test_matched_ratios_and_joint_uncertainty(self):
        rows = fixtures()
        index = transfer.index_rows([({"rows":rows}, [a for arms in transfer.ARMS.values() for a in arms])])
        expected = [[1.025, .96, .50, .75]] * 2
        change = transfer.transfer_difference(index, CASES, "supplied", True, expected)
        for item in change.values():
            for estimate in item.values():
                self.assertAlmostEqual(estimate, 0.)
        result = transfer.analyze(2,release(rows),{"rows":rows},[({"rows":rows},transfer.ARMS[10])],{})
        self.assertEqual(result["matched_pairs"],transfer.group(CASES))
        self.assertFalse(result["forty"]["supplied"]["upper_bounds_displayed"])
        np.testing.assert_allclose(transfer.performance(expected[0]), [2.5, -4., 2., 25.])
        self.assertEqual(result["retry_free_speedup"]["supplied"]["matched"], {"10":2., "40":2.})

    def test_mismatched_permutation_and_missing_surface(self):
        rows = fixtures()
        for row in rows:
            if row["room"] == "courtyard" and row["arm"] == "Full40":
                row["view_permutations"][0] = [2,0,1,4,3]
            if row["room"] == "electro" and row["arm"] == "Full10":
                row["status"] = "timeout"
        result = transfer.analyze(2,release(rows),{"rows":rows},[({"rows":rows},transfer.ARMS[10])],{})
        self.assertEqual(result["forty_pairs"], transfer.group(CASES))
        self.assertEqual(result["matched_pairs"], {})
        self.assertEqual([r["reason"] for r in result["exclusions"]],
                         ["first ten source permutations differ","missing ten-update pair"])
        self.assertIsNone(result["transfer"]["supplied"]["change_40_minus_10"])


if __name__ == "__main__":
    unittest.main()
