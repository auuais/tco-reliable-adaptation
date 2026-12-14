"""Check the budget-matched selection comparison on small known assignments."""

import unittest

from report_tco_cross_view_depth_policy import ALWAYS, CAMERA, DEPTH, FROZEN, budget_matched, contrast


def case(adapt, adapted_error, score, dataset="hypersim"):
    def errors(value):
        return dict(accuracy_mm=value, completeness_mm=value)
    return dict(dataset=dataset, signal=dict(adapt=adapt, depth=dict(score=score)),
                candidates={FROZEN: errors(100), ALWAYS: errors(adapted_error)},
                policies={CAMERA: FROZEN, DEPTH: ALWAYS if adapt else FROZEN})


class SelectionAnalysis(unittest.TestCase):
    def test_permutation_conditions_on_support_and_keeps_all_agreeing_sites(self):
        rows = [case(True, 80, .02), case(False, 120, .002), case(False, 5, None)]
        stats = budget_matched(rows)
        self.assertEqual(stats["assignments"], 2)
        self.assertAlmostEqual(stats["observed_gain_pct"][0], 20 / 3)
        self.assertAlmostEqual(stats["expected_gain_pct"][0], 0)
        self.assertEqual(stats["fraction_at_least_as_good"], [.5, .5])
        self.assertAlmostEqual(stats["within_dataset_spearman"]["hypersim"][0], 1)

    def test_dataset_fixed_assignments_offer_no_selection_evidence(self):
        stats = budget_matched([case(True, 80, .015), case(False, 200, .002, "real")])
        self.assertEqual(stats["assignments"], 1)
        self.assertEqual(stats["fraction_at_least_as_good"], [None, None])
        self.assertAlmostEqual(stats["selection_advantage_pp"][0], 0)

    def test_raw_mean_and_per_site_ratio_can_differ(self):
        a, b = case(True, 80, .02), case(True, 12, .02)
        b["candidates"][FROZEN] = dict(accuracy_mm=10, completeness_mm=10)
        x = contrast([a, b], DEPTH, CAMERA)
        self.assertAlmostEqual(x["paired_gain_pct"][0], 0)
        self.assertAlmostEqual(x["raw_mean_gain_pct"][0], 100 * (1 - 92 / 110))
        self.assertEqual(x["any_over_5_worse"], 1)


if __name__ == "__main__":
    unittest.main()
