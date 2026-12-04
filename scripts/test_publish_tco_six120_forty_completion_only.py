"""Verify the portable selection trace against split deliveries and score errors."""

import unittest

from publish_tco_six120_forty_completion_only import ARMS, selections


def attempt(slug, arm, status="completed", score_status="scored"):
    return dict(slug=slug, deployment=arm, status=status, score_status=score_status)


class CompletionLedgerTests(unittest.TestCase):
    def test_selects_earliest_same_pass_for_each_endpoint(self):
        schedule = [(dict(slug=slug), i, ARMS) for i, slug in enumerate(("intact", "unscored", "split"), 1)]
        first = [*(attempt("intact", arm) for arm in ARMS), attempt("unscored", ARMS[0]),
                 attempt("unscored", ARMS[1], score_status="score_error"), attempt("split", ARMS[0])]
        retry = [attempt("split", ARMS[1])]
        optional = [*(attempt("unscored", arm) for arm in ARMS), attempt("split", ARMS[1])]
        result = selections(schedule, first, retry, optional)
        self.assertEqual(result["intact"], {"primary": {"resources_pass": "first", "geometry_pass": "first"},
                                           "through_completion": {"resources_pass": "first", "geometry_pass": "first"}})
        self.assertEqual(result["unscored"], {"primary": {"resources_pass": "first", "geometry_pass": None},
                                             "through_completion": {"resources_pass": "first", "geometry_pass": "completion"}})
        self.assertEqual(result["split"], {"primary": {"resources_pass": None, "geometry_pass": None},
                                          "through_completion": {"resources_pass": None, "geometry_pass": None}})


if __name__ == "__main__":
    unittest.main()
