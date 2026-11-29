from itertools import permutations
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from tco_frontier_source_schedule import balanced_renderer, balanced_sources, set_source


class SourceScheduleTest(unittest.TestCase):
    def test_swaps_only_two_labels(self):
        for order in permutations(range(5)):
            for source in range(5):
                expected = list(order)
                i = expected.index(source)
                expected[0], expected[i] = expected[i], expected[0]
                self.assertEqual(set_source(torch.tensor(order), source).tolist(), expected)

    def test_actual_draws_and_ordinary_rng_state(self):
        def ordinary():
            return torch.randperm(5)
        module = SimpleNamespace(compute_tco_losses=ordinary)
        torch.manual_seed(15)
        before = ordinary()
        random_orders = [ordinary() for _ in range(10)]
        after = ordinary()
        torch.manual_seed(15)
        original_draw = torch.randperm
        with balanced_renderer(torch, module, 17):
            self.assertEqual(ordinary().tolist(), before.tolist())
            observed = [module.compute_tco_losses() for _ in range(10)]
            self.assertEqual(ordinary().tolist(), after.tolist())
        self.assertIs(torch.randperm, original_draw)
        self.assertIs(module.compute_tco_losses, ordinary)
        sources = balanced_sources(17)
        self.assertEqual([sorted(sources[:5]), sorted(sources[5:])], [list(range(5))]*2)
        self.assertEqual([x[0].item() for x in observed], sources)
        for actual, original, src in zip(observed, random_orders, sources):
            self.assertTrue(torch.equal(actual, set_source(original, src)))

    def test_nested_tco_observer_records_deployed_order(self):
        module = SimpleNamespace(compute_tco_losses=lambda: torch.randperm(5))
        recorded = []
        with balanced_renderer(torch, module, 117):
            native_draw = torch.randperm

            def observer(*args, **kwargs):
                order = native_draw(*args, **kwargs)
                recorded.append(order.tolist())
                return order

            for _ in range(10):
                with patch.object(torch, "randperm", observer):
                    self.assertEqual(module.compute_tco_losses().tolist(), recorded[-1])
        self.assertEqual([order[0] for order in recorded], balanced_sources(117))


if __name__ == "__main__":
    unittest.main()
