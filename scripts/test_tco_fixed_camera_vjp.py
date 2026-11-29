"""CPU-only verification of the signed renderer capture/replay bridge."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from tco_fixed_camera_vjp import RendererVjp


class SignedRendererTests(unittest.TestCase):
    def test_real_loss_and_replay_produce_the_same_local_parameter_updates(self):
        case = dict(room="synthetic", frames=list(range(5)), steps=2, seed=7, input_sha256="array",
                    input_file_sha256="packet", arm="Fixed10", profile="engineering")
        with TemporaryDirectory() as root:
            capture_dir = Path(root)/"capture"
            capture_dir.mkdir()
            capture = RendererVjp(dict(case, gradient_fixture_mode="capture"))
            results = []
            for task in ("capture", "replay"):
                directory = capture_dir
                fixture = capture
                if task == "replay":
                    directory = Path(root)/"replay"
                    directory.mkdir()
                    fixture = RendererVjp(dict(case, gradient_fixture_mode=task),
                                          capture_dir/"renderer_signed_gradients.npz")
                weights = torch.nn.Parameter(torch.tensor([0.7, -0.2, 0.1]))
                a = torch.nn.Parameter(torch.tensor(0.))
                opt = torch.optim.Adam([weights, a], lr=0.01)
                scalar_gradients, states = [], []
                for step in (1, 2):
                    opt.zero_grad(set_to_none=True)
                    depth = weights.square() + 2.0
                    confidence = weights.exp() + 1.0
                    raw = fixture.observe(step, dict(depth=depth, depth_conf=confidence), a)
                    with torch.set_grad_enabled(task == "capture"):
                        loss = ((depth * a.exp() - 2.25).square() * confidence).mean()
                    if task == "replay":
                        real_value = loss.clone()
                        loss = fixture.surrogate(step, loss, raw)
                        self.assertTrue(torch.equal(real_value, loss))
                    loss.backward()
                    scalar_gradients.append(a.grad.detach().clone())
                    states.append(weights.grad.detach().clone())
                    opt.step()
                receipt = fixture.finish(directory, scalar_gradients)
                results.append((weights.detach().clone(), a.detach().clone(), states, receipt))
            left, right = results
            self.assertEqual(left[-1], right[-1])
            for x,y in zip([left[0],left[1],*left[2]], [right[0],right[1],*right[2]]):
                self.assertTrue(torch.equal(x, y))
            with np.load(capture_dir/"renderer_signed_gradients.npz",allow_pickle=False) as captured:
                self.assertEqual(captured["grad/1/a"].shape, ())
                self.assertTrue((captured["grad/1/depth"] < 0).any())
            with self.assertRaises(ValueError):
                RendererVjp(dict(case, seed=777, gradient_fixture_mode="replay"), capture_dir/"renderer_signed_gradients.npz")


if __name__ == "__main__":
    unittest.main()
