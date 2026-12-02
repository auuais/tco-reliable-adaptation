"""Check diagnostic roster, scoped RNG replay and paired readout inputs."""
from contextlib import nullcontext
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from run_tco_packed_shared_trajectory_model import average_score_job, replay, replay_rng
from run_tco_shared_trajectory_diagnostic import jobs_for


def next_random_values():
    return torch.rand(1).item(), np.random.rand(), random.random()


class SharedTrajectory(unittest.TestCase):
    def test_four_diagnostics_from_seed_seven_primary_controls(self):
        primary = dict(jobs=[dict(seed=seed, repeat=repeat, method=method, slug=f"site{site}",
                                  id="primary", arm="PackedStorage10")
                             for site in range(4) for seed in (7, 77) for repeat in (1, 2)
                             for method in ("control", "average")])
        jobs = jobs_for(primary)
        self.assertEqual(len(jobs), 4)
        self.assertEqual({job["seed"] for job in jobs}, {7})
        for job in jobs:
            self.assertEqual(job["diagnostic_readout"], "last_update")
            avg = average_score_job(job)
            self.assertEqual(avg, dict(job, id=job["id"] + "_average", diagnostic_readout="effective_mean"))

    def test_rng_reset_for_each_readout_and_restoration_afterward(self):
        fork = torch.random.fork_rng
        with patch.object(torch.random, "fork_rng", side_effect=lambda devices: fork(devices=[])), \
                patch.object(torch.cuda, "set_rng_state") as cuda_state:
            saved = (torch.get_rng_state(), "saved CUDA state", random.getstate(), np.random.get_state())
            expected = next_random_values()
            after = torch.get_rng_state()
            for _ in range(2):
                with replay_rng(saved, 0):
                    self.assertEqual(next_random_values(), expected)
                self.assertTrue(torch.equal(torch.get_rng_state(), after))
            self.assertEqual(cuda_state.call_count, 2)
            self.assertEqual(cuda_state.call_args.args, ("saved CUDA state", 0))

    def test_replay_preserves_decoder_arguments_and_uses_own_gauge(self):
        tokens = torch.ones(1, 5, 4)
        images = torch.ones(1, 5, 3, 2, 3)
        ext = torch.ones(1, 5, 4, 4)
        intr = torch.ones(1, 5, 3, 3)
        depth = torch.ones(1, 5, 2, 3, 1)
        tape = []

        def aggregate(*args, **kwargs):
            tape.append((args, kwargs))
            return [tokens], 4

        def depth_head(taps, images=None, patch_start_idx=None):
            self.assertIs(images, original_images)
            self.assertIs(taps[-1], tokens)
            self.assertEqual(patch_start_idx, 4)
            return depth, depth[..., 0]

        original_images = images
        model = SimpleNamespace(training=False, camera_head=lambda taps: taps, depth_head=depth_head)
        stock = SimpleNamespace(pose_encoding_to_extri_intri=lambda *_, **__: (ext, intr),
                                extrinsics_to_se3=lambda x: x, homogeneous=lambda x: x,
                                gauge=lambda supplied, predicted: (predicted.mean() * 3, {"scale": 3.0}),
                                export=lambda x: x.numpy(),
                                cloud=lambda z, e, i: z[0].expand(-1, -1, -1, 3).numpy())
        kwargs = dict(register_token_override=None, use_checkpoint=False)
        boundary = (tokens, 1, 5, 2, 3), kwargs, aggregate, images, None, tokens._version
        packet = dict(extrs=ext[0].numpy(), intrs=intr[0].numpy(), initial_scale=2)
        with patch("run_tco_packed_shared_trajectory_model.replay_rng", return_value=nullcontext()), \
                patch.object(torch, "autocast", return_value=nullcontext()):
            prediction, readouts, report = replay(boundary, packet, model, stock)
        self.assertIs(tape[0][0][0], tokens)
        self.assertEqual(tape[0][1], kwargs)
        self.assertEqual(report, {"scale": 3.0})
        np.testing.assert_array_equal(readouts["canonical_native"], prediction["canonical"])
        np.testing.assert_array_equal(readouts["canonical_supplied"], prediction["canonical"] * 3)
        np.testing.assert_array_equal(readouts["canonical_shared_s0"], prediction["canonical"] * 2)


if __name__ == "__main__":
    unittest.main()
