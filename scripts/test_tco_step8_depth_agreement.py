"""CPU fixtures for the native camera convention and fail-closed rule."""

import unittest

import numpy as np

from tco_step8_depth_agreement import evaluate_step8


def plane():
    height, width = 144, 192
    ext = np.repeat(np.eye(4)[None], 5, axis=0)
    intr = np.repeat(np.array([[[170, 0, 94], [0, 175, 70], [0, 0, 1]]]), 5, axis=0)
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    depth = []
    for i, angle in enumerate(np.linspace(-0.09, 0.09, 5)):
        s, c = np.sin(angle), np.cos(angle)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        center = np.array([0.16 * (i - 2), 0, 0.02 * i])
        ext[i, :3, :3] = rotation
        ext[i, :3, 3] = -rotation @ center
        world_rays = pixels @ np.linalg.inv(intr[i]).T @ rotation
        depth.append((3 - center[2]) / world_rays[..., 2])
    return np.array(depth), ext, intr


class DepthAgreementTests(unittest.TestCase):
    def test_translated_rotated_plane_and_gauge(self):
        depth, ext, intr = plane()
        base = evaluate_step8(depth[None, ..., None], ext[None], intr[None])
        self.assertTrue(base['stop_at_8'])
        self.assertLess(base['score'], 1e-6)
        ext[:, :3, 3] *= 3.2
        scaled = evaluate_step8(3.2 * depth, ext[:, :3], intr)
        self.assertAlmostEqual(base['score'], scaled['score'], places=12)

    def test_view_scale_disagreement(self):
        depth, ext, intr = plane()
        depth[2] *= 1.12
        result = evaluate_step8(depth, ext, intr)
        self.assertFalse(result['stop_at_8'])
        self.assertEqual(result['reason'], 'depth_disagreement')
        self.assertGreater(result['score'], 0.09)

    def test_disconnected_and_zero_baseline(self):
        depth, ext, intr = plane()
        ext[4, 0, 3] += 100
        self.assertEqual(evaluate_step8(depth, ext, intr)['reason'], 'insufficient_connected_overlap')
        ext = np.repeat(ext[:1], 5, axis=0)
        self.assertEqual(evaluate_step8(depth, ext, intr)['supported_pairs'], 0)

    def test_invalid_inputs(self):
        depth, ext, intr = plane()
        depth[2] = np.nan
        self.assertEqual(evaluate_step8(depth, ext, intr)['reason'], 'invalid_readout')
        depth, ext, intr = plane()
        ext[0, 2, 2] = -1
        self.assertEqual(evaluate_step8(depth, ext, intr)['reason'], 'invalid_readout')


if __name__ == '__main__':
    unittest.main()
