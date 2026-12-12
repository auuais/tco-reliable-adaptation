"""Check synthetic camera corruption and the preregistered feature computation."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from run_tco_camera_reliability_policy_noise import perturb
from score_tco_camera_reliability_policy_noise import agreement, decision


class CameraConditions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.extr = np.repeat(np.eye(4, dtype=np.float32)[None], 5, axis=0)
        self.extr[:, :3, :3] = Rotation.random(5, random_state=rng).as_matrix()
        self.extr[:, :3, 3] = rng.normal(size=(5, 3))
        self.intr = np.repeat(np.diag([300, 350, 1]).astype(np.float32)[None], 5, axis=0)
        self.packet = dict(images=np.zeros((5, 3, 28, 28), dtype=np.float32), extrs=self.extr, intrs=self.intr)

    def test_focal_changes_only_diagonal(self):
        noisy = perturb(self.packet, {"focal_factor":1.10}, 12, 0)
        expected = self.intr.copy()
        expected[:, 0, 0] *= 1.10
        expected[:, 1, 1] *= 1.10
        np.testing.assert_array_equal(noisy["intrs"], expected)
        self.assertIs(noisy["images"], self.packet["images"])
        np.testing.assert_array_equal(noisy["extrs"], self.extr)

    def test_rotation_preserves_centers(self):
        def center(extr):
            return -(extr[:, :3,:3].transpose(0,2,1) @ extr[:, :3,3:])[...,0]
        first = perturb(self.packet, {"rotation_deg":1}, 12, 0)["extrs"]
        second = perturb(self.packet, {"rotation_deg":2}, 12, 0)["extrs"]
        np.testing.assert_allclose(center(first), center(self.extr), atol=5e-7)
        matrices = first[:, :3,:3] @ self.extr[:, :3,:3].transpose(0,2,1)
        axes = Rotation.from_matrix(matrices).as_rotvec()
        np.testing.assert_allclose(np.rad2deg(np.linalg.norm(axes,axis=1)), 1, atol=5e-6)
        np.testing.assert_allclose(second[:, :3,:3], matrices @ first[:, :3,:3], atol=3e-7)

    def test_camera_gauge_invariance(self):
        transform = Rotation.from_rotvec([0.2, 0.3, 0.4]).as_matrix()
        prediction = dict(extrinsics=self.extr.copy(), intrinsics=self.intr.copy())
        prediction["extrinsics"][:, :3, :3] = self.extr[:, :3, :3] @ transform
        features = agreement(prediction, self.packet)
        self.assertLess(features["rotation_deg"], 1e-5)
        self.assertEqual(features["absolute_log_focal"], 0)
        policy = dict(rotation_threshold_deg=1, focal_threshold_factor=1.10)
        self.assertIs(decision(features, policy), False)
        self.assertTrue(decision(dict(features, rotation_deg=1), policy))
        self.assertTrue(decision(dict(features, absolute_log_focal=np.log(1.10)), policy))


if __name__ == "__main__":
    unittest.main()
