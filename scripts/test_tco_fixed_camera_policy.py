"""CPU checks of registered gauge, renderer substitution and scalar optimizer."""
import unittest

import torch

from tco_fixed_camera_policy import FixedRig, gauge, homogeneous, visibility_observer


class FixedCameraTests(unittest.TestCase):
    def setUp(self):
        self.rig = torch.eye(4).repeat(1, 5, 1, 1)
        self.rig[0, :, 0, 3] = -torch.arange(5, dtype=torch.float32)
        self.pred = self.rig.clone()
        self.pred[..., :3, 3] /= 3
        self.K = torch.eye(3).repeat(1, 5, 1, 1)

    def test_detached_initial_gauge_and_rays(self):
        fixed = FixedRig(self.rig[..., :3, :], self.K, True)
        pred = self.pred.requires_grad_()
        fixed.initialize(pred)
        self.assertEqual(fixed.scale_report["pairs"], 10)
        self.assertEqual(float(fixed.s0), 3)
        torch.testing.assert_close(fixed.c2w @ fixed.w2c, torch.eye(4).expand_as(fixed.w2c))
        self.assertFalse(fixed.s0.requires_grad)
        self.assertFalse(fixed.c2w.requires_grad)
        with self.assertRaises(RuntimeError):
            fixed.initialize(self.pred)
        with self.assertRaises(ValueError):
            gauge(self.rig, self.rig[:, 0:1].expand_as(self.rig))

    def test_single_scaling_no_camera_gradient_and_own_adam_group(self):
        fixed = FixedRig(self.rig, self.K, True)
        fixed.initialize(self.pred)
        z = torch.nn.Parameter(torch.ones(1, 5, 2, 2))
        original_cam = torch.nn.Parameter(self.pred.clone())
        original_K = torch.nn.Parameter(self.K.clone())
        optimizer = torch.optim.Adam([z], lr=0.0003)
        fixed.attach_scale(optimizer)

        def render(depth, camera_poses, intrinsics):
            return depth.mean() + camera_poses.mean() + intrinsics.mean()

        f = fixed.renderer(render)
        loss = f(depth=z, camera_poses=original_cam, intrinsics=original_K)
        loss.backward()
        self.assertIsNone(original_cam.grad)
        self.assertIsNone(original_K.grad)
        torch.testing.assert_close(fixed.a.grad, torch.tensor(3.))
        torch.testing.assert_close(z.grad, torch.full_like(z, 3 / z.numel()))
        optimizer.step()
        zmetric = fixed.metric(z)
        torch.testing.assert_close(zmetric, z * (3 * fixed.a.exp()))
        self.assertEqual(len(fixed.trajectory), 2)
        self.assertEqual(len(fixed.scalar_gradients), 1)
        self.assertEqual(fixed.calls, 1)
        self.assertEqual(len(optimizer.param_groups), 2)
        self.assertEqual(int(optimizer.state[fixed.a]["step"]), 1)

    def test_held_scale_and_metric_readout(self):
        fixed = FixedRig(self.rig, self.K, False)
        fixed.initialize(self.pred)
        z = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.Adam([z])
        fixed.attach_scale(opt)
        fixed.metric(z).sum().backward()
        opt.step()
        self.assertEqual(float(fixed.a), 0)
        self.assertEqual(len(opt.param_groups), 1)
        self.assertEqual(len(fixed.scalar_gradients), 0)
        self.assertNotIn(fixed.a, opt.state)
        torch.testing.assert_close(homogeneous(self.rig[..., :3, :]), self.rig)

    def test_visibility_is_reported_in_native_view_order(self):
        order = torch.tensor([4, 0, 1, 3, 2])
        z = torch.ones(1, 5, 3, 2, 1)
        alpha = torch.ones(5, 3, 2, 1)
        ed = torch.ones_like(alpha)
        ed[1] *= 2
        alpha[3] *= 0.5
        rows = []
        fn = visibility_observer(lambda **_: (ed, alpha), lambda: z, lambda: order, rows)
        fn(render_mode="ED")
        self.assertEqual(rows[0][0].tolist(), [0, 1, 1, 1, 1])
        self.assertEqual(rows[0][1].tolist(), [0, 1, 1, 0.5, 1])


if __name__ == "__main__":
    unittest.main()
