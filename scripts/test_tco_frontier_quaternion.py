"""CPU numerical qualification for the selected-row TCO quaternion converter."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import torch

from tco_frontier_quaternion import matrix_to_quaternion


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party/TCO/utils/geometry.py"
POLICY = ROOT / "manifests/tco_frontier_quaternion_policy_v1.json"
DTYPES = (torch.float64, torch.float32, torch.float16, torch.bfloat16)
SEED = 221129


def pinned_reference():
    # Accept either checkout's newline convention, but require the exact source.
    data = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    windows_hash = hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()
    expected = json.loads(POLICY.read_text(encoding="utf-8"))["upstream"]["geometry_sha256"]
    if windows_hash != expected:
        raise ValueError(f"Pinned TCO reference differs: {windows_hash} versus {expected}")
    spec = importlib.util.spec_from_file_location("pinned_frontier_tco_geometry", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def marked_tie(dtype, rounded):
    # At this diagonal the W and X roots both round to 1.25, even when X has
    # a strictly greater radicand. Distinct off-diagonals distinguish the rows.
    eps = torch.finfo(dtype).eps
    return torch.tensor([
        [0.5625, 0.125, -0.25], [0.5, -2 * eps if rounded else 0, -0.75],
        [0.25, 0.625, 0.75 * eps if rounded else 0],
    ], dtype=dtype)


def matrices(dtype, reference):
    generator = torch.Generator().manual_seed(SEED)
    raw = torch.randn(2, 3, 7, 3, 3, dtype=torch.float64, generator=generator)
    quats = torch.randn(2, 3, 7, 4, dtype=torch.float64, generator=generator)
    rotations = reference.quat_to_mat(quats)
    basis = torch.eye(4, dtype=dtype)
    boundaries = reference.quat_to_mat(torch.tensor([
        [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
        [1, -1, 0, 0], [0, 1, -1, 0], [-1, 0, 1, 0], [1, -1, 1, -1],
        [1e-5, -8e-5, 3e-5, 1], [1, 0, 0, 1e-5], [1, 0, 0, -1e-5],
        [-1, 0.75, 0.125, 0.0625],
    ], dtype=torch.float64))
    yield "proper", rotations.to(dtype)
    yield "nonorthogonal", (rotations + 0.002 * raw).to(dtype)
    yield "arbitrary", raw.to(dtype)
    yield "noncontiguous", raw.to(dtype).transpose(-1, -2)
    yield "rotation_boundaries", boundaries.to(dtype)
    yield "imperfect_or_singular", torch.stack((
        torch.zeros(3, 3, dtype=dtype), torch.ones(3, 3, dtype=dtype),
        -torch.eye(3, dtype=dtype), torch.diag(torch.tensor([-5, 5, -5], dtype=dtype)),
        torch.tensor([[1, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=dtype),
    ))
    yield "ties", torch.stack((marked_tie(dtype, False), marked_tie(dtype, True)))
    for idx, quaternion in enumerate(basis):
        yield f"single_axis_{idx}", reference.quat_to_mat(quaternion)
    yield "empty", torch.empty(2, 0, 3, 3, dtype=dtype)


def renderer_order(xyzw, order):
    return xyzw if order == "xyzw" else xyzw[..., [3, 0, 1, 2]]


def error_statistics(actual, expected):
    diff = actual.detach().double() - expected.detach().double()
    if diff.numel() == 0:
        return 0.0, 0.0
    norm = torch.linalg.vector_norm(expected.detach().double()).item()
    distance = torch.linalg.vector_norm(diff).item()
    relative = distance / norm if norm else (0.0 if distance == 0.0 else float("inf"))
    return diff.abs().max().item(), relative


def cpu_qualification():
    reference = pinned_reference()
    result = {}
    for dtype in DTYPES:
        row = dict(matrix_count=0, forward_checks=0, signed_vjp_checks=0,
                   signed_vjp_elements=0, changed_vjp_elements=0,
                   changed_forward_zero_sign=0, changed_vjp_zero_sign=0,
                   opposite_nonzero_vjp_signs=0, changed_vjp_zero_mask=0,
                   max_forward_absolute=0.0, max_forward_relative_l2=0.0,
                   max_vjp_absolute=0.0, max_vjp_relative_l2=0.0)
        generator = torch.Generator().manual_seed(SEED + 1)
        for name, matrices_in in matrices(dtype, reference):
            if name == "noncontiguous":
                assert not matrices_in.is_contiguous()
            row["matrix_count"] += matrices_in.numel() // 9
            a = matrices_in.detach().requires_grad_()
            b = matrices_in.detach().requires_grad_()
            y_ref = reference.mat_to_quat(a)
            y_ours = matrix_to_quaternion(b)
            with torch.no_grad():
                inference_ref = reference.mat_to_quat(a)
                inference_ours = matrix_to_quaternion(b)
            signed = torch.randn(y_ref.shape, generator=generator, dtype=torch.float64).to(dtype)
            mixed = torch.tensor([-0.5, 0.75, -0.875, 1.0], dtype=dtype).expand(y_ref.shape)
            for order in ("xyzw", "wxyz"):
                y = renderer_order(y_ours, order)
                ref = renderer_order(y_ref, order)
                exact_primal = ((y, ref),
                                (renderer_order(inference_ours, order), renderer_order(inference_ref, order)))
                for actual, expected in exact_primal:
                    absolute, relative = error_statistics(actual, expected)
                    row["max_forward_absolute"] = max(row["max_forward_absolute"], absolute)
                    row["max_forward_relative_l2"] = max(row["max_forward_relative_l2"], relative)
                    if not torch.isfinite(actual).all() or not torch.equal(actual, expected):
                        raise AssertionError(f"Forward parity failed for {dtype}/{name}/{order}")
                    row["changed_forward_zero_sign"] += (
                        (actual == 0) & (expected == 0) & (actual.signbit() != expected.signbit())
                    ).sum().item()
                    row["forward_checks"] += 1
                for cotangent in (signed, mixed):
                    grad = torch.autograd.grad(y, b, cotangent, retain_graph=True)[0]
                    target = torch.autograd.grad(ref, a, cotangent, retain_graph=True)[0]
                    if not torch.isfinite(grad).all() or not torch.isfinite(target).all():
                        raise AssertionError(f"Nonfinite signed VJP for {dtype}/{name}/{order}")
                    absolute, relative = error_statistics(grad, target)
                    row["max_vjp_absolute"] = max(row["max_vjp_absolute"], absolute)
                    row["max_vjp_relative_l2"] = max(row["max_vjp_relative_l2"], relative)
                    row["signed_vjp_checks"] += 1
                    row["signed_vjp_elements"] += target.numel()
                    row["changed_vjp_elements"] += (grad != target).sum().item()
                    row["changed_vjp_zero_mask"] += ((grad == 0) != (target == 0)).sum().item()
                    row["changed_vjp_zero_sign"] += (
                        (grad == 0) & (target == 0) & (grad.signbit() != target.signbit())
                    ).sum().item()
                    row["opposite_nonzero_vjp_signs"] += ((grad.sign() * target.sign()) < 0).sum().item()
        result[str(dtype)] = row
    return result


class QuaternionTests(unittest.TestCase):
    def test_pinned_reference_forward_and_signed_vjp(self):
        for dtype, measured in cpu_qualification().items():
            with self.subTest(dtype=dtype):
                self.assertEqual(measured["max_forward_absolute"], 0.0)
                tol = 1e-2 if dtype in ("torch.float16", "torch.bfloat16") else 1e-5
                self.assertLessEqual(measured["max_vjp_relative_l2"], tol)
                self.assertEqual(measured["opposite_nonzero_vjp_signs"], 0)
                self.assertEqual(measured["changed_vjp_zero_mask"], 0)

    def test_first_rounded_root_owns_tie(self):
        for dtype in DTYPES:
            for rounded in (False, True):
                m = marked_tie(dtype, rounded)
                a, b, c = m.diagonal().unbind()
                rad = torch.stack((1 + a + b + c, 1 + a - b - c, 1 - a + b - c, 1 - a - b + c))
                roots = rad.clamp_min(0).sqrt()
                self.assertEqual(int(rad.argmax()), 1 if rounded else 0)
                self.assertEqual(int(roots.argmax()), 0)
                self.assertEqual(roots[0], roots[1])
                numerator = torch.stack((m[2, 1] - m[1, 2], m[0, 2] - m[2, 0],
                                         m[1, 0] - m[0, 1], roots[0].square()))
                self.assertTrue(torch.equal(matrix_to_quaternion(m), numerator / (2 * roots[0])))

    def test_known_quaternions_and_renderer_order(self):
        reference = pinned_reference()
        for idx, expected in enumerate(torch.eye(4, dtype=torch.float64)):
            rotation = reference.quat_to_mat(expected)
            ours = matrix_to_quaternion(rotation)
            self.assertTrue(torch.equal(ours, expected))
            self.assertEqual(int(renderer_order(ours, "wxyz").argmax()), (idx + 1) % 4)
        input_xyzw = torch.tensor([0.75, -0.25, 0.5, -0.25], dtype=torch.float64)
        expected = -input_xyzw / torch.linalg.vector_norm(input_xyzw)
        torch.testing.assert_close(matrix_to_quaternion(reference.quat_to_mat(input_xyzw)), expected)

    def test_invalid_shape(self):
        for shape in ((), (3,), (3, 2), (2, 3, 3, 4)):
            with self.assertRaises(ValueError):
                matrix_to_quaternion(torch.empty(shape))

    def test_bfloat16_cpu_autocast_with_double_default(self):
        reference = pinned_reference()
        original_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            for dtype in (torch.float32, torch.bfloat16):
                x = marked_tie(dtype, True).requires_grad_()
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    usual, selected = reference.mat_to_quat(x), matrix_to_quaternion(x)
                self.assertEqual(usual.dtype, selected.dtype)
                self.assertTrue(torch.equal(usual, selected))
                signed = torch.tensor([0.25, -0.875, 0.5, -1], dtype=usual.dtype)
                expected = torch.autograd.grad(usual, x, signed)[0]
                actual = torch.autograd.grad(selected, x, signed)[0]
                self.assertTrue(torch.equal(expected, actual))
        finally:
            torch.set_default_dtype(original_default)

    def test_avoids_saving_dense_candidates_for_backward(self):
        def saved_shapes(function):
            shapes = []

            def record(tensor):
                shapes.append(tuple(tensor.shape))
                return tensor

            x = torch.eye(3).repeat(11, 1, 1).requires_grad_()
            with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
                y = function(x)
                torch.autograd.grad(y, x, torch.ones_like(y))
            return shapes

        self.assertIn((11, 4, 4), saved_shapes(pinned_reference().mat_to_quat))
        self.assertNotIn((11, 4, 4), saved_shapes(matrix_to_quaternion))


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:] == ["--report"]:
        registered = json.loads(POLICY.read_text(encoding="utf-8"))["upstream"]
        data = dict(pytorch_version=torch.__version__, device="cpu", torch_threads=torch.get_num_threads(),
                    upstream_revision=registered["git_revision"],
                    upstream_checked_crlf_sha256=registered["geometry_sha256"],
                    seed=SEED, forward_orders=["XYZW", "WXYZ"], by_dtype=cpu_qualification())
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        unittest.main()
