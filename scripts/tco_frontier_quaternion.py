"""Select the upstream TCO quaternion branch before constructing its numerator."""
import torch


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3, 3) rotations to TCO's scalar-last, standardized XYZW."""
    if matrix.ndim < 2 or matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")
    row0, row1, row2 = matrix.unbind(-2)
    m00, m01, m02 = row0.unbind(-1)
    m10, m11, m12 = row1.unbind(-1)
    m20, m21, m22 = row2.unbind(-1)
    radicands = torch.stack((
        1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22,
    ), dim=-1)
    positive = radicands > 0
    # Both arguments to where are evaluated. Give sqrt a safe input so its
    # backward never encounters inf * 0 at a zero or discarded radicand.
    roots = torch.where(positive, torch.where(positive, radicands, 1.0).sqrt(), 0.0)
    # TCO compares the rounded square roots; raw radicands can break a tie differently.
    index = roots.argmax(dim=-1, keepdim=True)
    root = roots.gather(-1, index).squeeze(-1)
    branch = index.squeeze(-1)

    # In W,X,Y,Z branch order, the four numerators share the same pattern
    # [root², a, b, c] permuted by lane XOR branch. Each off-diagonal pair
    # contributes a difference when one of its two incident branches wins.
    a = m21 + torch.where(branch < 2, -m12, m12)
    b = m02 + torch.where((branch == 0) | (branch == 2), -m20, m20)
    c = m10 + torch.where((branch == 0) | (branch == 3), -m01, m01)
    components = torch.stack((root.square(), a, b, c), dim=-1)
    lanes = torch.arange(4, device=matrix.device)
    numerator = components.gather(-1, lanes.bitwise_xor(index))

    # Preserve the upstream floor and maximum's tie derivative. Divide in WXYZ
    # order so the signed VJP's reduction over the common denominator also uses
    # the upstream lane order before the final conversion to XYZW.
    floor = torch.full((), 0.1, dtype=torch.get_default_dtype(), device=matrix.device).to(root.dtype)
    wxyz = numerator / (2.0 * torch.maximum(root, floor)).unsqueeze(-1)
    xyzw = wxyz.roll(-1, dims=-1)
    return torch.where(xyzw[..., 3:] < 0, -xyzw, xyzw)
