"""One-pass robust fusion of PackedStorage10 depths in the supplied camera rig."""
import cv2
import numpy as np


def pinhole(rays, intrinsics):
    x, y, z = rays
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x / z * intrinsics[0, 0] + intrinsics[0, 2],
                y / z * intrinsics[1, 1] + intrinsics[1, 2])


def donor_vote(depth, donor_depth, rays, u, v, relative_rotation, relative_translation, donor_k, target_k):
    """Transport a donor depth onto the target ray and test round-trip visibility."""
    to_donor = np.einsum("ij,jhw->ihw", relative_rotation, rays) * depth + relative_translation[:, None, None]
    x, y = pinhole(to_donor, donor_k)
    inverse = 1 / donor_depth
    # A linear inverse-depth field is exact for a plane. Keep interpolation inside the raster.
    sample = cv2.remap(inverse, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    sampled_depth = np.divide(1, sample, out=np.zeros_like(sample), where=sample > 0)
    donor_ray = np.stack(((x - donor_k[0, 2]) / donor_k[0, 0],
                          (y - donor_k[1, 2]) / donor_k[1, 1], np.ones_like(x)))
    back = np.einsum("ij,jhw->ihw", relative_rotation.T,
                     donor_ray * sampled_depth - relative_translation[:, None, None])
    u_back, v_back = pinhole(back, target_k)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.log(back[2] / depth)
        forward_delta = np.log(sampled_depth / to_donor[2])
    h, w = depth.shape
    valid = ((x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1) & (to_donor[2] > 0)
             & (np.abs(forward_delta) <= np.log1p(.08)) & (np.abs(delta) <= np.log1p(.08))
             & ((u_back - u)**2 + (v_back - v)**2 <= 2**2))
    return np.where(valid, delta, np.nan)


def correction(depth, extrinsics, intrinsics):
    """Return one multiplicative factor per pixel from positive metric depth and the supplied rig."""
    depth = np.asarray(depth, dtype=np.float32)
    extrinsics = np.asarray(extrinsics, dtype=np.float32)
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    if depth.ndim != 3 or depth.shape[0] != 5 or not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("Expected five finite, positive metric depth maps")
    if extrinsics.shape not in ((5, 3, 4), (5, 4, 4)) or intrinsics.shape != (5, 3, 3):
        raise ValueError("Expected five calibrated pinhole cameras")
    if not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all():
        raise ValueError("Non-finite cameras")
    if np.any(intrinsics[:, (0, 1), (0, 1)] <= 0):
        raise ValueError("Non-positive focal length")

    cv2.setNumThreads(1)
    v, u = np.indices(depth.shape[1:], dtype=np.float32)
    factors = np.ones_like(depth)
    diagnostics = []
    rotation, translation = extrinsics[:, :3, :3], extrinsics[:, :3, 3]
    for target, (k, axial) in enumerate(zip(intrinsics, depth)):
        rays = np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)))
        votes = []
        for donor, (other_k, other_axial) in enumerate(zip(intrinsics, depth)):
            if donor == target:
                continue
            relative_rotation = rotation[donor] @ rotation[target].T
            relative_translation = translation[donor] - relative_rotation @ translation[target]
            votes.append(donor_vote(axial, other_axial, rays, u, v, relative_rotation,
                                    relative_translation, other_k, k))
        votes = np.stack(votes)
        count = np.isfinite(votes).sum(axis=0)
        valid = count >= 2
        proposal = np.where(np.isfinite(votes), votes, np.inf)
        proposal.sort(axis=0)
        low = np.take_along_axis(proposal, ((np.maximum(count, 1) - 1) // 2)[None], 0)[0]
        high = np.take_along_axis(proposal, (count // 2)[None], 0)[0]
        central = np.where(valid, (low + high) * .5, 0)
        corroborated = (np.abs(votes - central) <= np.log1p(.02)).sum(axis=0) >= 2
        accepted = valid & corroborated
        # Halfway in log-depth toward the donors, with a conservative 2% bound.
        factors[target] = np.exp(np.where(accepted, np.clip(.5 * central, -np.log1p(.02), np.log1p(.02)), 0))
        diagnostics.append(dict(donor_votes=[int(np.isfinite(vote).sum()) for vote in votes],
                                accepted_pixels=int(accepted.sum()),
                                changed_pixels=int(np.count_nonzero(factors[target] != 1))))
    return factors, diagnostics


def readout(depth, extrinsics, intrinsics, supplied_points):
    """Refine each existing supplied point along its own camera ray."""
    factor, diagnostics = correction(depth, extrinsics, intrinsics)
    w2c = np.asarray(extrinsics, dtype=np.float32)
    points = np.asarray(supplied_points, dtype=np.float32)
    if points.shape != (*factor.shape, 3) or not np.isfinite(points).all():
        raise ValueError("Expected one finite supplied point per pixel")
    center = -np.einsum("vji,vj->vi", w2c[:, :3, :3], w2c[:, :3, 3])[:, None, None, :]
    refined = points + (factor[..., None] - 1) * (points - center)
    return refined, diagnostics
