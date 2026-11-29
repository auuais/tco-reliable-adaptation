"""Estimate an axial depth scale from tracked image corners and a supplied metric rig."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def metric_tracks(x, y, k, e, i, j):
    empty = np.empty(0, dtype=float)
    if not len(x):
        return x, y, empty, empty
    p, q = k[i] @ e[i, :3], k[j] @ e[j, :3]
    homogeneous = cv2.triangulatePoints(p, q, x.T, y.T).T
    valid = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 3]) > 1e-12)
    x, y, h = x[valid], y[valid], homogeneous[valid]
    h = h / h[:, 3:4]
    a, b = h @ p.T, h @ q.T
    positive = (a[:, 2] > 1e-8) & (b[:, 2] > 1e-8)
    a, b, h, x, y = (t[positive] for t in (a, b, h, x, y))
    centers = -np.einsum("vij,vi->vj", e[:, :3, :3], e[:, :3, 3])
    u, v = h[:, :3] - centers[i], h[:, :3] - centers[j]
    cosine = (u*v).sum(axis=1) / (np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1))
    keep = (cosine <= np.cos(np.deg2rad(2))) & (np.linalg.norm(a[:, :2]/a[:, 2:] - x, axis=1) <= 1.5)
    keep &= np.linalg.norm(b[:, :2]/b[:, 2:] - y, axis=1) <= 1.5
    return x[keep], y[keep], a[keep, 2], b[keep, 2]


def track(images, intrinsics, poses):
    cv2.setNumThreads(1)
    k, e = np.asarray(intrinsics, dtype=float), np.asarray(poses, dtype=float)
    if images.shape[:2] != (5, 3) or not np.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Expected five unit-interval RGB frames")
    gray = [cv2.cvtColor(np.ascontiguousarray(np.rint(im.transpose(1, 2, 0)*255).astype(np.uint8)),
                         cv2.COLOR_RGB2GRAY) for im in images]
    corners = [cv2.goodFeaturesToTrack(im, 512, .01, 8) for im in gray]
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    h, w = gray[0].shape
    pairs = {}
    for i, j in combinations(range(5), 2):
        src = corners[i]
        if src is None:
            continue
        dst, ok, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], src, None, **lk)
        if dst is None:
            continue
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], dst, None, **lk)
        if back is None:
            continue
        x, y, returned = (v.reshape(-1, 2) for v in (src, dst, back))
        keep = ok.ravel().astype(bool) & back_ok.ravel().astype(bool) & (np.linalg.norm(x-returned, axis=1) <= .75)
        for a in (x, y):
            keep &= (a[:, 0] >= 1) & (a[:, 1] >= 1) & (a[:, 0] <= w-2) & (a[:, 1] <= h-2)
        pairs[i, j] = metric_tracks(x[keep].astype(float), y[keep].astype(float), k, e, i, j)
    return pairs


def estimate(pairs, depth, original):
    from fixed_match_validation import sample_points
    if not np.isfinite(original) or original <= 0:
        raise ValueError("The existing metric gauge is invalid")
    folds = [{}, {}]
    counts = {}
    for (i, j), (x, y, z1, z2) in pairs.items():
        if len(x) < 12:
            continue
        a, b = (sample_points(depth[v, :, :, None], t)[:, 0] for v, t in ((i, x), (j, y)))
        valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        if int(valid.sum()) < 12:
            continue
        logs = (np.log(z1[valid]/a[valid]) + np.log(z2[valid]/b[valid])) / 2
        folds[int(j-i not in (1, 4))][i, j] = float(np.median(logs))
        counts[f"{i}-{j}"] = int(valid.sum())
    out = dict(scale=float(original), original=float(original), state="insufficient_support", support=counts)
    if any(len(edges) < 2 or len({v for edge in edges for v in edge}) < 4 for edges in folds):
        return out
    start = np.log(original)
    step = np.clip(np.median(list(folds[0].values()))-start, -np.log(1.5), np.log(1.5))
    proposed = start + step
    check = np.array(list(folds[1].values()))
    before, after = (float(np.mean(np.abs(check-s))) for s in (start, proposed))
    accepted = before > after and before-after >= np.log(1.02)
    out.update(state="accepted" if accepted else "validation_veto", scale=float(np.exp(proposed)) if accepted else float(original),
               proposed=float(np.exp(proposed)), validation_before=before, validation_after=after)
    return out


def verify():
    k = np.repeat(np.array([[[150., 0, 60], [0, 150, 50], [0, 0, 1]]]), 5, axis=0)
    e = np.tile(np.eye(4), (5, 1, 1))
    e[:, 0, 3] = np.arange(5)*-.17
    pts = np.column_stack((np.linspace(.1, .6, 32), np.sin(np.arange(32))*.22, np.full(32, 3.), np.ones(32)))
    def observations():
        pix = [(pts @ (a @ b[:3]).T) for a, b in zip(k, e)]
        xy = [a[:, :2]/a[:, 2:] for a in pix]
        return {(i,j):metric_tracks(xy[i], xy[j], k, e, i, j) for i,j in combinations(range(5), 2)}
    depths = np.full((5, 101, 121), 2.)
    pairs = observations()
    decision = estimate(pairs, depths, 1.2)
    assert decision["state"] == "accepted" and np.isclose(decision["scale"], 1.5)
    assert estimate(pairs, depths, 1.5)["state"] == "validation_veto"
    assert estimate({(0,1):pairs[0,1]}, depths, 1.2)["scale"] == 1.2
    pts[:, :3] *= 2
    e[:, :3, 3] *= 2
    assert np.isclose(estimate(observations(), depths, 2.4)["scale"], 3)
    e[:, :3, 3] = 0
    assert estimate(observations(), depths, 1.2)["state"] == "insufficient_support"


@lru_cache(maxsize=1)
def load_tracks(slug, file_sha, input_sha):
    from tco_fixed_camera_archive_worker import get_model
    images, k, e = get_model(slug, file_sha, input_sha)
    start = perf_counter()
    tracks = track(images, k, e)
    return tracks, perf_counter()-start


def generate(job):
    import torch
    import run_experiment
    from utils.geometry import unproject_depth_to_world_points_torch
    from tco_final_ln_protocol import read, seal, sha
    from tco_fixed_camera_archive_worker import check, get_model, packet_signature, save_points
    from tco_one_percent_geometry import scene_scale
    check(not Path("/reference").exists() and not torch.cuda.is_available(), "Need isolated CPU generation")
    folder = Path("/points")/job["group"]
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder/"prediction.json"
    if receipt.exists():
        prior = read(receipt)
        check(prior["source"] == job["source"] and prior["input_sha256"] == job["input_sha256"], "Stale gauge output")
        return
    keys = job["slug"], job["model_file_sha256"], job["input_sha256"]
    images, k, e = get_model(*keys)
    pairs, seconds = load_tracks(*keys)
    file = Path("/sources")/(job["source"]["file_sha256"]+".npz")
    check(sha(file) == job["source"]["file_sha256"], "Incorrect archived prediction")
    with np.load(file, allow_pickle=False) as z:
        fields = dict(z)
    check(packet_signature(fields) == job["source"]["array_sha256"], "Changed prediction values")
    rig = torch.from_numpy(e).float()
    if rig.shape[-2] == 3:
        bottom = torch.zeros(len(rig), 1, 4)
        bottom[:, :, 3] = 1
        rig = torch.cat((rig, bottom), dim=1)
    ordinary, info = scene_scale(rig, torch.from_numpy(fields["extrinsics"][0]))
    check(ordinary is not None, "Ordinary metric gauge failed")
    start = perf_counter()
    fit = estimate(pairs, fields["depth"][0, :, :, :, 0], float(ordinary))
    fit_seconds = perf_counter()-start
    value = torch.from_numpy(fields["depth"]).float()*fit["scale"]
    points = unproject_depth_to_world_points_torch(value, rig[None], torch.from_numpy(k).float()[None])[0].numpy()
    hashes = {"parallax":save_points(folder/"parallax.npy", points)}
    check(points.shape == (5, *images.shape[-2:], 3), "Changed support")
    seal(receipt, dict(group=job["group"], input_sha256=job["input_sha256"], source=job["source"],
                       fit=fit, ordinary=info, tracking_seconds=seconds, fit_seconds=fit_seconds,
                       tracking_opencv=cv2.__version__, scores_input_hashes=hashes))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("test", "generate", "score"))
    stage = p.parse_args().stage
    verify()
    if stage != "test":
        from tco_final_ln_protocol import read
        from tco_fixed_camera_archive_worker import score
        for job in read("/plan.json")["jobs"]:
            (generate if stage == "generate" else score)(job)
            print(stage, job["group"], flush=True)
