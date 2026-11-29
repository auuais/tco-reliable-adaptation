"""Test supplied and frozen camera geometry on the same RGB descriptor matches."""
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from audit_tco_frontier_scale_choice import INVENTORY, frozen_pose
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_descriptor_gauge import original, track
from tco_frontier_stage1_gpu import PACKETS, PUBLIC


def sampson_pixels(xy, uv, poses, intrinsics, i, j):
    rotations, offsets = poses[:, :3, :3], poses[:, :3, 3]
    relative = rotations[j] @ rotations[i].T
    tx, ty, tz = offsets[j] - relative @ offsets[i]
    skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
    fundamental = np.linalg.solve(intrinsics[j].T, skew @ relative) @ np.linalg.inv(intrinsics[i])
    x = np.column_stack((xy, np.ones(len(xy))))
    y = np.column_stack((uv, np.ones(len(uv))))
    lines_y, lines_x = x @ fundamental.T, y @ fundamental
    denominator = np.sqrt((lines_y[:, :2]**2 + lines_x[:, :2]**2).sum(axis=1))
    if np.any(denominator < 1e-14):
        raise ValueError("Degenerate epipolar line")
    return np.abs((lines_y * y).sum(axis=1)) / denominator


def summarize(errors):
    if not len(errors):
        return None
    return dict(median_px=float(np.median(errors)), p90_px=float(np.percentile(errors, 90)),
                within_1px_pct=100*float(np.mean(errors <= 1)))


def scene(room, inventory):
    path = PACKETS / "model" / (room["slug"] + ".npz")
    if sha(path) != room["model_file_sha256"]:
        raise ValueError("The five input images differ from the registered model packet")
    frozen, digests, rows = frozen_pose(room["room"], inventory["rows"])
    if any(r["input_sha256"] != room["input_sha256"] or r["frames"] != room["frames"] for r in rows):
        raise ValueError("Frozen model and supplied cameras came from different frames")
    frozen_k = []
    for digest in digests:
        with np.load(PACKETS.parent / "sources" / (digest + ".npz"), allow_pickle=False) as arrays:
            frozen_k.append(arrays["intrinsics"][0])
    if any(not np.array_equal(k, frozen_k[0]) for k in frozen_k):
        raise ValueError("Frozen intrinsics disagree across seeds")
    with np.load(path, allow_pickle=False) as packet:
        supplied, camera_k = packet["extrs"], packet["intrs"]
        # The existing SIFT matcher normally passes its descriptor matches to triangulation.
        # Capture them before triangulation so neither camera can select its own correspondences.
        with patch.object(original, "metric_tracks", lambda x, y, *_: (x, y)):
            matches = track(packet["images"], camera_k, supplied)
    pooled = {name: [] for name in ("supplied", "frozen", "shuffled_supplied")}
    pairs = []
    for i, j in combinations(range(5), 2):
        xy, uv = matches.get((i,j), (np.empty((0,2)), np.empty((0,2))))
        count = len(xy)
        row = dict(frames=[room["frames"][i], room["frames"][j]], matches=count)
        if count >= 12:
            order = np.random.default_rng(20261130 + 5*i + j).permutation(count)
            x, y = xy[order], uv[order]
            errors = dict(supplied=sampson_pixels(x,y,supplied,camera_k,i,j),
                          frozen=sampson_pixels(x,y,frozen,frozen_k[0],i,j),
                          shuffled_supplied=sampson_pixels(x,np.roll(y,1,axis=0),supplied,camera_k,i,j))
            for name, values in errors.items():
                row[name] = summarize(values)
                pooled[name].append(values)
        pairs.append(row)
    supported = [p for p in pairs if p["matches"] >= 12]
    return dict(room=room["room"], raster=room["raster"], model_file_sha256=sha(path),
                frozen_source_hashes=digests, pairs=pairs, supported_pairs=len(supported),
                total_matches=sum(p["matches"] for p in pairs), analyzed_matches=sum(p["matches"] for p in supported),
                pooled={k:summarize(np.concatenate(v)) if v else None for k,v in pooled.items()},
                median_of_pair_medians_px={k:float(np.median([p[k]["median_px"] for p in supported]))
                                           if supported else None for k in pooled})


def main():
    inventory = read(INVENTORY)
    roster = ROOT / "manifests/tco_frontier_40step_jobs.json"
    selected = {j["room"]: j for j in read(roster)["jobs"]}
    rooms = []
    for r in inventory["rooms"]:
        if r["room"] in selected:
            j = selected[r["room"]]
            if j["input_file_sha256"] != r["model_file_sha256"] or j["frames"] != r["frames"]:
                raise ValueError("Historical camera audit and forty-step roster use different inputs")
            rooms.append(scene(r, inventory))
    if {r["room"] for r in rooms} != set(selected):
        raise ValueError("Incomplete registered room inventory")
    result = dict(analysis="Post-hoc two-view consistency on the five exposed RGB inputs per room.",
                  matching="1400 SIFT features/view, mutual descriptor ratio <0.8 in both directions, inside image bounds. No depth, camera geometry, learned prediction, or RANSAC used to select matches.",
                  metric="Absolute first-order Sampson residual in pixels at the model raster. All 10 image pairs shown. Pool matches only for pairs with at least 12 raw matches; report equal-pair median as well. Shuffled control permutes target pixels with no fixed points.",
                  interpretation="A low residual supports the joint relative-pose/intrinsic constraint on these image regions. Absolute scale, motion along epipolar lines, lens accuracy in isolation and areas without matches are untested.",
                  inventory_sha256=sha(INVENTORY), roster_sha256=sha(roster), audit_sha256=sha(Path(__file__)),
                  descriptor_source_sha256=sha(Path(__file__).with_name("tco_frontier_descriptor_gauge.py")),
                  opencv=cv2.__version__, rooms=rooms)
    seal(PUBLIC/"camera_prior_audit/rgb_feature_consistency.json", result)
    for r in rooms:
        print(r["room"], r["supported_pairs"], r["analyzed_matches"], r["median_of_pair_medians_px"])


if __name__ == "__main__":
    main()
