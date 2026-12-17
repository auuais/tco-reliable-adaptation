"""Extract sealed-input and frozen-output features without opening scoring artifacts."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tco_coordinate_pose import relative_pose_fp64, stable_pose_energy
from tco_one_percent_geometry import scene_scale

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/TCO"))
from utils.geometry import invert_se3, to_homogeneous

STUDIES = (
    ("fresh", "tco_precision_fresh_sites_v1", 6),
    ("independent", "tco_precision_independent_scans_v1", 12),
)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_sha(path, expected):
    digest = sha(path)
    if digest != expected:
        raise ValueError(f"Fingerprint mismatch: {path}")
    return digest


def frozen_model(folder, slug):
    complete = []
    for attempt in sorted((folder / f"{slug}_frozen").glob("attempt_[0-9][0-9][0-9]")):
        terminal_path = attempt / "terminal.json"
        if terminal_path.is_file():
            terminal = read_json(terminal_path)
            if terminal["status"] == "completed":
                complete.append((attempt / "model", terminal))
    if len(complete) != 1:
        raise ValueError(f"Expected exactly one completed frozen job for {slug}")
    (model, terminal), = complete
    receipt_sha256 = verified_sha(model / "complete.json", terminal["receipt_sha256"])
    receipt = read_json(model / "complete.json")
    expected = dict(slug=slug, id=f"{slug}_frozen", role="frozen", method="FrozenVGGT",
                    steps=0, completed_adam_updates=0, dataset="arkitscenes")
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError(f"Unexpected frozen receipt for {slug}")
    return model, receipt, receipt_sha256


def pose_features(supplied, predicted):
    # The zero-update export lacks the quaternion encoding. Replay at a common C2W
    # matrix leaf, keeping those frozen matrix values fixed in both branches.
    candidate = invert_se3(predicted).requires_grad_()
    target = relative_pose_fp64(supplied)
    stable_observed = {}
    stable_rotation, _ = stable_pose_energy(candidate, target, stable_observed.update)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        world_c2w = invert_se3(supplied)
        stock_target = invert_se3(world_c2w[:, :1]) @ world_c2w
        product = candidate[..., :3, :3].mT @ stock_target[..., :3, :3]
        # Match the historical CUDA audit's BF16 product and FP32 trace.
        trace = product.diagonal(dim1=-2, dim2=-1).sum(-1, dtype=torch.float32)
        stock_rotation = ((trace - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7).acos().mean()

    # Project the ambient derivatives onto physical rotation directions. Each
    # column of R has derivative e_j × R[:, k] under a left C2W perturbation.
    rotation = candidate.detach()[0, 1:, :3, :3].double()
    axes = torch.eye(3, dtype=torch.float64)
    tangents = torch.linalg.cross(axes[:, None, None, :], rotation.mT[None, ...]).mT
    gradients = {}
    for name, loss in (("stable", stable_rotation), ("stock", stock_rotation)):
        ambient = torch.autograd.grad(loss, candidate)[0][0, 1:, :3, :3].double()
        gradients[name] = (ambient.unsqueeze(0) * tangents).sum(dim=(-2, -1))
    stock, stable = gradients["stock"], gradients["stable"]
    valid = bool(torch.isfinite(stock).all() and torch.isfinite(stable).all())
    stable_norm = stable.norm().item() if valid else None
    stock_norm = stock.norm().item() if valid else None
    relative = (stock - stable).norm().item() / max(stable_norm, 1e-12) if valid else None

    residual = candidate.detach()[0, 1:, :3, :3].double().mT @ target[0, 1:, :3, :3]
    cos = ((residual.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    t_stock = stock_target.double()[0, :, :3, 3]
    t_stable = target[0, :, :3, 3]
    norm_stock = t_stock.norm(dim=-1).mean() + 1e-8
    norm_stable = t_stable.norm(dim=-1).mean() + 1e-8
    stock_cos = (trace[0, 1:] - 1) / 2
    stable_cos = (stable_observed["trace"][0, 1:] - 1) / 2
    return dict(rotation_tangent_relative_l2=relative, rotation_tangent_valid=valid,
                stock_rotation_tangent_norm=stock_norm, stable_rotation_tangent_norm=stable_norm,
                stock_clamped_rotation_nonanchor_views=int((stock_cos.abs() > 1 - 1e-7).sum()),
                stable_clamped_rotation_nonanchor_views=int((stable_cos.abs() > 1 - 1e-7).sum()),
                median_rotation_residual_deg=torch.quantile(cos.acos().rad2deg(), 0.5).item(),
                normalized_translation_target_rms=(t_stock / norm_stock - t_stable / norm_stable)
                .square().mean().sqrt().item())


def depth_features(supplied, predicted, depth):
    scale, record = scene_scale(supplied[0], predicted[0])
    if scale is None:
        raise ValueError("The baseline gauge is undefined")
    centres = torch.linalg.inv(supplied[0].double())[..., :3, 3]
    depth_m = depth[np.isfinite(depth) & (depth > 0)] * float(scale)
    if not depth_m.size:
        raise ValueError("No valid positive frozen depth")
    return dict(supplied_baseline_over_depth=torch.quantile(torch.pdist(centres), 0.5).item()
                / float(np.median(depth_m)), frozen_scale=float(scale), gauge_valid_pairs=record["pairs"])


def sanity_fixture():
    supplied = torch.eye(4).repeat(1, 5, 1, 1)
    rows = {}
    for degrees in (0, 1, 15):
        angle = torch.tensor(degrees, dtype=torch.float32).deg2rad()
        predicted = supplied.clone()
        predicted[0, 1:, 0, 0] = predicted[0, 1:, 1, 1] = angle.cos()
        predicted[0, 1:, 0, 1] = -angle.sin()
        predicted[0, 1:, 1, 0] = angle.sin()
        rows[str(degrees)] = pose_features(supplied, predicted)
    primary = "rotation_tangent_relative_l2"
    if not (rows["0"][primary] == 0 and rows["1"][primary] == 1 and rows["15"][primary] < 0.1):
        raise ValueError(f"Unexpected identity/small-angle/large-angle fixture: {rows}")
    return rows


def extract(data_root, study, cohort, window):
    group, video = window["site_group"], window["video"]
    slug = f"arkit__{group}__{video}"
    packet_path = data_root / "preparation" / study / "model" / f"{slug}.npz"
    folder = data_root / "runs" / study / "fits"
    model, receipt, receipt_digest = frozen_model(folder, slug)
    packet_digest = verified_sha(packet_path, receipt["input_file_sha256"])
    prediction_path = model / "prediction.npz"
    prediction_digest = verified_sha(prediction_path, receipt["predictions_sha256"])
    with np.load(packet_path, allow_pickle=False) as packet, np.load(prediction_path, allow_pickle=False) as frozen:
        supplied = to_homogeneous(torch.from_numpy(packet["extrs"]).float().unsqueeze(0))
        predicted = torch.from_numpy(frozen["extrinsics"]).float()
        depth = frozen["depth"]
    predicted = predicted.reshape(1, 5, 4, 4)
    if supplied.shape != predicted.shape or not all(torch.isfinite(a).all() for a in (supplied, predicted)):
        raise ValueError(f"Invalid five-view camera tensors for {slug}")
    return dict(cohort=cohort, slug=slug, site_id=f"arkitscenes_{group}", site_rank=window["site_rank"],
                input_file_sha256=packet_digest, frozen_receipt_sha256=receipt_digest,
                frozen_prediction_sha256=prediction_digest,
                **pose_features(supplied, predicted), **depth_features(supplied, predicted, depth))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("Run this extraction with GPU devices hidden")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    fixture = sanity_fixture()
    rows, rosters = [], {}
    for cohort, study, count in STUDIES:
        roster = ROOT / "manifests" / f"{study}_sites.json"
        rosters[cohort] = sha(roster)
        windows = sorted(read_json(roster)["arkitscenes"]["windows"], key=lambda row: row["site_rank"])
        if [row["site_rank"] for row in windows] != list(range(1, count + 1)):
            raise ValueError(f"Incomplete registered ARKit roster: {study}")
        rows.extend(extract(args.data_root, study, cohort, window) for window in windows)
    if len({row["site_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate registered site")
    output = dict(schema_version=1, torch=torch.__version__, numpy=np.__version__,
                  roster_sha256=rosters, extractor_sha256=sha(Path(__file__)),
                  z_axis_w2c_disagreement_fixture_deg=fixture, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
