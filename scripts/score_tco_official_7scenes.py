"""Replay the pinned authors' VGGT evaluator on released sparse 7-Scenes."""

import argparse
import hashlib
import importlib.util
import json
import os
import os.path as osp
from pathlib import Path
import tempfile
import textwrap
import time
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import open3d as o3d
import scipy


REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO / "third_party" / "TCO"
REVISION = "65387333877723cf99086f7f29089379dd50c59a"
EVAL_PATH = UPSTREAM / "evaluation/mv_recon/eval_vggt.py"
UTIL_PATH = UPSTREAM / "evaluation/mv_recon/utils.py"
FRAME_MAP = UPSTREAM / "datasets/seq-id-maps/7scenes_mv-recon_seq-id-map-kf200.json"
DATA_ROOT = REPO / "data/official_7scenes_v1/gt"
CASE_ROOT = REPO / "reports/tco_official_7scenes_v1/cases"
RESULTS = REPO / "results/tco_official_7scenes_v1"
METRICS = {
    "Acc-mean": "acc",
    "Acc-med": "acc_med",
    "Comp-mean": "comp",
    "Comp-med": "comp_med",
    "NC1-mean": "nc1",
    "NC1-med": "nc1_med",
    "NC2-mean": "nc2",
    "NC2-med": "nc2_med",
}


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def source(path, expected_blob):
    # Git's Windows working tree may use CRLF for tracked text files.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if git_blob(data) != expected_blob:
        raise ValueError(f"File differs from pinned TCO source: {path}")
    return data.decode()


def upstream_program(*, retain_ply=False):
    evaluator = source(EVAL_PATH, "74de94e3167ba2e4e14b5635eaadbf80a389c5d0")
    metric_source = source(UTIL_PATH, "35454f007b793bed4620ea9564a57b87d9c463af")
    metrics = {}
    exec(compile(metric_source, str(UTIL_PATH), "exec"), metrics)
    start = evaluator.index("            # 5. coarse align")
    end = evaluator.index("            logger.info(", start)
    lines = textwrap.dedent(evaluator[start:end]).splitlines()
    # RGB is only used for PLY artifacts, and PointToPoint ICP uses positions.
    if not retain_ply:
        lines = [
            line for line in lines
            if not line.startswith(("pcd.colors = ", "pcd_gt.colors = ", "o3d.io.write_point_cloud("))
        ]
    context = {
        "o3d": o3d,
        "np": np,
        "osp": osp,
        "hydra_cfg": SimpleNamespace(use_robust_umeyama=False),
        "dataset_name": "7scenes-sparse",
        **{name: metrics[name] for name in ("umeyama", "robust_umeyama", "accuracy", "completion")},
    }
    return compile("\n".join(lines), str(EVAL_PATH), "exec"), context


def score(pred_pts, gt_pts, valid_mask, frames, program, **ply_context):
    shape = (len(frames), 392, 518)
    if pred_pts.shape != (*shape, 3) or gt_pts.shape != pred_pts.shape:
        raise ValueError(f"Unexpected point-map shapes: {pred_pts.shape}, {gt_pts.shape}")
    if valid_mask.shape != shape or valid_mask.dtype != np.bool_ or not valid_mask.any():
        raise ValueError("Invalid upstream 7-Scenes support raster")
    if not np.isfinite(pred_pts[valid_mask]).all() or not np.isfinite(gt_pts[valid_mask]).all():
        raise ValueError("Nonfinite point(s) on official support")
    code, context = program
    values = {
        **context, **ply_context, "pred_pts": pred_pts, "gt_pts": gt_pts, "valid_mask": valid_mask
    }
    exec(code, values)
    result = {name: float(values[key]) for name, key in METRICS.items()}
    result["NC-mean"] = (result["NC1-mean"] + result["NC2-mean"]) / 2
    result["NC-med"] = (result["NC1-med"] + result["NC2-med"]) / 2
    return result, {
        "gt_support_count": int(valid_mask.sum()),
        "gt_support_per_view": valid_mask.sum(axis=(1, 2)).tolist(),
        "umeyama_scale": float(values["c"]),
        "umeyama_rotation": values["R"].tolist(),
        "umeyama_translation": values["t"].ravel().tolist(),
        "icp_transform": values["transformation"].tolist(),
        "icp_fitness": float(values["reg_p2p"].fitness),
        "icp_inlier_rmse_m": float(values["reg_p2p"].inlier_rmse),
    }


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verify_parity(seq_name, arm_id, pred_pts, gt_pts, valid_mask, frames, image_file, offline_metrics):
    with np.load(image_file, allow_pickle=False) as model:
        images = model["images"]
    colors = images.transpose(0, 2, 3, 1)[valid_mask].reshape(-1, 3)
    with tempfile.TemporaryDirectory() as temp:
        literal, _ = score(
            pred_pts, gt_pts, valid_mask, frames, upstream_program(retain_ply=True),
            colors=colors, output_root=temp, seq_name=seq_name.replace("/", "-"),
        )
        files = {p.name: p.stat().st_size for p in Path(temp).glob("*.ply")}
        if len(files) != 2 or min(files.values()) <= 0:
            raise RuntimeError("The literal authors' evaluator did not write both PLY files")
    deltas = {key: abs(value - offline_metrics[key]) for key, value in literal.items()}
    return {
        "sequence": seq_name,
        "arm": arm_id,
        "literal_ply_sizes_bytes": files,
        "literal_metrics": literal,
        "offline_metrics": offline_metrics,
        "absolute_differences": deltas,
        "max_absolute_difference": max(deltas.values()),
        "open3d": o3d.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def run_available(program, frame_map, args, attempt_id, results):
    horizon = args.horizon or (10, 40)
    for steps in horizon:
        for seq_name, frames in frame_map.items():
            if args.sequence and seq_name != args.sequence:
                continue
            for method in ("TCO", "PackedStorage"):
                if args.arm and method != args.arm:
                    continue
                arm_id = f"{method}{steps}"
                attempt = args.cases / str(steps) / seq_name / arm_id / attempt_id
                prediction = attempt / "prediction.npz"
                complete_path = attempt / "complete.json"
                terminal_path = attempt / "terminal.json"
                gt = args.gt / f"{seq_name}.npz"
                row = results / "scores" / str(steps) / seq_name / f"{arm_id}.json"
                if row.exists() or not (terminal_path.is_file() and gt.is_file()):
                    continue
                terminal = json.loads(terminal_path.read_text(encoding="utf-8"))
                if terminal["status"] != "completed" or not terminal["stopped"]:
                    continue
                complete = json.loads(complete_path.read_text(encoding="utf-8"))
                complete_sha = file_sha256(complete_path)
                pred_sha = file_sha256(prediction)
                if (complete_sha != terminal["complete_sha256"]
                        or pred_sha != complete["predictions_sha256"]
                        or complete["sequence"] != seq_name or complete["frames"] != frames
                        or complete["arm"] != arm_id or complete["steps"] != steps):
                    raise ValueError(f"Prediction identity or integrity mismatch: {attempt}")
                started = time.perf_counter()
                with np.load(prediction, allow_pickle=False) as pred_data:
                    pred_pts = pred_data["pred_pts"]
                    if "ind" in pred_data and pred_data["ind"].tolist() != frames:
                        raise ValueError(f"Prediction has noncanonical frame order: {prediction}")
                with np.load(gt, allow_pickle=False) as data:
                    if data["ind"].tolist() != frames:
                        raise ValueError(f"Ground truth has noncanonical frame order: {gt}")
                    gt_pts, valid_mask = data["pointclouds"], data["valid_mask"]
                metrics, registration = score(pred_pts, gt_pts, valid_mask, frames, program)
                scoring_seconds = time.perf_counter() - started
                parity_path = args.results / "evaluator_parity.json"
                if args.verify_parity and not parity_path.exists():
                    parity = verify_parity(
                        seq_name, arm_id, pred_pts, gt_pts, valid_mask, frames,
                        args.model / f"{seq_name}.npz", metrics,
                    )
                    parity["attempt"] = attempt_id
                    parity["prediction_sha256"] = pred_sha
                    write_json(parity_path, parity)
                write_json(row, {
                    "sequence": seq_name,
                    "frame_ids": frames,
                    "steps": steps,
                    "arm": arm_id,
                    "attempt": attempt_id,
                    "metrics": metrics,
                    "registration": registration,
                    "prediction_sha256": pred_sha,
                    "completion_receipt_sha256": complete_sha,
                    "ground_truth_sha256": file_sha256(gt),
                    "upstream_revision": REVISION,
                    "distance_unit": "m",
                    "numpy": np.__version__,
                    "scipy": scipy.__version__,
                    "open3d": o3d.__version__,
                    "omp_num_threads": os.environ["OMP_NUM_THREADS"],
                    "scoring_seconds": scoring_seconds,
                })
                print(f"{steps:2} {seq_name:20} {arm_id:16} {metrics}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CASE_ROOT)
    parser.add_argument("--gt", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=Path, default=DATA_ROOT.parent / "model")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--horizon", type=int, choices=(10, 40), action="append")
    parser.add_argument("--arm", choices=("TCO", "PackedStorage"))
    parser.add_argument("--sequence")
    parser.add_argument("--attempt", choices=("attempt01", "attempt02"), action="append")
    parser.add_argument("--verify-parity", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=0)
    args = parser.parse_args()
    if os.name == "nt" and args.poll_seconds:
        from ctypes import windll, wintypes
        kernel32 = windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x4000):
            raise OSError("Could not set the Windows scoring process to below-normal priority")
    program = upstream_program()
    frame_map = json.loads(source(FRAME_MAP, "96d67ff42975ede49091af6cc32c990554e48582"))
    if args.sequence and args.sequence not in frame_map:
        parser.error(f"Unknown sequence: {args.sequence}")
    if args.poll_seconds < 0:
        parser.error("--poll-seconds cannot be negative")
    while True:
        for attempt_id in args.attempt or ("attempt01", "attempt02"):
            # Keep retry score publication physically separate from all first-pass rows.
            results = args.results if attempt_id == "attempt01" else args.results / "retry"
            run_available(program, frame_map, args, attempt_id, results)
        if not args.poll_seconds:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
