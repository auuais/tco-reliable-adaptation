"""No-adaptation substitution baseline on the 120 SIX120 windows (six datasets), scored like the A40 benchmark.

For each window: recover frozen VGGT's per-view cameras exactly from its depth readout (DLT), take its camera-frame
depth, and re-place it with the supplied cameras (intrinsics, rotations, centres) and one global depth scale:
  sub_pairwise  : median ratio of pairwise camera-centre distances (supplied / VGGT)   [ground-truth free]
  sub_centrefit : Umeyama Sim(3) scale fitted on camera centres                         [ground-truth free]
  sub_oracle    : median ratio of reference depth to VGGT depth                         [diagnostic bound only]
Scoring mirrors scripts/run_experiment.py::evaluate (upstream Umeyama -> rigid ICP 0.1 m -> nearest neighbour) with
the pinned upstream metric source. Colours are omitted: they do not enter the metrics. The published frozen depth
readout is re-scored on every window as a parity check. Read-only with respect to the repository.

Usage: python six120_substitution_2026-12-10.py [--parity-only] [--workers N]
"""
import argparse
import collections
import gzip
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.environ.get("TCO_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO + "/scripts")
sys.path.insert(0, HERE)
PREP = "E:/ResearchData/TCO/preparation/tco_six120_v1"
A40 = "E:/ResearchData/TCO/runs/tco_six120_a40_v1"
DSDIR = {"argoverse2": "argoverse2", "arkitscenes": "arkitscenes_v2/packets/arkitscenes", "kitti": "kitti",
         "scenenn": "scenenn", "sun3d": "sun3d", "tum_rgbd": "tum_rgbd"}
_U = None


def upstream_metrics():
    global _U
    if _U is None:
        import score_tco_official_7scenes as S
        src = S.source(S.UTIL_PATH, "35454f007b793bed4620ea9564a57b87d9c463af")
        _U = {}
        exec(compile(src, str(S.UTIL_PATH), "exec"), _U)
    return _U


def evaluate(pred, gt, mask):
    import open3d as o3d
    U = upstream_metrics()
    pred = pred.astype(np.float32)
    if not np.isfinite(pred[mask]).all():
        raise ValueError("non-finite prediction on support")
    scale, rotation, translation = U["umeyama"](pred[mask].T, gt[mask].T)
    aligned = scale * np.einsum("nhwj,ij->nhwi", pred, rotation) + translation.T
    pc_pred, pc_gt = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
    pc_pred.points = o3d.utility.Vector3dVector(aligned[mask].reshape(-1, 3))
    pc_gt.points = o3d.utility.Vector3dVector(gt[mask].reshape(-1, 3))
    icp = o3d.pipelines.registration.registration_icp(
        pc_pred, pc_gt, 0.1, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPoint())
    pc_pred.transform(icp.transformation)
    pc_pred.estimate_normals()
    pc_gt.estimate_normals()
    ng, npd = np.asarray(pc_gt.normals), np.asarray(pc_pred.normals)
    acc = U["accuracy"](pc_gt.points, pc_pred.points, ng, npd)[0]
    comp = U["completion"](pc_gt.points, pc_pred.points, ng, npd)[0]
    return {"accuracy_mm": 1000.0 * float(acc), "completeness_mm": 1000.0 * float(comp)}


def published():
    d = json.load(gzip.open(REPO + "/results/tco_six120_a40_v1/evidence.json.gz", "rt"))
    sched = {s["job_id"]: s for s in d["schedule"]}
    S = collections.defaultdict(dict)
    for a in d["attempts"]:
        s = sched.get(a["id"])
        if s and a.get("score", {}).get("status") == "scored" and s["cohort"] == "primary":
            S[s["slug"]][(s["arm"], s["lr"])] = a["score"]["geometry"]
    return d["windows"], S


def build(slug, ds):
    from gate_analysis_2026_12_09 import dlt_camera
    P = np.load(f"{PREP}/{DSDIR[ds]}/model/{slug}.npz")
    R = np.load(f"{PREP}/{DSDIR[ds]}/reference/{slug}.npz")
    Z = np.load(f"{A40}/jobs/{slug}--FrozenVGGT--none--primary/01/prediction.npz")
    pts, gt, mask = Z["depth"], R["pointclouds"], R["valid_mask"]
    V, H, W, _ = pts.shape
    cams = [dlt_camera(pts[i]) for i in range(V)]
    Rp = [c[1] for c in cams]; tp = [c[2] for c in cams]
    Cp = np.array([-Rp[i].T @ tp[i] for i in range(V)])
    Rg = P["extrs"][:, :, :3].astype(np.float64); tg = P["extrs"][:, :, 3].astype(np.float64)
    Cg = np.array([-Rg[i].T @ tg[i] for i in range(V)])
    dp = np.array([np.linalg.norm(Cp[i] - Cp[j]) for i, j in itertools.combinations(range(V), 2)])
    dg = np.array([np.linalg.norm(Cg[i] - Cg[j]) for i, j in itertools.combinations(range(V), 2)])
    ok = dp > 1e-9
    s_pair = float(np.median(dg[ok] / dp[ok])) if ok.any() else float("nan")
    A0 = Cp - Cp.mean(0); B0 = Cg - Cg.mean(0)
    U_, S_, Vt = np.linalg.svd(B0.T @ A0); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U_ @ Vt))
    s_sim = float((S_ * np.diag(D)).sum() / max((A0 ** 2).sum(), 1e-18))
    z = [(pts[i].reshape(-1, 3).astype(np.float64) @ Rp[i].T + tp[i])[:, 2].reshape(H, W) for i in range(V)]
    ratios = []
    for i in range(V):
        zg = (gt[i][mask[i]].astype(np.float64) @ Rg[i].T + tg[i])[:, 2]
        zi = z[i][mask[i]]
        keep = (zg > 0) & (zi > 0)
        ratios.append(zg[keep] / zi[keep])
    ratios = np.concatenate(ratios)
    s_or = float(np.median(ratios)) if ratios.size else float("nan")
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    pix = np.stack([u, v, np.ones_like(u)], -1)
    rays = [pix @ np.linalg.inv(P["intrs"][i].astype(np.float64)).T for i in range(V)]
    outs = {}
    for name, s in (("sub_pairwise", s_pair), ("sub_centrefit", s_sim), ("sub_oracle", s_or)):
        if not (np.isfinite(s) and s > 0):
            continue
        out = np.zeros_like(pts)
        for i in range(V):
            out[i] = ((rays[i] * (z[i] * s)[..., None]) @ Rg[i] + Cg[i]).astype(np.float32)  # X_w = R^T X_c + C
        outs[name] = out
    meta = dict(V=V, raster=[H, W], spread_m=float(np.linalg.norm(B0, axis=1).mean()),
                scale_pairwise=s_pair, scale_centrefit=s_sim, scale_oracle=s_or,
                oracle_positive_fraction=float(ratios.size / max(int(mask.sum()), 1)),
                dlt_rep_px_max=float(max(c[3] for c in cams)))
    return pts, gt, mask, outs, meta


def task(args):
    slug, ds = args
    t0 = time.time()
    try:
        pts, gt, mask, outs, meta = build(slug, ds)
        res = {"frozen_rescore": evaluate(pts, gt, mask)}
        for name, p in outs.items():
            res[name] = evaluate(p, gt, mask)
        res["meta"] = meta
        res["status"] = "ok"
    except Exception as exc:  # keep going; report per-window failures
        res = {"status": f"error: {type(exc).__name__}: {exc}"}
    res["seconds"] = time.time() - t0
    print("done", ds, slug, res["status"], f"{res['seconds']:.0f}s", flush=True)
    return slug, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity-only", action="store_true", help="one window per dataset")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    windows, pub = published()
    items = sorted((slug, w["dataset"]) for slug, w in windows.items())
    if args.parity_only:
        seen, pick = set(), []
        for slug, ds in items:
            if ds not in seen:
                seen.add(ds); pick.append((slug, ds))
        items = pick
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        out = dict(ex.map(task, items))
    rows = []
    for slug, ds in items:
        g = pub[slug]
        row = dict(slug=slug, dataset=ds, **out[slug])
        row["frozen_published"] = {k: g[("FrozenVGGT", None)]["depth"][k] for k in ("accuracy_mm", "completeness_mm")}
        for arm in ("TCO10", "TCO40", "PackedStorage10", "PackedStorage40"):
            for lr in (0.0003, 0.001):
                if (arm, lr) in g:
                    row[f"{arm}_lr{lr:g}"] = {k: g[(arm, lr)]["native"][k] for k in ("accuracy_mm", "completeness_mm")}
        rows.append(row)
    name = "six120_substitution_parity.json" if args.parity_only else "six120_substitution_rows.json"
    json.dump(rows, open(os.path.join(HERE, name), "w"), indent=1)
    deltas = [max(abs(r["frozen_rescore"][k] - r["frozen_published"][k]) for k in ("accuracy_mm", "completeness_mm"))
              for r in rows if r["status"] == "ok"]
    print(f"parity: {len(deltas)} windows, max |re-score - published| = {max(deltas):.4f} mm, "
          f"median {np.median(deltas):.4f} mm; errors: {sum(r['status'] != 'ok' for r in rows)}")


if __name__ == "__main__":
    main()
