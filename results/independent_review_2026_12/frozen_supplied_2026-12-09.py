"""Missing control on official 7-Scenes: frozen VGGT depth placed with the SUPPLIED cameras (no adaptation).

Read-only with respect to the repository. Imports the repository's pinned upstream scorer.
1) Sanity: re-score frozen depth+predicted-camera readout; must reproduce the published summary.
2) Control A: frozen per-view depth (recovered exactly by DLT) * one global scale (Umeyama on camera
   centres vs supplied centres), unprojected with SUPPLIED intrinsics and placed with SUPPLIED poses.
3) Control B: same, but unprojected with VGGT's own predicted intrinsics.
"""
import os
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.environ.get("TCO_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, REPO + "/scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OFF_FROZEN = "E:/ResearchData/TCO/runs/tco_official_7scenes_vggt_both_v1"
OFF_PACK = REPO + "/data/official_7scenes_v1/model"


def build(seq):
    from gate_analysis_2026_12_09 import dlt_camera
    P = np.load(f"{OFF_PACK}/{seq}.npz"); Z = np.load(f"{OFF_FROZEN}/{seq}.npz")
    pts = Z["depth_pred_pts"]; V, H, W, _ = pts.shape
    cams = [dlt_camera(pts[i]) for i in range(V)]
    Cp = np.array([-c[1].T @ c[2] for c in cams])
    Rg = P["extrs"][:, :, :3].astype(np.float64); tg = P["extrs"][:, :, 3].astype(np.float64)
    Cg = np.array([-Rg[i].T @ tg[i] for i in range(V)])
    A0 = Cp - Cp.mean(0); B0 = Cg - Cg.mean(0)
    U, S, Vt = np.linalg.svd(B0.T @ A0)
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    scale = (S * np.diag(D)).sum() / (A0 ** 2).sum()
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    pix = np.stack([u, v, np.ones_like(u)], -1)
    outA = np.zeros_like(pts); outB = np.zeros_like(pts)
    for i in range(V):
        K, R, t, _ = cams[i]
        z = (pts[i].reshape(-1, 3).astype(np.float64) @ R.T + t)[:, 2].reshape(H, W) * scale
        for out, Kuse in ((outA, P["intrs"][i].astype(np.float64)), (outB, K)):
            ray = pix @ np.linalg.inv(Kuse).T
            Xc = ray * z[..., None]
            Xw = (Xc - tg[i]) @ Rg[i]  # R^T (Xc - t)
            out[i] = Xw.astype(np.float32)
    return pts, outA, outB


def task(seq):
    import score_tco_official_7scenes as S
    program = S.upstream_program()
    gt = np.load(f"{S.DATA_ROOT}/{seq}.npz")
    frames = gt["ind"].tolist()
    pts, A, B = build(seq)
    res = {}
    for name, p in (("frozen_depth_pred_cam", pts), ("frozen_depth_supplied_cam_suppliedK", A),
                    ("frozen_depth_supplied_cam_predK", B)):
        m, _ = S.score(p, gt["pointclouds"], gt["valid_mask"], frames, program)
        res[name] = {"Acc-mean": m["Acc-mean"], "Comp-mean": m["Comp-mean"]}
    print("done", seq, flush=True)
    return seq, res


if __name__ == "__main__":
    summ = json.load(open(REPO + "/results/tco_official_7scenes_a40_v1/frozen_vggt/summary.json"))
    seqs = list(summ["per_recording"])
    with ProcessPoolExecutor(max_workers=3) as ex:
        out = dict(ex.map(task, seqs))
    rows = []
    for s in seqs:
        pr = summ["per_recording"][s]
        rows.append(dict(seq=s, pub_frozen=pr["predicted_depth_and_camera"], tco40=pr["TCO40"], **out[s]))
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen_supplied_rows.json"), "w"), indent=1)
    mm = lambda x: 1000 * x if x < 5 else x
    print("seq | published frozen acc | re-scored frozen acc | frozen+supplied(K_sup) acc/comp | frozen+supplied(K_pred) acc/comp | TCO40 acc/comp  (mm)")
    for r in rows:
        print(f"{r['seq']:18s} {mm(r['pub_frozen']['Acc-mean']):7.2f} {mm(r['frozen_depth_pred_cam']['Acc-mean']):7.2f} | "
              f"{mm(r['frozen_depth_supplied_cam_suppliedK']['Acc-mean']):7.2f}/{mm(r['frozen_depth_supplied_cam_suppliedK']['Comp-mean']):7.2f} | "
              f"{mm(r['frozen_depth_supplied_cam_predK']['Acc-mean']):7.2f}/{mm(r['frozen_depth_supplied_cam_predK']['Comp-mean']):7.2f} | "
              f"{mm(r['tco40']['Acc-mean']):7.2f}/{mm(r['tco40']['Comp-mean']):7.2f}")
    for key in ("pub_frozen", "frozen_depth_pred_cam", "frozen_depth_supplied_cam_suppliedK", "frozen_depth_supplied_cam_predK", "tco40"):
        a = np.mean([mm(r[key]["Acc-mean"]) for r in rows]); c = np.mean([mm(r[key]["Comp-mean"]) for r in rows])
        print(f"MEAN {key:38s} acc {a:7.2f}  comp {c:7.2f}")
