"""Offline preview of a prior-type ablation on official 7-Scenes, without any adaptation.

For each recording, frozen VGGT depth (recovered exactly from its depth readout) is re-placed with:
  R_only : supplied ROTATIONS + VGGT camera centres (Sim(3)-aligned to the supplied centres)
           -> what a gyroscope-like rotation prior alone could fix
  T_only : VGGT rotations (globally aligned) + supplied camera CENTRES
           -> what a translation prior alone could fix
  RT     : supplied rotations + supplied centres (same as frozen_supplied 'suppliedK')
All variants use the supplied intrinsics and one global depth scale: the median ratio of pairwise
camera-centre distances (supplied / VGGT). That rule needs no ground truth and resists one misregistered
view better than a Sim(3) fit on centres (office/seq-07: Sim(3) 1.87, pairwise 2.78, GT-depth oracle 2.67).
Scored with the repository's pinned upstream scorer. Read-only with respect to the repository.
"""
import os
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.environ.get("TCO_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO + "/scripts")
sys.path.insert(0, HERE)
OFF_FROZEN = "E:/ResearchData/TCO/runs/tco_official_7scenes_vggt_both_v1"
OFF_PACK = REPO + "/data/official_7scenes_v1/model"


def project_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def build(seq):
    from gate_analysis_2026_12_09 import dlt_camera
    P = np.load(f"{OFF_PACK}/{seq}.npz"); Z = np.load(f"{OFF_FROZEN}/{seq}.npz")
    pts = Z["depth_pred_pts"]; V, H, W, _ = pts.shape
    cams = [dlt_camera(pts[i]) for i in range(V)]
    Rp = [c[1] for c in cams]; tp = [c[2] for c in cams]
    Cp = np.array([-Rp[i].T @ tp[i] for i in range(V)])
    Rg = P["extrs"][:, :, :3].astype(np.float64); tg = P["extrs"][:, :, 3].astype(np.float64)
    Cg = np.array([-Rg[i].T @ tg[i] for i in range(V)])
    # Sim(3) from VGGT world to supplied world using camera centres
    A0 = Cp - Cp.mean(0); B0 = Cg - Cg.mean(0)
    U, S, Vt = np.linalg.svd(B0.T @ A0)
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rs = U @ D @ Vt
    import itertools
    s = float(np.median([np.linalg.norm(Cg[i] - Cg[j]) / np.linalg.norm(Cp[i] - Cp[j])
                         for i, j in itertools.combinations(range(V), 2)]))
    Cp_al = (s * (Cp - Cp.mean(0)) @ Rs.T) + Cg.mean(0)
    # world-to-camera rotations of VGGT expressed in the supplied world: R_cam<-gtworld = Rp Rs^T
    Rp_al_sim = [Rp[i] @ Rs.T for i in range(V)]
    # rotation-averaged alignment (robust alternative for T_only)
    Ralign = project_so3(sum(Rg[i].T @ Rp[i] for i in range(V)))  # gtworld<-vggtworld ... approx
    Rp_al_avg = [Rp[i] @ Ralign.T for i in range(V)]
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    pix = np.stack([u, v, np.ones_like(u)], -1)
    outs = {k: np.zeros_like(pts) for k in ("R_only", "T_only_simalign", "T_only_rotavg", "RT")}
    for i in range(V):
        z = (pts[i].reshape(-1, 3).astype(np.float64) @ Rp[i].T + tp[i])[:, 2].reshape(H, W) * s
        Xc = (pix @ np.linalg.inv(P["intrs"][i].astype(np.float64)).T) * z[..., None]
        for key, R, C in (("R_only", Rg[i], Cp_al[i]), ("T_only_simalign", Rp_al_sim[i], Cg[i]),
                          ("T_only_rotavg", Rp_al_avg[i], Cg[i]), ("RT", Rg[i], Cg[i])):
            outs[key][i] = (Xc @ R + C).astype(np.float32)  # X_w = R^T X_c + C
    return outs


def task(seq):
    import score_tco_official_7scenes as S
    program = S.upstream_program()
    gt = np.load(f"{S.DATA_ROOT}/{seq}.npz")
    frames = gt["ind"].tolist()
    res = {}
    for name, p in build(seq).items():
        m, _ = S.score(p, gt["pointclouds"], gt["valid_mask"], frames, program)
        res[name] = {"Acc-mean": m["Acc-mean"], "Comp-mean": m["Comp-mean"]}
    print("done", seq, flush=True)
    return seq, res


if __name__ == "__main__":
    summ = json.load(open(REPO + "/results/tco_official_7scenes_a40_v1/frozen_vggt/summary.json"))
    seqs = list(summ["per_recording"])
    with ProcessPoolExecutor(max_workers=3) as ex:
        out = dict(ex.map(task, seqs))
    rows = [dict(seq=s, frozen=summ["per_recording"][s]["predicted_depth_and_camera"],
                 tco40=summ["per_recording"][s]["TCO40"], **out[s]) for s in seqs]
    json.dump(rows, open(HERE + "/rotation_vs_translation_rows.json", "w"), indent=1)
    mm = lambda x: 1000 * x if x < 5 else x
    keys = ("frozen", "R_only", "T_only_simalign", "T_only_rotavg", "RT", "tco40")
    print("seq                " + " ".join(f"{k:>16s}" for k in keys) + "   (accuracy mm)")
    for r in rows:
        print(f"{r['seq']:18s} " + " ".join(f"{mm(r[k]['Acc-mean']):16.2f}" for k in keys))
    for metric in ("Acc-mean", "Comp-mean"):
        print(f"MEAN {metric:9s} " + " ".join(f"{k}={np.mean([mm(r[k][metric]) for r in rows]):.2f}" for k in keys))
