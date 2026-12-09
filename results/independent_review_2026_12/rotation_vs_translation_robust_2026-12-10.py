"""Fair, outlier-resistant versions of the two partial-prior arms of rotation_vs_translation_2026-12-09.py.

The first run aligned VGGT's poses to the supplied frame with non-robust fits (a Kabsch fit on all camera centres, or a
chordal mean of all rotations). In the Office failures one view is ~60-90 deg and 1-1.8 m off, so those fits tilt every
view. Each arm here uses only the kind of prior it is meant to test, plus a robust estimator:

  R_only_rotgauge : supplied ROTATIONS; VGGT camera-centre layout carried into the supplied frame by a robust ROTATION
                    gauge (single-view gauge with the lowest median per-view error, refined by a chordal mean over views
                    within 10 deg). Uses no supplied translation except a global scale/offset, which the evaluator's
                    Sim(3) removes anyway. -> what a gyroscope-like prior alone gives by substitution.
  T_only_robust   : supplied CENTRES; VGGT rotations carried into the supplied frame by a robust CENTRE gauge (Kabsch on
                    centres; for V>=4 the best of all-views and leave-one-out fits by median residual). Uses no supplied
                    rotation. -> what a GPS/odometry-like position prior alone gives by substitution.

Same depth recovery, intrinsics (supplied), pairwise-median scale and pinned upstream scorer as the first run.
Read-only with respect to the repository.
"""
import os
import itertools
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


def kabsch(A, B):  # rotation R with B ~ A @ R.T (rows centred)
    return project_so3(B.T @ A)


def robust_rot_gauge(Rp, Rg):
    from gate_analysis_2026_12_09 import rot_angle  # degrees
    V = len(Rp); best = None
    for k in range(V):
        Qk = Rg[k].T @ Rp[k]                         # VGGT world -> supplied world, from view k alone
        e = np.array([rot_angle(Rp[i] @ Qk.T @ Rg[i].T) for i in range(V)])
        if best is None or np.median(e) < np.median(best[1]):
            best = (Qk, e)
    inl = [i for i in range(V) if best[1][i] < 10.0] or [int(np.argmin(best[1]))]
    return project_so3(sum(Rg[i].T @ Rp[i] for i in inl)), inl


def robust_centre_gauge(Cp, Cg, s):
    V = len(Cp)
    subsets = [list(range(V))] + ([[i for i in range(V) if i != w] for w in range(V)] if V >= 4 else [])
    best = None
    for sub in subsets:
        A = s * Cp[sub]; B = Cg[sub]
        R = kabsch(A - A.mean(0), B - B.mean(0))
        al = (s * Cp - A.mean(0)) @ R.T + B.mean(0)
        score = float(np.median(np.linalg.norm(al - Cg, axis=1)))
        if best is None or score < best[0]:
            best = (score, R, sub)
    return best[1], best[2]


def build(seq):
    from gate_analysis_2026_12_09 import dlt_camera
    P = np.load(f"{OFF_PACK}/{seq}.npz"); Z = np.load(f"{OFF_FROZEN}/{seq}.npz")
    pts = Z["depth_pred_pts"]; V, H, W, _ = pts.shape
    cams = [dlt_camera(pts[i]) for i in range(V)]
    Rp = [c[1] for c in cams]; tp = [c[2] for c in cams]
    Cp = np.array([-Rp[i].T @ tp[i] for i in range(V)])
    Rg = P["extrs"][:, :, :3].astype(np.float64); tg = P["extrs"][:, :, 3].astype(np.float64)
    Cg = np.array([-Rg[i].T @ tg[i] for i in range(V)])
    s = float(np.median([np.linalg.norm(Cg[i] - Cg[j]) / np.linalg.norm(Cp[i] - Cp[j])
                         for i, j in itertools.combinations(range(V), 2)]))
    Q, rot_inliers = robust_rot_gauge(Rp, Rg)
    Cp_rot = s * (Cp - Cp.mean(0)) @ Q.T + Cg.mean(0)   # VGGT centre layout in the supplied frame, rotation gauge
    Rc, centre_subset = robust_centre_gauge(Cp, Cg, s)
    Rp_cen = [Rp[i] @ Rc.T for i in range(V)]            # VGGT rotations in the supplied frame, centre gauge
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    pix = np.stack([u, v, np.ones_like(u)], -1)
    outs = {k: np.zeros_like(pts) for k in ("R_only_rotgauge", "T_only_robust")}
    for i in range(V):
        z = (pts[i].reshape(-1, 3).astype(np.float64) @ Rp[i].T + tp[i])[:, 2].reshape(H, W) * s
        Xc = (pix @ np.linalg.inv(P["intrs"][i].astype(np.float64)).T) * z[..., None]
        for key, R, C in (("R_only_rotgauge", Rg[i], Cp_rot[i]), ("T_only_robust", Rp_cen[i], Cg[i])):
            outs[key][i] = (Xc @ R + C).astype(np.float32)  # X_w = R^T X_c + C
    meta = dict(scale=s, rot_inliers=rot_inliers, centre_subset=centre_subset)
    return outs, meta


def task(seq):
    import score_tco_official_7scenes as S
    program = S.upstream_program()
    gt = np.load(f"{S.DATA_ROOT}/{seq}.npz")
    frames = gt["ind"].tolist()
    outs, meta = build(seq)
    res = {"meta": meta}
    for name, p in outs.items():
        m, _ = S.score(p, gt["pointclouds"], gt["valid_mask"], frames, program)
        res[name] = {"Acc-mean": m["Acc-mean"], "Comp-mean": m["Comp-mean"]}
    print("done", seq, flush=True)
    return seq, res


if __name__ == "__main__":
    summ = json.load(open(REPO + "/results/tco_official_7scenes_a40_v1/frozen_vggt/summary.json"))
    seqs = list(summ["per_recording"])
    with ProcessPoolExecutor(max_workers=3) as ex:
        out = dict(ex.map(task, seqs))
    json.dump([dict(seq=s, **out[s]) for s in seqs], open(HERE + "/rotation_vs_translation_robust_rows.json", "w"), indent=1)
    for s in seqs:
        r = out[s]
        print(f"{s:18s} R_only_rotgauge {1000 * r['R_only_rotgauge']['Acc-mean']:7.1f} / {1000 * r['R_only_rotgauge']['Comp-mean']:7.1f}"
              f"   T_only_robust {1000 * r['T_only_robust']['Acc-mean']:7.1f} / {1000 * r['T_only_robust']['Comp-mean']:7.1f}"
              f"   rot inliers {r['meta']['rot_inliers']} centre subset {r['meta']['centre_subset']}")
