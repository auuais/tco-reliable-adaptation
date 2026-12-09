"""Per-view rotation and centre errors of frozen VGGT on official 7-Scenes, robust gauges, no scoring."""
import os
import sys, json, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_analysis_2026_12_09 import dlt_camera, rot_angle   # rot_angle returns DEGREES
REPO = os.environ.get("TCO_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
OFF_FROZEN = "E:/ResearchData/TCO/runs/tco_official_7scenes_vggt_both_v1"
OFF_PACK = REPO + "/data/official_7scenes_v1/model"
summ = json.load(open(REPO + "/results/tco_official_7scenes_a40_v1/frozen_vggt/summary.json"))
def kabsch(A, B):  # rotation R with B ~ R A (rows), A,B centred
    U, _, Vt = np.linalg.svd(B.T @ A); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); return U @ D @ Vt
out = {}
for seq in summ["per_recording"]:
    P = np.load(f"{OFF_PACK}/{seq}.npz"); Z = np.load(f"{OFF_FROZEN}/{seq}.npz")
    pts = Z["depth_pred_pts"]; V = pts.shape[0]
    cams = [dlt_camera(pts[i]) for i in range(V)]
    Rp = [c[1] for c in cams]; tp = [c[2] for c in cams]
    Cp = np.array([-Rp[i].T @ tp[i] for i in range(V)])
    Rg = P["extrs"][:, :, :3].astype(np.float64); tg = P["extrs"][:, :, 3].astype(np.float64)
    Cg = np.array([-Rg[i].T @ tg[i] for i in range(V)])
    # robust rotation gauge: the single-view gauge that minimises the median per-view error
    best = None
    for k in range(V):
        Qk = Rg[k].T @ Rp[k]
        e = [rot_angle(Rp[i] @ Qk.T @ Rg[i].T) for i in range(V)]
        if best is None or np.median(e) < np.median(best[1]): best = (Qk, e)
    rerr = np.array(best[1])
    s = float(np.median([np.linalg.norm(Cg[i]-Cg[j]) / np.linalg.norm(Cp[i]-Cp[j]) for i, j in itertools.combinations(range(V), 2)]))
    w = int(np.argmax(rerr))
    keep = [i for i in range(V) if i != w]
    A = s * Cp; B = Cg
    Rk = kabsch(A[keep] - A[keep].mean(0), B[keep] - B[keep].mean(0))
    A_al = (A - A[keep].mean(0)) @ Rk.T + B[keep].mean(0)
    cerr = np.linalg.norm(A_al - B, axis=1)
    spread = float(np.linalg.norm(Cg - Cg.mean(0), axis=1).mean())
    out[seq] = dict(V=V, spread=spread, worst_view=w, worst_rot=float(rerr[w]), worst_centre=float(cerr[w]),
                    other_rot_med=float(np.median(rerr[keep])), other_centre_med=float(np.median(cerr[keep])))
    print(f"{seq:18s} V={V} spread={spread:.2f}m | worst view {w}: rot {rerr[w]:5.1f} deg, centre off {cerr[w]:.2f} m"
          f" | other views: rot med {np.median(rerr[keep]):4.1f} deg, centre med {np.median(cerr[keep]):.2f} m")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "view_errors_rows.json"), "w"), indent=1)
