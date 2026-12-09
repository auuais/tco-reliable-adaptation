"""Compare the two ground-truth-free depth-scale rules with a ground-truth-depth oracle (diagnostic only)."""
import os
import itertools, json, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_analysis_2026_12_09 import dlt_camera
REPO = os.environ.get("TCO_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
FROZEN = "E:/ResearchData/TCO/runs/tco_official_7scenes_vggt_both_v1"
summ = json.load(open(REPO + "/results/tco_official_7scenes_a40_v1/frozen_vggt/summary.json"))
out = {}
for seq in summ["per_recording"]:
    G = np.load(f"{REPO}/data/official_7scenes_v1/gt/{seq}.npz"); Z = np.load(f"{FROZEN}/{seq}.npz")
    pts = Z["depth_pred_pts"]; V = pts.shape[0]
    cams = [dlt_camera(pts[i]) for i in range(V)]
    Rp = [c[1] for c in cams]; tp = [c[2] for c in cams]
    Cp = np.array([-Rp[i].T @ tp[i] for i in range(V)])
    Rg = G["extrs"][:, :, :3]; tg = G["extrs"][:, :, 3]
    Cg = np.array([-Rg[i].T @ tg[i] for i in range(V)])
    s_pair = float(np.median([np.linalg.norm(Cg[i]-Cg[j]) / np.linalg.norm(Cp[i]-Cp[j]) for i, j in itertools.combinations(range(V), 2)]))
    A0 = Cp - Cp.mean(0); B0 = Cg - Cg.mean(0)
    U, S, Vt = np.linalg.svd(B0.T @ A0); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    s_sim = float((S * np.diag(D)).sum() / (A0 ** 2).sum())
    ratios = []
    for i in range(V):
        m = G["valid_mask"][i]
        zg = (G["pointclouds"][i][m] @ Rg[i].T + tg[i])[:, 2]
        zp = (pts[i][m].astype(np.float64) @ Rp[i].T + tp[i])[:, 2]
        ok = (zg > 0) & (zp > 0)
        ratios.append(zg[ok] / zp[ok])
    s_or = float(np.median(np.concatenate(ratios)))
    out[seq] = dict(pairwise=s_pair, sim3_centres=s_sim, oracle=s_or)
    print(f"{seq:18s} oracle {s_or:.3f} | pairwise {s_pair:.3f} ({s_pair / s_or - 1:+.1%}) | Sim(3) centres {s_sim:.3f} ({s_sim / s_or - 1:+.1%})")
e_p = [abs(v['pairwise'] / v['oracle'] - 1) for v in out.values()]; e_s = [abs(v['sim3_centres'] / v['oracle'] - 1) for v in out.values()]
print(f"median |error|: pairwise {np.median(e_p):.1%}, Sim(3) centres {np.median(e_s):.1%}; max: {max(e_p):.1%} / {max(e_s):.1%}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scale_rules_rows.json"), "w"), indent=1)
