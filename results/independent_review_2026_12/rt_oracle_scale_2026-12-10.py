"""Diagnostic bound: full substitution (supplied R, C, K) with the ground-truth-depth ORACLE scale instead of a
ground-truth-free rule. Not a usable method; it isolates how much of the substitution baseline's error is scale."""
import os
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = os.environ.get("TCO_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO + "/scripts"); sys.path.insert(0, HERE)
OFF_FROZEN = "E:/ResearchData/TCO/runs/tco_official_7scenes_vggt_both_v1"; OFF_PACK = REPO + "/data/official_7scenes_v1/model"

def task(seq):
    import score_tco_official_7scenes as S
    from gate_analysis_2026_12_09 import dlt_camera
    s = json.load(open(HERE + "/scale_rules_rows.json"))[seq]["oracle"]
    P = np.load(f"{OFF_PACK}/{seq}.npz"); Z = np.load(f"{OFF_FROZEN}/{seq}.npz")
    pts = Z["depth_pred_pts"]; V, H, W, _ = pts.shape
    Rg = P["extrs"][:, :, :3].astype(np.float64); tg = P["extrs"][:, :, 3].astype(np.float64)
    v, u = np.mgrid[0:H, 0:W].astype(np.float64); pix = np.stack([u, v, np.ones_like(u)], -1)
    out = np.zeros_like(pts)
    for i in range(V):
        _, Rp, tp, _ = dlt_camera(pts[i])
        z = (pts[i].reshape(-1, 3).astype(np.float64) @ Rp.T + tp)[:, 2].reshape(H, W) * s
        Xc = (pix @ np.linalg.inv(P["intrs"][i].astype(np.float64)).T) * z[..., None]
        out[i] = (Xc @ Rg[i] + (-Rg[i].T @ tg[i])).astype(np.float32)
    gt = np.load(f"{S.DATA_ROOT}/{seq}.npz")
    m, _ = S.score(out, gt["pointclouds"], gt["valid_mask"], gt["ind"].tolist(), S.upstream_program())
    return seq, {"Acc-mean": m["Acc-mean"], "Comp-mean": m["Comp-mean"]}

if __name__ == "__main__":
    seqs = list(json.load(open(REPO + "/results/tco_official_7scenes_a40_v1/frozen_vggt/summary.json"))["per_recording"])
    with ProcessPoolExecutor(max_workers=4) as ex:
        out = dict(ex.map(task, seqs))
    json.dump(out, open(HERE + "/rt_oracle_scale_rows.json", "w"), indent=1)
    rows = {r["seq"]: r for r in json.load(open(HERE + "/rotation_vs_translation_rows.json"))}
    for s in seqs:
        print(f"{s:18s} RT pairwise {1000*rows[s]['RT']['Acc-mean']:6.1f}/{1000*rows[s]['RT']['Comp-mean']:6.1f}  oracle {1000*out[s]['Acc-mean']:6.1f}/{1000*out[s]['Comp-mean']:6.1f}  tco40 {1000*rows[s]['tco40']['Acc-mean']:6.1f}/{1000*rows[s]['tco40']['Comp-mean']:6.1f}")
    for m in ("Acc-mean", "Comp-mean"):
        f = np.mean([rows[s]["frozen"][m] for s in seqs]) * 1000; t = np.mean([rows[s]["tco40"][m] for s in seqs]) * 1000
        o = np.mean([out[s][m] for s in seqs]) * 1000
        print(f"MEAN {m}: oracle-scale substitution {o:.2f} mm -> {(f - o) / (f - t):.0%} of TCO40's gain (frozen {f:.2f}, tco40 {t:.2f})")
