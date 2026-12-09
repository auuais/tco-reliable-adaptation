"""Offline test: does frozen-VGGT camera disagreement with the supplied priors predict TCO's gain?

Read-only. Recovers frozen VGGT's per-view camera from its depth-readout point map by DLT,
compares it with the supplied (prior) cameras, and relates the disagreement to the measured
TCO40 / frozen error ratio. CPU only.
"""
import collections
import gzip
import json
import math
import os
import statistics as st
import sys

import numpy as np

REPO = os.environ.get("TCO_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
A40 = "E:/ResearchData/TCO/runs/tco_six120_a40_v1"
PREP = "E:/ResearchData/TCO/preparation/tco_six120_v1"
OFF_FROZEN = "E:/ResearchData/TCO/runs/tco_official_7scenes_vggt_both_v1"
OFF_PACK = REPO + "/data/official_7scenes_v1/model"


def rq3(M):
    # RQ decomposition of a 3x3 matrix via QR of the flipped transpose
    P = np.flipud(np.eye(3))
    Q, R = np.linalg.qr((P @ M).T)
    K = P @ R.T @ P
    Rot = P @ Q.T
    S = np.diag(np.sign(np.diag(K)))
    K = K @ S
    Rot = S @ Rot
    return K, Rot


def dlt_camera(pts, stride=7):
    H, W, _ = pts.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    X = pts[v, u].reshape(-1, 3).astype(np.float64)
    uv = np.stack([u.reshape(-1), v.reshape(-1)], 1).astype(np.float64)
    ok = np.isfinite(X).all(1) & (np.abs(X).sum(1) > 0)
    X, uv = X[ok], uv[ok]
    # Hartley normalisation
    mx = X.mean(0); sx = math.sqrt(3) / np.sqrt(((X - mx) ** 2).sum(1)).mean()
    mu = uv.mean(0); su = math.sqrt(2) / np.sqrt(((uv - mu) ** 2).sum(1)).mean()
    T3 = np.diag([sx, sx, sx, 1.0]); T3[:3, 3] = -sx * mx
    T2 = np.diag([su, su, 1.0]); T2[:2, 2] = -su * mu
    Xn = (np.c_[X, np.ones(len(X))] @ T3.T)
    un = (np.c_[uv, np.ones(len(uv))] @ T2.T)
    n = len(Xn)
    A = np.zeros((2 * n, 12))
    A[0::2, 0:4] = Xn; A[0::2, 8:12] = -un[:, [0]] * Xn
    A[1::2, 4:8] = Xn; A[1::2, 8:12] = -un[:, [1]] * Xn
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Pn = Vt[-1].reshape(3, 4)
    P = np.linalg.inv(T2) @ Pn @ T3
    K, R = rq3(P[:, :3])
    s = K[2, 2]
    K = K / s
    t = np.linalg.solve(K, P[:, 3] / s)
    if np.linalg.det(R) < 0:
        R = -R; t = -t
    # cheirality: points in front of camera
    zc = (X[:200] @ R.T + t)[:, 2]
    if np.median(zc) < 0:
        R = -R; t = -t  # sign ambiguity of P
        # det flips for -R; re-orthonormalise via reflection fix
        if np.linalg.det(R) < 0:
            R[2] *= -1
    # reprojection check
    proj = (X @ R.T + t) @ K.T
    rep = np.median(np.linalg.norm(proj[:, :2] / proj[:, 2:3] - uv, axis=1))
    return K, R, t, rep


def rot_angle(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def features(pred_pts, extrs, intrs):
    V = pred_pts.shape[0]
    cams = [dlt_camera(pred_pts[i]) for i in range(V)]
    Rp = [c[1] for c in cams]; tp = [c[2] for c in cams]
    Rg = [extrs[i][:, :3].astype(np.float64) for i in range(V)]
    tg = [extrs[i][:, 3].astype(np.float64) for i in range(V)]
    rot_errs = []
    for i in range(V):
        for j in range(i + 1, V):
            Rij_p = Rp[j] @ Rp[i].T; Rij_g = Rg[j] @ Rg[i].T
            rot_errs.append(rot_angle(Rij_p.T @ Rij_g))
    Cp = [-Rp[i].T @ tp[i] for i in range(V)]; Cg = [-Rg[i].T @ tg[i] for i in range(V)]
    tdir = []
    for j in range(1, V):
        dp = Rp[0] @ (Cp[j] - Cp[0]); dg = Rg[0] @ (Cg[j] - Cg[0])
        if np.linalg.norm(dp) < 1e-9 or np.linalg.norm(dg) < 1e-9:
            continue
        c = float(dp @ dg / np.linalg.norm(dp) / np.linalg.norm(dg))
        tdir.append(math.degrees(math.acos(max(-1, min(1, c)))))
    # Sim(3) Umeyama on centres, normalised residual
    A = np.array(Cp); B = np.array(Cg)
    ma, mb = A.mean(0), B.mean(0); A0, B0 = A - ma, B - mb
    U, S, Vt = np.linalg.svd(B0.T @ A0)
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rs = U @ D @ Vt
    sc = (S * np.diag(D)).sum() / max((A0 ** 2).sum(), 1e-12)
    res = B0 - sc * A0 @ Rs.T
    spread = math.sqrt((B0 ** 2).sum(1).mean())
    traj = math.sqrt((res ** 2).sum(1).mean()) / max(spread, 1e-9)
    foc = st.mean(abs(math.log(cams[i][0][0, 0] / float(intrs[i][0, 0]))) for i in range(V))
    baseline = spread  # metres, GT camera spread (window sparsity proxy)
    return dict(rot_mean=st.mean(rot_errs), rot_max=max(rot_errs),
                tdir_med=st.median(tdir) if tdir else float("nan"), traj=traj, foc=foc,
                spread_m=baseline, dlt_rep_px=max(c[3] for c in cams))


def spearman(x, y):
    def rank(a):
        o = sorted(range(len(a)), key=lambda i: a[i]); r = [0] * len(a)
        for k, i in enumerate(o):
            r[i] = k
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    c = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return c / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def six120():
    d = json.load(gzip.open(REPO + "/results/tco_six120_a40_v1/evidence.json.gz", "rt"))
    sched = {s["job_id"]: s for s in d["schedule"]}
    S = collections.defaultdict(dict)
    for a in d["attempts"]:
        s = sched.get(a["id"])
        if not s or a.get("score", {}).get("status") != "scored":
            continue
        S[s["slug"]][(s["arm"], s["steps"], s["lr"], s["cohort"])] = a["score"]["geometry"]
    dsdir = {"argoverse2": "argoverse2", "arkitscenes": "arkitscenes_v2/packets/arkitscenes", "kitti": "kitti",
             "scenenn": "scenenn", "sun3d": "sun3d", "tum_rgbd": "tum_rgbd"}
    rows = []
    for slug, w in d["windows"].items():
        v = S[slug]
        f = v.get(("FrozenVGGT", 0, None, "primary"))
        t = v.get(("TCO40", 40, 0.0003, "primary"))
        t10 = v.get(("TCO10", 10, 0.0003, "primary"))
        if not (f and t):
            continue
        pk = f"{PREP}/{dsdir[w['dataset']]}/model/{slug}.npz"
        fz = f"{A40}/jobs/{slug}--FrozenVGGT--none--primary/01/prediction.npz"
        if not (os.path.exists(pk) and os.path.exists(fz)):
            print("missing", slug, os.path.exists(pk), os.path.exists(fz)); continue
        P = np.load(pk); Z = np.load(fz)
        ft = features(Z["depth"], P["extrs"], P["intrs"])
        ft.update(dataset=w["dataset"], id=slug,
                  f_acc=f["depth"]["accuracy_mm"], f_comp=f["depth"]["completeness_mm"],
                  t_acc=t["native"]["accuracy_mm"], t_comp=t["native"]["completeness_mm"],
                  t10_acc=t10["native"]["accuracy_mm"] if t10 else float("nan"))
        rows.append(ft)
    return rows


def official():
    s = json.load(open(REPO + "/results/tco_official_7scenes_a40_v1/frozen_vggt/summary.json"))
    rows = []
    for rec, v in s["per_recording"].items():
        room, seq = rec.split("/")
        P = np.load(f"{OFF_PACK}/{room}/{seq}.npz"); Z = np.load(f"{OFF_FROZEN}/{room}/{seq}.npz")
        if "extrs" not in P.files:
            print("packet keys", P.files); return []
        ft = features(Z["depth_pred_pts"], P["extrs"], P["intrs"])
        f = v["predicted_depth_and_camera"]; t = v["TCO40"]
        ft.update(dataset="7scenes", id=rec, f_acc=f["Acc-mean"], f_comp=f["Comp-mean"],
                  t_acc=t["Acc-mean"], t_comp=t["Comp-mean"], t10_acc=float("nan"))
        rows.append(ft)
    return rows


def report(rows, title):
    print(f"\n===== {title}: {len(rows)} windows; max DLT reprojection residual "
          f"{max(r['dlt_rep_px'] for r in rows):.3f} px")
    feats = ["rot_mean", "rot_max", "tdir_med", "traj", "foc", "spread_m"]
    for r in rows:
        r["lr_acc"] = math.log(r["t_acc"] / r["f_acc"]); r["lr_comp"] = math.log(r["t_comp"] / r["f_comp"])
    print("Spearman rho with log(TCO40/frozen)  [negative = more disagreement -> bigger TCO gain]")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["dataset"]].append(r)
    hdr = "dataset      n  " + " ".join(f"{f:>16s}" for f in feats)
    print(hdr)
    for ds in sorted(groups) + ["POOLED"]:
        g = rows if ds == "POOLED" else groups[ds]
        if len(g) < 5:
            continue
        cells = []
        for f in feats:
            x = [r[f] for r in g]
            if any(math.isnan(a) for a in x):
                cells.append(f"{'nan':>16s}"); continue
            cells.append(f"{spearman(x, [r['lr_acc'] for r in g]):+6.2f}/{spearman(x, [r['lr_comp'] for r in g]):+6.2f}   ")
        print(f"{ds:12s}{len(g):3d}  " + " ".join(cells))
    print("medians by dataset: rot_max deg / tdir deg / traj / cam spread m / TCO40:frozen acc geo-ratio")
    for ds in sorted(groups):
        g = groups[ds]
        print(f"  {ds:12s} {st.median(r['rot_max'] for r in g):7.2f} {st.median(r['tdir_med'] for r in g if not math.isnan(r['tdir_med'])):7.2f} "
              f"{st.median(r['traj'] for r in g):6.3f} {st.median(r['spread_m'] for r in g):7.3f}   {math.exp(st.mean(r['lr_acc'] for r in g)):.3f}")
    return groups


def gating(groups, key="rot_max"):
    print(f"\nGating on {key}: adapt only when frozen-vs-prior disagreement exceeds tau "
          f"(equal-dataset mean of per-dataset geometric-mean error ratio vs frozen; lower is better)")
    allv = sorted(r[key] for g in groups.values() for r in g)
    qs = [0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9]
    def score(tau):
        acc = []; comp = []; frac = []
        for ds, g in groups.items():
            la = [r["lr_acc"] if r[key] > tau else 0.0 for r in g]
            lc = [r["lr_comp"] if r[key] > tau else 0.0 for r in g]
            acc.append(math.exp(st.mean(la))); comp.append(math.exp(st.mean(lc)))
            frac.append(st.mean(1.0 if r[key] > tau else 0.0 for r in g))
        return st.mean(acc), st.mean(comp), st.mean(frac)
    for q in qs:
        tau = allv[int(q * (len(allv) - 1))] - 1e-12 if q > 0 else -1
        a, c, fr = score(tau)
        print(f"  tau=q{int(q*100):02d} ({tau if tau>0 else 0:8.3f})  adapted {100*fr:5.1f}%   acc ratio {a:.3f}   comp ratio {c:.3f}")
    # oracle
    acc = []; comp = []
    for ds, g in groups.items():
        acc.append(math.exp(st.mean(min(0.0, r["lr_acc"]) for r in g)))
        comp.append(math.exp(st.mean(min(0.0, r["lr_comp"]) for r in g)))
    print(f"  oracle per-window choice: acc ratio {st.mean(acc):.3f}  comp ratio {st.mean(comp):.3f}")
    # leave-one-dataset-out threshold choice
    if len(groups) > 2:
        out = []
        for hold in groups:
            train = {k: v for k, v in groups.items() if k != hold}
            vals = sorted(r[key] for g in train.values() for r in g)
            best = None
            for tau in vals:
                la = st.mean(math.exp(st.mean(r["lr_acc"] if r[key] > tau else 0.0 for r in g)) for g in train.values())
                lc = st.mean(math.exp(st.mean(r["lr_comp"] if r[key] > tau else 0.0 for r in g)) for g in train.values())
                if best is None or la + lc < best[0]:
                    best = (la + lc, tau)
            g = groups[hold]
            a = math.exp(st.mean(r["lr_acc"] if r[key] > best[1] else 0.0 for r in g))
            c = math.exp(st.mean(r["lr_comp"] if r[key] > best[1] else 0.0 for r in g))
            alw_a = math.exp(st.mean(r["lr_acc"] for r in g)); alw_c = math.exp(st.mean(r["lr_comp"] for r in g))
            fr = st.mean(1.0 if r[key] > best[1] else 0.0 for r in g)
            out.append((hold, best[1], fr, a, c, alw_a, alw_c))
        print("  leave-one-dataset-out tau:  held-out | tau | adapted | gated acc/comp | always-TCO40 acc/comp")
        for h, tau, fr, a, c, aa, ac in out:
            print(f"    {h:12s} {tau:8.3f} {100*fr:5.1f}%   {a:.3f}/{c:.3f}   {aa:.3f}/{ac:.3f}")
        print(f"    mean gated {st.mean(o[3] for o in out):.3f}/{st.mean(o[4] for o in out):.3f}  vs always {st.mean(o[5] for o in out):.3f}/{st.mean(o[6] for o in out):.3f}")


if __name__ == "__main__":
    off = official()
    if off:
        g = report(off, "Official 7-Scenes (A40 TCO40 vs frozen depth+predicted camera)")
        x = [r["rot_max"] for r in off]
        print("  per-recording rot_max / tdir / TCO40:frozen acc:")
        for r in sorted(off, key=lambda r: -r["rot_max"]):
            print(f"    {r['id']:18s} {r['rot_max']:7.2f}  {r['tdir_med']:7.2f}  {r['t_acc']/r['f_acc']:.3f}")
    rows = six120()
    groups = report(rows, "SIX120 A40 (TCO40 lr 3e-4 native vs frozen depth+predicted camera)")
    gating(groups, "rot_max")
    gating(groups, "traj")
    json.dump({"official": off, "six120": rows}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate_rows.json"), "w"))
