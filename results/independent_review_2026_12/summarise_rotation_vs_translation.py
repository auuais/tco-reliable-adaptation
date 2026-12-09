"""Summarise the prior-type substitution check on official 7-Scenes (no adaptation anywhere except tco40).

Variants (all frozen VGGT depth re-placed with supplied intrinsics and the pairwise-median scale):
  R_only_rotgauge : supplied rotations, VGGT centre layout (robust rotation gauge)   <- fair rotation-only arm
  T_only_robust   : supplied centres, VGGT rotations (robust centre gauge)          <- fair translation-only arm
  R_only, T_only_simalign, T_only_rotavg : first-run arms with non-robust gauges (kept for transparency)
  RT              : supplied rotations + supplied centres (full substitution)
'frozen' is the paper-protocol readout; 'tco40' is TCO40 from the A40 study.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(HERE + "/rotation_vs_translation_rows.json"))
if os.path.exists(HERE + "/rotation_vs_translation_robust_rows.json"):
    rob = {r["seq"]: r for r in json.load(open(HERE + "/rotation_vs_translation_robust_rows.json"))}
    for r in rows:
        r.update({k: v for k, v in rob[r["seq"]].items() if k not in ("seq", "meta")})
prev = {r["seq"]: r for r in json.load(open(HERE + "/frozen_supplied_rows.json"))}
keys = [k for k in ("frozen", "R_only_rotgauge", "T_only_robust", "R_only", "T_only_simalign", "T_only_rotavg", "RT", "tco40")
        if k in rows[0]]
partial = [k for k in keys if k not in ("frozen", "RT")]
FAIL = ("office/seq-02", "office/seq-06", "office/seq-07")
mm = lambda r, k, m: 1000.0 * r[k][m]


def mean(rs, k, m):
    return sum(mm(r, k, m) for r in rs) / len(rs)


def gmean_ratio(rs, k, m):
    return math.exp(sum(math.log(mm(r, k, m) / mm(r, "frozen", m)) for r in rs) / len(rs))


short = {"frozen": "frozen", "R_only_rotgauge": "R_rob", "T_only_robust": "T_rob", "R_only": "R_v1",
         "T_only_simalign": "T_v1sim", "T_only_rotavg": "T_v1rot", "RT": "RT", "tco40": "tco40"}
for m in ("Acc-mean", "Comp-mean"):
    print(f"\n=== {m} (mm) ===")
    print(f"{'recording':18s} " + " ".join(f"{short[k]:>8s}" for k in keys))
    for r in rows:
        print(f"{r['seq']:18s} " + " ".join(f"{mm(r, k, m):8.1f}" for k in keys))
    for name, rs in (("ALL 18", rows), ("3 office failures", [r for r in rows if r["seq"] in FAIL]),
                     ("other 15", [r for r in rows if r["seq"] not in FAIL])):
        f, rt = mean(rs, "frozen", m), mean(rs, "RT", m)
        print(f"[{name}] mean: " + " ".join(f"{short[k]}={mean(rs, k, m):.1f}" for k in keys))
        print("    share of RT gain: " + " ".join(f"{short[k]}:{(f - mean(rs, k, m)) / (f - rt):+.0%}" for k in partial))
        print("    geo-mean ratio to frozen: " + " ".join(f"{short[k]}={gmean_ratio(rs, k, m):.3f}" for k in keys[1:]))
    beat = [r["seq"] for r in rows if mm(r, "RT", m) < mm(r, "tco40", m)]
    print(f"RT beats TCO40 on {len(beat)}/18: {beat}")
    print("recordings improved over frozen: " + str({short[k]: sum(1 for r in rows if mm(r, k, m) < mm(r, 'frozen', m)) for k in keys[1:]}))

print("\n=== share of TCO40's gain captured by full substitution (RT) ===")
for m in ("Acc-mean", "Comp-mean"):
    f, rt, t = mean(rows, "frozen", m), mean(rows, "RT", m), mean(rows, "tco40", m)
    old = sum(1000 * prev[r["seq"]]["frozen_depth_supplied_cam_suppliedK"][m] for r in rows) / len(rows)
    print(f"{m}: pairwise scale {rt:.2f} mm -> {(f - rt) / (f - t):.0%};  Sim(3)-centre scale {old:.2f} mm -> {(f - old) / (f - t):.0%}")
for s in FAIL + ("stairs/seq-01", "fire/seq-04", "heads/seq-01"):
    r = next(x for x in rows if x["seq"] == s)
    o = prev[s]["frozen_depth_supplied_cam_suppliedK"]
    print(f"  {s:16s} acc {1000 * o['Acc-mean']:.1f} -> {mm(r, 'RT', 'Acc-mean'):.1f}   comp {1000 * o['Comp-mean']:.1f} -> {mm(r, 'RT', 'Comp-mean'):.1f}")
