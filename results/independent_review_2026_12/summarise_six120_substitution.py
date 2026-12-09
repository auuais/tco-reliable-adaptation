"""Summarise six120_substitution_rows.json per dataset (no adaptation vs frozen vs published TCO arms).

Ratios are per-window error / frozen-depth-readout error, aggregated as a geometric mean per dataset; 'equal-dataset'
averages the six per-dataset geometric means (as in the repository's SIX120 report). Writes six120_substitution_summary.json.
"""
import collections
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [r for r in json.load(open(os.path.join(HERE, "six120_substitution_rows.json")))]
bad = [r["slug"] for r in rows if r["status"] != "ok"]
rows = [r for r in rows if r["status"] == "ok"]
ARMS = ("sub_pairwise", "sub_centrefit", "sub_oracle", "TCO10_lr0.0003", "TCO40_lr0.0003", "TCO40_lr0.001")
METRICS = ("accuracy_mm", "completeness_mm")


def ratio(r, arm, m):
    return r[arm][m] / r["frozen_published"][m]


by = collections.defaultdict(list)
for r in rows:
    by[r["dataset"]].append(r)
summary = {"windows_ok": len(rows), "windows_failed": bad, "datasets": {}}
print(f"windows scored: {len(rows)}; failed: {bad}")
dmax = max(abs(r["frozen_rescore"][m] - r["frozen_published"][m]) for r in rows for m in METRICS)
summary["parity_max_abs_mm"] = dmax
print(f"parity (frozen re-score vs published): max |delta| = {dmax:.4f} mm")
for m in METRICS:
    print(f"\n=== {m}: geometric-mean ratio to frozen (lower is better) | mean mm ===")
    print(f"{'dataset':12s} {'n':>3s} {'spread':>7s} " + " ".join(f"{a:>15s}" for a in ARMS) + "   frozen_mm  sub_pair_mm  tco40_mm  sub>tco40(5%)  sub<frozen-5%  sub>frozen+5%")
    eq = collections.defaultdict(list)
    for ds in sorted(by):
        rs = [r for r in by[ds] if all(a in r for a in ARMS)]
        g = {a: math.exp(sum(math.log(ratio(r, a, m)) for r in rs) / len(rs)) for a in ARMS}
        for a in ARMS:
            eq[a].append(g[a])
        spread = sorted(r["meta"]["spread_m"] for r in rs)[len(rs) // 2]
        fm = sum(r["frozen_published"][m] for r in rs) / len(rs)
        sm = sum(r["sub_pairwise"][m] for r in rs) / len(rs)
        tm = sum(r["TCO40_lr0.0003"][m] for r in rs) / len(rs)
        beat = sum(r["sub_pairwise"][m] < 0.95 * r["TCO40_lr0.0003"][m] for r in rs)
        better = sum(r["sub_pairwise"][m] < 0.95 * r["frozen_published"][m] for r in rs)
        worse = sum(r["sub_pairwise"][m] > 1.05 * r["frozen_published"][m] for r in rs)
        print(f"{ds:12s} {len(rs):3d} {spread:7.3f} " + " ".join(f"{g[a]:15.3f}" for a in ARMS)
              + f"   {fm:9.1f}  {sm:11.1f}  {tm:8.1f}  {beat:13d}  {better:13d}  {worse:13d}")
        summary["datasets"].setdefault(ds, {})[m] = dict(n=len(rs), median_spread_m=spread, geomean_ratio_to_frozen=g,
                                                         mean_mm=dict(frozen=fm, sub_pairwise=sm, tco40_lr3e4=tm),
                                                         sub_beats_tco40_by_5pct=beat, sub_better_than_frozen_by_5pct=better,
                                                         sub_worse_than_frozen_by_5pct=worse)
    e = {a: sum(v) / len(v) for a, v in eq.items()}
    print(f"{'equal-dataset':12s}             " + " ".join(f"{e[a]:15.3f}" for a in ARMS))
    summary.setdefault("equal_dataset_geomean_ratio", {})[m] = e

# The repository's own aggregation (scripts/report_tco_six120_a40.py, mode "gain"): within a dataset, average raw
# errors over windows, then recordings, then site groups; gain = 1 - candidate/reference; then average the six datasets.
import gzip  # noqa: E402

REPO = os.environ.get("TCO_REPO", os.path.abspath(os.path.join(HERE, "..", "..")))
meta = json.load(gzip.open(os.path.join(REPO, "results/tco_six120_a40_v1/evidence.json.gz"), "rt"))["windows"]


def repo_gain(rs, arm, m):
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs:
        w = meta[r["slug"]]
        cells[str(w["site_group"])][str(w.get("recording") or r["slug"])].append((r[arm][m], r["frozen_published"][m]))
    sites = [[sum(sum(x[k] for x in win) / len(win) for win in recs.values()) / len(recs) for k in (0, 1)]
             for _, recs in sorted(cells.items())]
    cand = sum(s[0] for s in sites) / len(sites); ref = sum(s[1] for s in sites) / len(sites)
    return 100.0 * (1.0 - cand / ref)


print("\n=== repository-style gain vs frozen depth readout, % (positive = lower error) ===")
for m in METRICS:
    per = {ds: {a: repo_gain([r for r in by[ds] if a in r], a, m) for a in ARMS} for ds in sorted(by)}
    eqg = {a: sum(per[ds][a] for ds in per) / len(per) for a in ARMS}
    print(f"{m}: " + "  ".join(f"{a}={eqg[a]:+.2f}" for a in ARMS))
    for ds in sorted(per):
        print(f"   {ds:12s} " + "  ".join(f"{a}={per[ds][a]:+6.2f}" for a in ARMS))
    summary.setdefault("repo_style_gain_percent", {})[m] = dict(equal_dataset=eqg, datasets=per)
json.dump(summary, open(os.path.join(HERE, "six120_substitution_summary.json"), "w"), indent=1)
