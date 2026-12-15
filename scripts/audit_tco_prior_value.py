"""Reconcile the published scores and quantify the value of the existing choices.

Post-hoc score analysis only. Requires Python 3 and NumPy, without model weights.
"""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"
REVIEW = RESULTS / "independent_review_2026_12"
OUT = RESULTS / "research_audit_2026_12_16" / "prior_value.json"
DRAWS, SEED = 10_000, 20261216


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pair(row, keys=("accuracy_mm", "completeness_mm")):
    values = np.array([row[k] for k in keys], dtype=float)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError("Missing or invalid error")
    return values


def rounded(values):
    return np.round(values, 5).tolist()


def change(candidate, reference):
    return 100 * (candidate / reference - 1)


def official():
    source = read(RESULTS / "tco_official_7scenes_a40_v1/frozen_vggt/summary.json")["per_recording"]
    swap = read(REVIEW / "rotation_vs_translation_rows.json")
    if len(source) != 18 or len(swap) != 18 or {r["seq"] for r in swap} != set(source):
        raise ValueError("Official roster mismatch")
    names = ("point_head", "predicted_depth_and_camera", "TCO40")
    keys = ("Acc-mean", "Comp-mean")
    rows = []
    for r in swap:
        original = [pair(source[r["seq"]][key], keys) for key in names]
        np.testing.assert_allclose(original[1:], [pair(r[k], keys) for k in ("frozen", "tco40")],
                                   rtol=0, atol=1e-10)
        rows.append([*original, pair(r["RT"], keys)])
    rows = np.array(rows)
    selected = np.array([r["seq"] in {"office/seq-02", "office/seq-06", "office/seq-07"} for r in swap])
    office = np.array([r["seq"].startswith("office/") for r in swap])
    result = {}
    for name, panel in (("all", rows), ("omit_three_diagnostic_office_cases", rows[~selected]),
                        ("omit_entire_office_room", rows[~office])):
        direct, depth, tco, supplied = panel.mean(axis=0)
        result[name] = dict(
            recordings=len(panel), tco_vs_direct=rounded(change(tco, direct)),
            tco_vs_depth=rounded(change(tco, depth)), tco_vs_supplied=rounded(change(tco, supplied)),
            supplied_share_of_depth_to_tco_reduction_pct=rounded(100 * (depth - supplied) / (depth - tco)),
            tco_both_better_than_supplied=int(np.all(panel[:, 2] < panel[:, 3], axis=1).sum()),
        )
    for i, name in enumerate(("direct", "depth")):
        delta = rows[:, i] - rows[:, 2]
        result[f"three_office_share_of_{name}_to_tco_reduction_pct"] = rounded(
            100 * delta[selected].sum(axis=0) / delta.sum(axis=0))
    return result


def six120():
    with gzip.open(RESULTS / "tco_six120_a40_v1/evidence.json.gz") as stream:
        release = json.load(stream)
    windows = release["windows"]
    attempts = [r for r in release["attempts"] if r["id"].endswith("--primary")]
    scores = {r["id"]: r["score"]["geometry"] for r in attempts}
    swap = read(REVIEW / "six120_substitution_rows.json")
    if len(swap) != 120 or len(windows) != 120 or set(windows) != {r["slug"] for r in swap}:
        raise ValueError("SIX120 roster mismatch")
    if len(attempts) != 1080 or len(scores) != 1080:
        raise ValueError("Primary score coverage mismatch")
    arms = [f"{m}{t}_lr{lr}" for m in ("TCO", "PackedStorage") for t in (10, 40)
            for lr in ("0.0003", "0.001")]
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    values = {}
    for r in swap:
        slug = r["slug"]
        meta = windows[slug]
        if r["status"] != "ok" or meta["dataset"] != r["dataset"]:
            raise ValueError(slug)
        frozen = scores[f"{slug}--FrozenVGGT--none--primary"]
        data = dict(direct=pair(frozen["direct"]), depth=pair(frozen["depth"]),
                    supplied=pair(r["sub_pairwise"]), centre_fit=pair(r["sub_centrefit"]))
        np.testing.assert_allclose(data["depth"], pair(r["frozen_rescore"]), rtol=0, atol=1e-7)
        for key in arms:
            arm, lr = key.split("_lr")
            data[key] = pair(scores[f"{slug}--{arm}--{lr}--primary"]["native"])
            np.testing.assert_allclose(data[key], pair(r[key]), rtol=0, atol=1e-7)
        values[slug] = data
        cells[meta["dataset"]][str(meta["site_group"])][meta.get("recording") or slug].append(slug)
    if len(cells) != 6 or sum(map(len, cells.values())) != 103:
        raise ValueError("Unexpected dataset or site grouping")
    # Not deployable. This uses reference errors to measure the stakes of a decision.
    counts = dict.fromkeys(("supplied", "TCO10_lr0.0003", "TCO40_lr0.0003"), 0)
    for row in values.values():
        allowed = [key for key in counts if np.all(row[key] <= row["supplied"])]
        chosen = min(allowed, key=lambda k: np.prod(row[k] / row["supplied"]))
        counts[chosen] += 1
        row["hindsight"] = row[chosen]
    names = ["direct", "depth", "supplied", "centre_fit", *arms, "hindsight"]
    paired = [(a, "supplied") for a in arms] + [
        ("TCO40_lr0.0003", "centre_fit"), ("TCO40_lr0.0003", "TCO10_lr0.0003"),
        ("TCO40_lr0.0003", "direct"), ("TCO40_lr0.0003", "depth"), ("supplied", "depth"),
        ("hindsight", "supplied"), ("hindsight", "TCO40_lr0.0003")]
    rng = np.random.default_rng(SEED)
    summary = {}
    for dataset, groups in sorted(cells.items()):
        sites = []
        for _, recordings in sorted(groups.items()):
            means = [np.mean([[values[s][a] for a in names] for s in slugs], axis=0)
                     for slugs in recordings.values()]
            sites.append(np.mean(means, axis=0))
        sites = np.array(sites)
        # A shared set of draws preserves pairing of methods and both endpoints.
        weights = rng.multinomial(len(sites), [1 / len(sites)] * len(sites), size=DRAWS)
        boot = np.einsum("ds,sam->dam", weights, sites) / len(sites)
        for candidate, ref in paired:
            i, j = names.index(candidate), names.index(ref)
            entry = summary.setdefault(f"{candidate}_vs_{ref}", dict(effects={}, draws=[]))
            entry["effects"][dataset] = change(sites[:, i].mean(0), sites[:, j].mean(0))
            entry["draws"].append(change(boot[:, i], boot[:, j]))
    for (candidate, ref), entry in zip(paired, summary.values()):
        effects = entry.pop("effects")
        draws = np.mean(entry.pop("draws"), 0)
        ratios = np.array([x[candidate] / x[ref] for x in values.values()])
        entry.update(equal_dataset=rounded(np.mean(list(effects.values()), 0)),
                     marginal_95_interval_low_high=rounded(np.quantile(draws, [.025, .975], axis=0)),
                     dataset={k: rounded(v) for k, v in effects.items()},
                     windows_both_better=int((ratios < 1).all(axis=1).sum()),
                     windows_both_worse=int((ratios > 1).all(axis=1).sum()),
                     windows_either_over_5pct_worse=int((ratios > 1.05).any(axis=1).sum()))
    summary["hindsight_vs_supplied"]["window_choices"] = counts
    return summary


def policy_ceiling():
    cells = sorted((RESULTS / "tco_cross_view_depth_policy_v1/cells").glob("*.json"))
    records = [read(p) for p in cells]
    if len({r["site_group"] for r in records}) != 16 or len(cells) != 16:
        raise ValueError("Unexpected policy cohort")
    frozen, adapted = [np.array([pair(r["candidates"][key]) for r in records])
                       for key in ("FrozenSupplied", "TCO40SuppliedFocal")]
    delta = change(adapted, frozen)
    wins = (delta < 0).all(axis=1)
    if not np.all(wins | (delta > 0).all(axis=1)):
        raise ValueError("Tradeoffs require separate bounds for each endpoint")
    best = np.minimum(adapted, frozen)
    return dict(
        sites=len(cells), wins=[p.stem for w, p in zip(wins, cells) if w],
        always_mean_site_change=rounded(delta.mean(0)),
        hindsight_mean_site_change=rounded(change(best, frozen).mean(0)),
        hindsight_change_of_raw_means=rounded(change(best.mean(0), frozen.mean(0))),
        harm_from_one_false_positive_pp_to_equal_site_mean={
            p.stem: rounded(d / len(cells)) for p, d in zip(cells, delta) if (d > 0).all()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audit = dict(
        interpretation="Post-hoc. Pairs are accuracy and completeness. Negative error change (%) is better.",
        supplied="Frozen depth, supplied pose and intrinsics, pairwise camera-distance scale in 7-Scenes and SIX120.",
        hindsight="Using labels, minimize the product of both error ratios subject to neither exceeding frozen/supplied. No deployable selector or measured cost.",
        six120_aggregation="Equal dataset mean of percent changes of site means. Average windows then recordings within site.",
        six120_intervals=f"{DRAWS} paired percentile bootstrap draws within datasets, site groups, seed {SEED}. Fixed runs.",
        official=official(), six120=six120(), policy16=policy_ceiling(),
    )
    if args.check:
        if read(OUT) != audit:
            raise ValueError("Audit no longer matches committed scores")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_bytes((json.dumps(audit, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print("Verified 18 official records, 120 paired windows, 16 policy decisions and", OUT.name)


if __name__ == "__main__":
    main()
