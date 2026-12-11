"""Summarize paired camera-only CPU readouts of sealed spacing predictions."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/tco_spacing_camera_swaps_v1"
PRIVATE = Path("E:/ResearchData/TCO/runs/spacing_camera_swaps_v1/rows.json")
REGISTRATION = ROOT / "docs/TCO_SPACING_CAMERA_SWAPS.md"
PANELS = {
    "224x294": ROOT / "results/tco_matched_spacing_294_v1/results.json",
    "392x518": ROOT / "results/tco_matched_spacing_v1/results.json",
}
METRICS = ("accuracy_mm", "completeness_mm")
METHODS = ("TCO10", "TCO40")
ARMS = ("native", "k_only", "poses_only", "both")
LABELS = {
    "native": "Native",
    "k_only": "Supplied K",
    "poses_only": "Supplied poses",
    "both": "Both supplied",
    "FrozenSupplied": "FrozenSupplied",
}
CONTRASTS = tuple(("FrozenSupplied", a) for a in ARMS) + (
    ("native", "k_only"),
    ("native", "poses_only"),
    ("native", "both"),
    ("k_only", "both"),
    ("poses_only", "both"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def scores(record):
    values = {key: record[key] for key in METRICS}
    require(all(isfinite(value) and value > 0 for value in values.values()),
            f"Nonpositive or nonfinite geometry score: {values}")
    return values


def gain(candidate, reference):
    return {key: 100 * (1 - candidate[key] / reference[key]) for key in METRICS}


def subtract(candidate, reference):
    return {key: candidate[key] - reference[key] for key in METRICS}


def summarize(values, expected):
    return {
        "n": len(values),
        "expected": expected,
        "mean": {k: mean(v[k] for v in values) if values else None for k in METRICS},
        "range": {k: [min(v[k] for v in values), max(v[k] for v in values)]
                  if values else None for k in METRICS},
        "both_improved": sum(all(x > 0 for x in v.values()) for v in values),
        "either_worsened_over_5": sum(any(x < -5 for x in v.values()) for v in values),
        "both_worsened_over_5": sum(all(x < -5 for x in v.values()) for v in values),
        "worsened_over_5": {k: sum(v[k] < -5 for v in values) for k in METRICS},
    }


def panel_rows(raster, archived, archive_hash, replay):
    require(replay["source_results_sha256"] == archive_hash
            and replay["input_manifest_sha256"] == archived["input_manifest_sha256"],
            f"Source report or input manifest hash mismatch for {raster}")
    old = {(r["window_id"], r["method"]): r for r in archived["rows"]}
    new = {w["window_id"]: w for w in replay["windows"]}
    require(len(new) == len(replay["windows"]) == len(archived["windows"])
            and set(new) == {w["id"] for w in archived["windows"]},
            f"Window roster mismatch for {raster}")
    rows = []
    for window in sorted(archived["windows"], key=lambda w: (w["recording"], w["stride_frames"])):
        wid = window["id"]
        current = new[wid]
        meta = {k: window[k] for k in ("recording", "stride_frames", "frames")}
        require(all(current.get(k) == v for k, v in meta.items()), f"Window mismatch for {wid}")
        row = dict(window_id=wid, **meta, methods={}, provenance=current["provenance"])
        frozen_old = scores(old[wid, "FrozenSupplied"])
        frozen_replay = scores(current["methods"]["FrozenSupplied"]["native"])
        row.update(frozen_supplied_mm=frozen_old, frozen_supplied_replay_mm=frozen_replay,
                   frozen_supplied_replay_minus_archive_mm=subtract(frozen_replay, frozen_old))
        for method in METHODS:
            previous = old[wid, method]
            status = previous["status"]
            require(current["source_rows"][method]["status"] == status,
                    f"Replay eligibility disagrees with source ledger for {wid} {method}")
            live = current["methods"].get(method) or {}
            if status == "timeout":
                require(not any(live.get(arm) for arm in ARMS), f"Unexpected scores for timeout {wid} {method}")
                row["methods"][method] = {"status": status}
                continue
            require(status == "completed" and all(live.get(arm) for arm in ARMS),
                    f"Incomplete arm roster for {raster} {wid} {method} ({status})")
            errors = {arm: scores(live[arm]) for arm in ARMS}
            archived_native = scores(previous)
            candidates = {"FrozenSupplied": frozen_old, **errors}
            contrasts = {f"{arm}_vs_{ref}": gain(candidates[arm], candidates[ref])
                         for ref, arm in CONTRASTS}
            pp_from_native = {arm: subtract(contrasts[f"{arm}_vs_FrozenSupplied"],
                                            contrasts["native_vs_FrozenSupplied"])
                              for arm in ARMS[1:]}
            interaction = subtract(pp_from_native["both"], {
                k: pp_from_native["k_only"][k] + pp_from_native["poses_only"][k]
                for k in METRICS
            })
            row["methods"][method] = dict(
                status=status, errors_mm=errors, archived_native_mm=archived_native,
                native_replay_minus_archive_mm=subtract(errors["native"], archived_native),
                gain_pct=contrasts, gain_change_from_native_pp=pp_from_native, interaction_pp=interaction,
            )
        errors = {"FrozenSupplied": row["frozen_supplied_replay_minus_archive_mm"]}
        errors.update({m: entry["native_replay_minus_archive_mm"] for m, entry in row["methods"].items()
                       if entry["status"] == "completed"})
        for method, pair in errors.items():
            require(all(abs(pair[k]) == current["parity"][method][k] for k in METRICS),
                    f"Scorer and reporter disagree on archive parity for {wid} {method}")
        rows.append(row)
    windows = {w["id"]: w for w in archived["windows"]}
    timeouts = [
        {**a, "recording": windows[a["window_id"]]["recording"],
         "stride_frames": windows[a["window_id"]]["stride_frames"]}
        for a in archived["attempts"] if a["status"] == "timeout"
    ]
    return rows, timeouts


def panel_summary(rows):
    recordings = sorted({r["recording"] for r in rows})
    strides = sorted({r["stride_frames"] for r in rows})
    indexed = {(r["recording"], r["stride_frames"]): r for r in rows}
    require(len(indexed) == len(rows) == len(recordings) * len(strides), "Nonrectangular panel")
    slices = [("all", None, rows)]
    slices.extend(("stride", s, [r for r in rows if r["stride_frames"] == s]) for s in strides)
    slices.extend(("recording", p, [r for r in rows if r["recording"] == p]) for p in recordings)
    paired, spacing = [], []
    for method in METHODS:
        for scope, item, subset in slices:
            complete = [r["methods"][method] for r in subset if r["methods"][method]["status"] == "completed"]
            for ref, arm in CONTRASTS:
                contrast = f"{arm}_vs_{ref}"
                result = summarize([r["gain_pct"][contrast] for r in complete], len(subset))
                result.update(scope=scope, item=item, method=method, reference=ref, arm=arm)
                if ref == "native":
                    values = [r["gain_change_from_native_pp"][arm] for r in complete]
                    result["mean_gain_change_from_native_pp"] = summarize(values, len(subset))["mean"]
                if ref == "FrozenSupplied" and arm == "both":
                    values = [r["interaction_pp"] for r in complete]
                    result["mean_interaction_pp"] = summarize(values, len(subset))["mean"]
                paired.append(result)
        for long in strides[1:]:
            for arm in ARMS:
                contrast = f"{arm}_vs_FrozenSupplied"
                deltas = {}
                for recording in recordings:
                    short_item = indexed[recording, strides[0]]["methods"][method]
                    long_item = indexed[recording, long]["methods"][method]
                    if short_item["status"] == long_item["status"] == "completed":
                        deltas[recording] = subtract(long_item["gain_pct"][contrast],
                                                     short_item["gain_pct"][contrast])
                    else:
                        deltas[recording] = None
                valid = [v for v in deltas.values() if v is not None]
                spacing.append(dict(method=method, arm=arm, short_stride_frames=strides[0],
                                    long_stride_frames=long, recordings=deltas, n=len(valid),
                                    expected=len(recordings), mean_delta_pp=summarize(valid, len(recordings))["mean"]))
    return {"paired": paired, "spacing": spacing}


def replay_checks(rows):
    errors = {"FrozenSupplied": [r["frozen_supplied_replay_minus_archive_mm"] for r in rows]}
    for method in METHODS:
        errors[method] = [r["methods"][method]["native_replay_minus_archive_mm"] for r in rows
                          if r["methods"][method]["status"] == "completed"]
    checks = {}
    for method, values in errors.items():
        checks[method] = {"n": len(values),
                          "max_abs_mm": {k: max((abs(v[k]) for v in values), default=None) for k in METRICS}}
        if method in METHODS:
            sources = [r["provenance"][method] for r in rows if method in r["provenance"]]
            checks[method]["max_abs_geometry_difference"] = {
                arm: max((s[f"{arm}_geometry_max_abs_difference"] for s in sources), default=None)
                for arm in ("native", "supplied")
            }
    return checks


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def metric_pair(scores, digits=2):
    return " / ".join(fmt(scores[k], digits) for k in METRICS)


def markdown(report):
    lines = [
        "# Camera-only swaps on the matched five-view spacing panels", "",
        "The CPU re-readout holds each archived TCO depth map fixed. The four arms use its native cameras, "
        "supplied intrinsics only, supplied world-to-camera extrinsics only, or both supplied camera components. "
        "The pose swap uses the full supplied rotations and translations and scales axial depth by a median "
        "supplied-to-predicted camera-center distance ratio. The intrinsics swap includes focal lengths and "
        "principal point. FrozenSupplied uses frozen model "
        "depth with supplied camera matrices. The same registered reference surface and mask, similarity alignment "
        "and rigid ICP scorer are used for every arm. The scorer uses seed 7 and a 0.1 m ICP correspondence "
        "threshold.", "",
        "Accuracy and completeness are directed mean nearest-neighbor errors in millimeters. Each gain is "
        "`100 × (1 − candidate error / reference error)`, calculated within a window. Positive values favor "
        "the candidate. Each stride gives equal weight to its available recordings. The complete 224 × 294 "
        "aggregate gives equal weight to all 12 recording–stride windows. The 392 × 518 aggregate averages "
        "available windows and describes only completed jobs. A missing score removes the window from the "
        "comparison. Counts use strict thresholds and check both surface endpoints within the same window.", "",
        "The primary contrast compares both-supplied TCO to FrozenSupplied. These readouts share the supplied "
        "cameras and each uses a scale from its own predicted camera trajectory. The contrast assesses the "
        "value of the adapted depth at readout, including this scale estimate.", "",
        "The camera swaps measure effects at readout for the archived depths and these five-view windows. "
        "Stride changes both the baseline and the four source images. This is a post-hoc analysis of the earlier "
        "spacing panels, with the swap analysis defined before running the CPU rescoring. The analysis uses "
        "four historically exposed recordings and one seed. The replay used CPU and $0 in rented compute.", "",
        "[Registered analysis plan](../../docs/TCO_SPACING_CAMERA_SWAPS.md)", "",
    ]
    for raster, panel in report["panels"].items():
        lines.extend(panel_markdown(raster, panel))
    lines.extend(["[Per-window scores, pairwise contrasts, and source hashes](results.json)", ""])
    return "\n".join(lines)


def panel_markdown(raster, panel):
    rows, paired, spacing = panel["windows"], panel["paired"], panel["spacing"]
    lines = [
        f"## {raster.replace('x', ' × ')}", "",
    ]
    for method in METHODS:
        main = next(r for r in paired if r["scope"] == "all" and r["method"] == method
                    and r["reference"] == "FrozenSupplied" and r["arm"] == "both")
        accuracy, completeness = (fmt(main["mean"][k]) for k in METRICS)
        lines.append(f"**{method}, both supplied vs FrozenSupplied.** Mean accuracy gain {accuracy}% and "
                     f"completeness gain {completeness}%. Both errors improved in {main['both_improved']}/"
                     f"{main['n']} scored windows ({main['n']}/{main['expected']} available).")
        lines.append("")
    if raster == "392x518":
        for method in METHODS:
            completed = [f"{r['recording']} at stride {r['stride_frames']}" for r in rows
                         if r["methods"][method]["status"] == "completed"]
            lines.extend([f"{method} pooled available windows include " + ", ".join(completed) + ".", ""])
    lines += [
        "Each error pair is accuracy / completeness. “Either >5% worse” and “both >5% worse” are "
        "counts relative to the named reference. The interaction is the both-supplied gain minus the two "
        "single-swap gains plus the native gain, all measured relative to FrozenSupplied. A positive interaction "
        "means the joint improvement exceeds the sum of the single-swap improvements on that endpoint.", "",
        "| Method | Candidate | Reference | Windows | Mean gain % | Both improved | Accuracy / completeness >5% worse | Either >5% worse | Both >5% worse | Change in FrozenSupplied gain vs native pp | Interaction pp |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in paired:
        if record["scope"] != "all":
            continue
        lines.append(
            f"| {record['method']} | {LABELS[record['arm']]} | {LABELS[record['reference']]} | "
            f"{record['n']}/{record['expected']} | {metric_pair(record['mean'])} | {record['both_improved']} | "
            f"{metric_pair(record['worsened_over_5'], 0)} | {record['either_worsened_over_5']} | "
            f"{record['both_worsened_over_5']} | "
            f"{metric_pair(record['mean_gain_change_from_native_pp']) if record['reference'] == 'native' else '—'} | "
            f"{metric_pair(record['mean_interaction_pp']) if 'mean_interaction_pp' in record else '—'} |"
        )
    lines += [
        "", f"### {raster} gains by stride and recording", "",
        "Values are mean accuracy / completeness gain percentages versus FrozenSupplied. Available / expected "
        "windows are shared by all four arms in each row.", "",
        "| Stratum | Method | Windows | Native | Supplied K | Supplied poses | Both supplied |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    groups = {}
    for record in paired:
        if record["scope"] != "all" and record["reference"] == "FrozenSupplied":
            key = (record["scope"], record["item"], record["method"], record["n"], record["expected"])
            groups.setdefault(key, {})[record["arm"]] = metric_pair(record["mean"])
    for (scope, item, method, n, expected), arms in groups.items():
        label = f"Stride {item}" if scope == "stride" else item
        lines.append(f"| {label} | {method} | {n}/{expected} | " + " | ".join(arms[a] for a in ARMS) + " |")
    lines += [
        "", f"### {raster} paired spacing changes", "",
        "Each recording contributes the wider-minus-short difference in gain relative to FrozenSupplied. "
        "Means give equal weight to recordings scored at both spacings. Values are in percentage points.", "",
        "| Method | Stride contrast | Arm | Room pairs | Mean delta pp |",
        "|---|---|---|---:|---:|",
    ]
    for record in spacing:
        lines.append(f"| {record['method']} | {record['long_stride_frames']} − {record['short_stride_frames']} | "
                     f"{LABELS[record['arm']]} | {record['n']}/{record['expected']} | "
                     f"{metric_pair(record['mean_delta_pp'])} |")
    lines += [
        "", f"### {raster} native and FrozenSupplied replay", "",
        "The CPU unprojection of each adapted native and both-supplied corner was checked against its archived "
        "point map. The scorer used the verified archived maps for those two corners. The JSON records the "
        "reconstruction differences, per-source scale and source identities.", "",
        "| Method | Scored windows | Maximum absolute accuracy / completeness difference from archive (mm) | Maximum absolute native / both-supplied point-map difference |",
        "|---|---:|---:|---:|",
    ]
    for method, replay in panel["replay_checks"].items():
        geometry = replay.get("max_abs_geometry_difference")
        corner = " / ".join(f"{v:.2e}" for v in geometry.values()) if geometry else "—"
        delta = " / ".join(f"{replay['max_abs_mm'][k]:.2e}" for k in METRICS)
        lines.append(f"| {method} | {replay['n']} | {delta} | {corner} |")
    lines += [
        "", f"### {raster} window gains and censoring", "",
        "Values are paired accuracy / completeness gain percentages versus FrozenSupplied. Absolute errors for "
        "every available arm are in the accompanying JSON.", "",
        "| Recording | Stride | Method | Outcome | Native | Supplied K | Supplied poses | Both supplied |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for window in rows:
        for method, record in window["methods"].items():
            values = record.get("gain_pct", {})
            cells = [metric_pair(values[f"{a}_vs_FrozenSupplied"]) if values else "—" for a in ARMS]
            lines.append(f"| {window['recording']} | {window['stride_frames']} | {method} | {record['status']} | "
                         + " | ".join(cells) + " |")
    counts = Counter((a["method"], a["window_id"]) for a in panel["timeouts"])
    if counts:
        lines += [
            "", f"{sum(counts.values())} original GPU watchdog timeout attempts across {len(counts)} physical jobs. "
            "A timeout carries no geometry score. The last logged step is zero-based and was printed before "
            "backward and Adam. A later completion, if any, remains eligible.", "",
            "| Recording | Stride | Method | Attempt | Budget s | Last logged step |",
            "|---|---:|---|---|---:|---:|",
        ]
        for a in panel["timeouts"]:
            step = a.get("last_logged_step")
            lines.append(f"| {a['recording']} | {a['stride_frames']} | {a['method']} | {a['attempt']} | "
                         f"{fmt(a.get('budget_seconds'), 0)} | {'—' if step is None else step} |")
    else:
        lines += ["", "The original GPU ledger has no timeouts."]
    return lines + [""]


def plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    props = [("Accuracy", "#0072B2", "o", -.09), ("Completeness", "#D55E00", "D", .09)]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), dpi=165, sharex="row", sharey=True)
    fig.subplots_adjust(left=.192, right=.967, bottom=.17, top=.79, hspace=.48, wspace=.15)
    fig.text(.065, .945, "Camera swaps on archived TCO depth", fontsize=20, weight="bold", color="#1E2B34")
    fig.text(.065, .897, "Mean paired gain versus FrozenSupplied. Higher is better.",
             fontsize=11, color="#455762")
    handles = []
    for row, (raster, panel) in enumerate(report["panels"].items()):
        values = [value for record in panel["paired"] if record["scope"] == "all"
                  and record["reference"] == "FrozenSupplied" for value in record["mean"].values()]
        low, high = min(0, *values), max(0, *values)
        padding = (high - low) * .10
        axes[row, 0].set_xlim(low - padding, high + padding)
        for column, method in enumerate(METHODS):
            axis = axes[row, column]
            pooled = {r["arm"]: r for r in panel["paired"] if r["scope"] == "all"
                      and r["method"] == method and r["reference"] == "FrozenSupplied"}
            count = pooled["native"]
            axis.set_title(f"{raster.replace('x', ' × ')}  ·  {method}  ·  {count['n']}/{count['expected']} windows",
                           fontsize=11, loc="left", pad=9, weight="bold")
            axis.set_yticks(range(len(ARMS)), [LABELS[a] for a in ARMS])
            axis.set_ylim(len(ARMS) - .55, -.45)
            axis.set_axisbelow(True)
            axis.axvline(0, color="#435460", linewidth=1, zorder=2)
            axis.grid(axis="x", color="#e1e7eb", linewidth=.8, zorder=0)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:+g}"))
            axis.tick_params(length=0, pad=6, labelsize=9)
            axis.spines[["top", "left", "right", "bottom"]].set_visible(False)
            for key, (label, color, marker, dy) in zip(METRICS, props):
                points = axis.scatter([pooled[a]["mean"][key] for a in ARMS],
                                      [i + dy for i in range(len(ARMS))],
                                      color=color, marker=marker, s=35, label=label, zorder=3)
                if row == column == 0:
                    handles.append(points)
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.974, .893), ncol=2, frameon=False)
    fig.text(.568, .096, "Relative error reduction (%)", ha="center", fontsize=11, color="#1E2B34")
    fig.text(.065, .042, "The horizontal scale differs by raster. 224 × 294 uses all windows. 392 × 518 uses available windows only.",
             fontsize=9, color="#455762")
    fig.savefig(output, facecolor="white", metadata={"CPU score rows SHA-256": report["cpu_score_rows_sha256"]})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=PRIVATE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--plot", action="store_true", help="Render the pooled gains figure with matplotlib")
    args = parser.parse_args()
    archive, replay_hash = load(args.rows)
    report = {"cpu_score_rows_sha256": replay_hash, "swap_registration_sha256": sha256(REGISTRATION.read_bytes()).hexdigest(),
              "rental_compute_usd": 0, "panels": {}}
    for raster, path in PANELS.items():
        source, source_hash = load(path)
        windows, timeouts = panel_rows(raster, source, source_hash, archive["panels"][raster])
        expected = (12, 12, 0) if raster == "224x294" else (7, 3, 14)
        completed = tuple(sum(w["methods"][m]["status"] == "completed" for w in windows) for m in METHODS)
        require(len(windows) == 12 and (*completed, len(timeouts)) == expected,
                f"The archived completion and timeout roster differs from the registered {raster} panel")
        report["panels"][raster] = dict(
            windows=windows, timeouts=timeouts, attempts=source["attempts"], source_results_sha256=source_hash,
            input_manifest_sha256=source["input_manifest_sha256"],
            registration_sha256=source["registration_sha256"],
            replay_checks=replay_checks(windows), **panel_summary(windows),
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    document = markdown(report)
    if args.plot:
        plot(report, args.output / "paired_camera_swap_gains.png")
        document += "\n[Pooled camera-swap gains](paired_camera_swap_gains.png)\n"
    (args.output / "RESULTS.md").write_text(document, encoding="utf-8")
    print(args.output / "RESULTS.md")


if __name__ == "__main__":
    main()
