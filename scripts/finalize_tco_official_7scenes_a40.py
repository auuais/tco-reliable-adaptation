"""Independently check final A40 aggregates and draw the per-recording comparisons."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results/tco_official_7scenes_a40_v1"
FRAMES = REPO / "manifests/sevenscenes_full_kf200.json"
INPUTS = REPO / "results/tco_official_7scenes_v1/input_audit.json"
PASS_ORDER = ("attempt01", "attempt02")
METRICS = (("Acc-mean", "accuracy_mm", "Accuracy", "#275b89", "o", -0.15),
           ("Comp-mean", "completeness_mm", "Completeness", "#a43f21", "D", 0.15))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_scores(root, rows, frames):
    input_audit = read(INPUTS)
    pins = {r["sequence"]: r for r in input_audit["sequences"]}
    for row in rows:
        seq = row["sequence"]
        if row["frames"] != frames[seq] or row["input_file_sha256"] != pins[seq]["model_sha256"]:
            raise ValueError(f"Changed official model inputs: {seq} {row['arm']}")
        if row["status"] != "completed":
            continue
        path = root / row["score_file"]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Score is outside the A40 release: {path}")
        source = path.read_bytes()
        score = json.loads(source)
        if (sha256(source).hexdigest() != row["score_sha256"]
                or row["ground_truth_sha256"] != pins[seq]["gt_sha256"]
                or score["registration"]["gt_support_per_view"] != [f["valid_pixels"] for f in pins[seq]["frames"]]
                or any(score[key] != row[key] for key in ("sequence", "frames", "arm", "steps", "seed", "attempt",
                                                         "metrics", "ground_truth_sha256", "predictions_sha256",
                                                         "completion_receipt_sha256", "execution_profile"))
                or score["distance_unit"] != "m" or score["upstream_revision"] != input_audit["upstream_tco_commit"]):
            raise ValueError(f"Changed released score: {path}")


def get_pairs(rows, frames, steps, attempts):
    by_record = {(r["sequence"], r["arm"], r["attempt"]): r for r in rows if r["steps"] == steps}
    pairs = {}
    for seq in frames:
        for attempt in attempts:
            standard = by_record.get((seq, f"TCO{steps}", attempt), {})
            packed = by_record.get((seq, f"PackedStorage{steps}", attempt), {})
            if "metrics" in standard and "metrics" in packed:
                pairs[seq] = standard, packed
                break
    return pairs


def audit_pairs(pairs, expected):
    if (len(pairs) != expected["n"] or (pairs and list(pairs) != expected["sequences"])):
        raise ValueError("Published and audited pair selection differ")
    audited = {"n": len(pairs), "selected_attempts": {seq: a["attempt"] for seq, (a, _) in pairs.items()}}
    if not pairs:
        return audited
    for metric, name, *_ in METRICS:
        standard = {seq: a["metrics"][metric] for seq, (a, _) in pairs.items()}
        packed = {seq: b["metrics"][metric] for seq, (_, b) in pairs.items()}
        if any(not math.isfinite(x) or x <= 0 for x in (*standard.values(), *packed.values())):
            raise ValueError(f"Nonpositive or nonfinite official error: {metric}")
        delta = {seq: packed[seq] - standard[seq] for seq in pairs}
        sum_tco = math.fsum(standard.values())
        change = 100 * math.fsum(delta.values()) / sum_tco
        if not math.isclose(change, expected[name]["change_pct"], abs_tol=1e-10):
            raise ValueError(f"Published and audited mean difference disagree: {metric}")
        metric_audit = dict(tco_mean_mm=1000 * sum_tco / len(pairs),
                            packed_mean_mm=1000 * math.fsum(packed.values()) / len(pairs), change_pct=change)
        largest = max(delta, key=delta.get)
        if delta[largest] > 0 and len(delta) > 1:
            keep = [seq for seq in pairs if seq != largest]
            metric_audit["secondary_without_largest_increase"] = dict(
                removed_sequence=largest, removed_increase_mm=1000 * delta[largest],
                removed_increase_pct=100 * delta[largest] / standard[largest],
                n=len(keep), change_pct=100 * math.fsum(delta[seq] for seq in keep)
                / math.fsum(standard[seq] for seq in keep),
            )
        audited[name] = metric_audit
    for key, name in (("scene_seconds", "warm_s"), ("cold_seconds", "cold_s"),
                      ("peak_allocated", "peak_mib"), ("peak_reserved", "reserved_mib")):
        ratio = math.exp(math.fsum(math.log(b[key]) - math.log(a[key]) for a, b in pairs.values()) / len(pairs))
        if not math.isclose(ratio, expected[name]["paired_ratio"], abs_tol=1e-10):
            raise ValueError(f"Published and audited resource ratio disagree: {name}")
        audited[f"packed_over_tco_{name}"] = ratio
    return audited


def strict_quality(rows, matched_rows, summary):
    result = []
    for strict in rows:
        seq = strict["sequence"]
        comparison = next((c for c in summary["strict_comparisons"] if c["sequence"] == seq), None)
        if comparison is None:
            result.append(dict(sequence=seq, status=strict["status"]))
            continue
        common = next(r for r in matched_rows if r["sequence"] == seq and r["arm"] == "TCO40"
                      and r["attempt"] == comparison["common_attempt"])
        metrics = {}
        for key, name, *_ in METRICS:
            a, b = common["metrics"][key], strict["metrics"][key]
            delta = 1000 * (b - a)
            change = 100 * (b / a - 1)
            metrics[name] = dict(common_mm=1000 * a, strict_mm=1000 * b, difference_mm=delta, change_pct=change,
                                 flagged_abs_5mm_and_20pct=abs(delta) >= 5 and abs(change) >= 20)
        result.append(dict(comparison, metrics=metrics, status=strict["status"]))
    return result


def plot(steps, pairs, frames, rows, limits, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    fig, ax = plt.subplots(figsize=(8.4, 7.3))
    fig.subplots_adjust(top=0.84, bottom=0.135, left=0.26, right=0.94)
    ax.set_xscale("log")
    ax.set_xlim(*limits)
    ax.set_yticks(range(len(frames)))
    ax.set_yticklabels(list(frames), fontsize=9)
    ax.set_ylim(len(frames) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", labelsize=9, color="#a4afba")
    candidates = [0.05, 0.1, 0.2, 0.33, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3, 5, 10, 20]
    ticks = [x for x in candidates if limits[0] <= x <= limits[1]]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}×"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="x", color="#e5eaee", linewidth=0.7)
    ax.axvline(1, color="#828c95", linewidth=1)
    ax.axvline(1.05, color="#252e37", linewidth=1, linestyle=(0, (4, 3)))
    for spine in ("top", "left", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#c8d0d8")
    previous = None
    for y, seq in enumerate(frames):
        room = seq.split("/")[0]
        if previous and room != previous:
            ax.axhline(y - 0.5, color="#dce2e7", linewidth=0.75, zorder=0)
        previous = room
        if seq not in pairs:
            states = {row["status"] for row in rows if row["steps"] == steps and row["sequence"] == seq}
            failures = sorted(states - {"completed"})
            status = ", ".join(failures) if failures else "No matched pair"
            ax.text(0.98, y, status, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=8, color="#59636e")
            continue
        tco, packed = pairs[seq]
        for metric, _, _, color, marker, offset in METRICS:
            ratio = packed["metrics"][metric] / tco["metrics"][metric]
            ax.scatter(ratio, y + offset, c=color, marker=marker, s=30, linewidths=0, zorder=3)
    fig.text(0.26, 0.952, f"7-Scenes reconstruction at {steps} updates", fontsize=15, fontweight="bold")
    fig.text(0.26, 0.916, f"NVIDIA A40  ·  {len(pairs)}/{len(frames)} scored recording pairs", fontsize=10)
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", label=label, markersize=5.5)
               for _, _, label, color, marker, _ in METRICS]
    handles.append(Line2D([], [], color="#252e37", linestyle=(0, (4, 3)), label="+5% margin"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.25, 0.9), ncol=3, fontsize=9, frameon=False)
    fig.text(0.60, 0.074, "PackedStorage error / standard TCO error (log scale)", ha="center", fontsize=10)
    fig.text(0.60, 0.041, "Lower is better. Each point uses the earliest scored same-attempt pair.",
             ha="center", fontsize=8.5, color="#59636e")
    fig.savefig(output, dpi=240, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    root = args.results
    frames = read(FRAMES)
    ledger, summary = read(root / "measurements.json"), read(root / "summary.json")
    measurements, controls = ledger["measurements"], ledger["strict_controls"]
    primary = [r for r in measurements if r["attempt"] == "attempt01"]
    expected = {(seq, steps, f"{arm}{steps}") for seq in frames for steps in (10, 40)
                for arm in ("TCO", "PackedStorage")}
    if (len(primary) != len(expected) or {(r["sequence"], r["steps"], r["arm"]) for r in primary} != expected
            or {r["sequence"] for r in controls} != {"office/seq-07", "stairs/seq-01"}
            or any(r["status"] == "pending" for r in measurements + controls)):
        parser.error("Finalization requires a terminal accounting for all 72 primary cases and both controls")
    verify_scores(root, measurements + controls, frames)
    all_pairs = {h: get_pairs(measurements, frames, h, PASS_ORDER) for h in (10, 40)}
    audit = {str(h): {
        "primary": audit_pairs(get_pairs(measurements, frames, h, PASS_ORDER[:1]), summary["horizons"][str(h)]["primary"]),
        "earliest_complete_pair": audit_pairs(all_pairs[h], summary["horizons"][str(h)]["earliest_complete_pair"]),
    } for h in (10, 40)}
    strict = strict_quality(controls, measurements, summary)
    publication = dict(horizons=audit, strict_controls=strict,
                       scientific_attempt_statuses=dict(Counter(r["status"] for r in measurements + controls)))
    (root / "independent_audit.json").write_text(json.dumps(publication, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
    lines = ["# Secondary quality sensitivity", "",
             "The headline means retain every scored matched recording. For each metric and horizon, the secondary "
             "calculation removes the single largest positive absolute error increase in millimetres and recalculates "
             "the percent difference between the remaining arithmetic means.", "",
             "| Updates | Metric | All matched | Recording removed | Increase, mm | Secondary comparison |",
             "|---:|---|---:|---|---:|---:|"]
    for h, group in audit.items():
        pairs = group["earliest_complete_pair"]
        for _, metric, label, *_ in METRICS:
            entry = pairs.get(metric, {})
            if sensitivity := entry.get("secondary_without_largest_increase"):
                lines.append(f"| {h} | {label} | {entry['change_pct']:+.2f}% ({pairs['n']}) | "
                             f"{sensitivity['removed_sequence']} | {sensitivity['removed_increase_mm']:+.2f} | "
                             f"{sensitivity['change_pct']:+.2f}% ({sensitivity['n']}) |")
    lines.extend(["", "## Strict upstream controls", "",
                  "An absolute change of at least 5 mm and at least 20% is flagged. Differences compare strict "
                  "native TCO40 with its matched retained-taps TCO40 run.", "",
                  "| Recording | Metric | Retained taps, mm | Strict, mm | Difference | Flagged |",
                  "|---|---|---:|---:|---:|:---:|"])
    for control in strict:
        for _, metric, label, *_ in METRICS:
            if entry := control.get("metrics", {}).get(metric):
                flag = "Yes" if entry["flagged_abs_5mm_and_20pct"] else "No"
                lines.append(f"| {control['sequence']} | {label} | {entry['common_mm']:.2f} | "
                             f"{entry['strict_mm']:.2f} | {entry['difference_mm']:+.2f} mm "
                             f"({entry['change_pct']:+.2f}%) | {flag} |")
    (root / "sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ratios = [b["metrics"][key] / a["metrics"][key] for pairs in all_pairs.values()
              for a, b in pairs.values() for key, *_ in METRICS]
    limits = min([0.65, *ratios]) / 1.10, max([1.5, *ratios]) * 1.10
    for steps, pairs in all_pairs.items():
        plot(steps, pairs, frames, measurements, limits, root / f"quality_pairs_{steps}.png")


if __name__ == "__main__":
    main()
