"""Plot paired 7-Scenes quality deltas from the official measurement reducer."""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from report_tco_official_7scenes import FRAMES, PRIVATE, PUBLIC, collect, matched, read


UPDATES = (10, 40)
METRICS = (("Acc-mean", "Accuracy error", "#195994", "o", -0.16),
           ("Comp-mean", "Completeness error", "#ac442d", "D", 0.16))
TIMEOUT = "Timeout"
OOM = "OOM"


def unavailable(rows):
    by_attempt = {}
    for row in rows:
        by_attempt.setdefault(row["attempt"], {})[row["arm"]] = row
    if not by_attempt:
        return "Pending"
    newest = by_attempt[max(by_attempt)]
    counts = {row["status"] for row in newest.values()}
    failures = counts - {"completed"}
    if failures:
        labels = {"oom": OOM, "timeout": TIMEOUT}
        return " / ".join(dict.fromkeys(labels.get(reason, "Failed") for reason in sorted(failures)))
    if len(newest) == 2:
        return "Awaiting score"
    return "One arm pending"


def plot(rows, destination):
    names = list(read(FRAMES))
    y = {name: index for index, name in enumerate(names)}
    series = {steps: matched(rows, steps, allow_retry=True) for steps in UPDATES}
    data = {}
    for pairs in series.values():
        for baseline, packed in pairs:
            changes = []
            for key, *_ in METRICS:
                a, b = baseline["metrics"][key], packed["metrics"][key]
                if not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b < 0:
                    raise ValueError(f"Invalid error for {baseline['sequence']}: {key}")
                changes.append(100 * (b / a - 1))
            data[baseline["steps"], baseline["sequence"]] = tuple(changes)

    values = [value for changes in data.values() for value in changes]
    low, high = min(-5, *values) if values else -5, max(9, *values) if values else 9
    pad = (high - low) * 0.06
    fig = plt.figure(figsize=(10.2, 6.8))
    grid = fig.add_gridspec(1, 4, width_ratios=(3.3, 1.35, 3.3, 1.35), wspace=0.13,
                           left=0.19, right=0.98, top=0.84, bottom=0.135)
    first = None
    for index, steps in enumerate(UPDATES):
        axis = fig.add_subplot(grid[index * 2], sharey=first)
        state = fig.add_subplot(grid[index * 2 + 1], sharey=axis)
        if first is None:
            first = axis
        axis.set_title(f"{steps} updates  ·  {len(series[steps])}/{len(names)} scored pairs", loc="left",
                       fontsize=11, fontweight="bold", pad=11)
        state.set_title("Pair unavailable", loc="left", fontsize=8, color="#59636e", pad=11)
        axis.set_xlim(low - pad, high + pad)
        axis.set_ylim(len(names) - 0.5, -0.5)
        axis.set_yticks(range(len(names)))
        axis.set_yticklabels(names, fontsize=8.5)
        axis.tick_params(axis="y", length=0, labelleft=index == 0, pad=8)
        axis.tick_params(axis="x", labelsize=8.5, color="#9aa4ae")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=None))
        axis.axvline(0, color="#778592", linewidth=0.8, zorder=1)
        axis.axvline(5, color="#4d5055", linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)
        for spine in ("top", "left", "right"):
            axis.spines[spine].set_visible(False)
        axis.spines["bottom"].set_color("#c8d0d8")
        state.set_xlim(0, 1)
        state.set_xticks([])
        state.tick_params(axis="y", left=False, labelleft=False)
        for spine in state.spines.values():
            spine.set_visible(False)
        for name, line in y.items():
            if line and name.split("/")[0] != names[line - 1].split("/")[0]:
                for panel in (axis, state):
                    panel.axhline(line - 0.5, color="#dce2e7", linewidth=0.65, zorder=0)
            changes = data.get((steps, name))
            if changes is None:
                status = unavailable([row for row in rows if row["steps"] == steps and row["sequence"] == name])
                state.text(0, line, status, va="center", color="#59636e", fontsize=7.6,
                           fontweight="medium" if status in (TIMEOUT, OOM) else "normal")
                continue
            for value, (_, _, color, marker, offset) in zip(changes, METRICS):
                axis.scatter(value, line + offset, marker=marker, color=color, s=27, linewidths=0,
                             zorder=3)

    fig.text(0.19, 0.958, "Reconstruction quality on the official 7-Scenes split", fontsize=15,
             fontweight="bold", ha="left")
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", label=label, markersize=5.5)
               for _, label, color, marker, _ in METRICS]
    handles.append(Line2D([], [], color="#4d5055", linewidth=1.1, linestyle=(0, (4, 3)), label="+5% margin"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.18, 0.938), ncol=3,
               fontsize=9, frameon=False, handletextpad=0.55, columnspacing=1.6)
    fig.text(0.51, 0.067, "Error change relative to standard TCO  ·  Lower is better", ha="center", fontsize=10)
    fig.text(0.51, 0.037, "Earliest scored same-attempt pair per recording. Rows without a pair have no plotted value.",
             ha="center", fontsize=8.4, color="#59636e")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=225, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true", help="Read private in-progress receipts and write a draft figure.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.draft:
        output = args.out or PRIVATE / "quality_pairs_draft.png"
        if output.resolve().is_relative_to(PUBLIC.resolve()):
            parser.error("Draft figures must stay outside public results")
        rows = collect()
    else:
        output = args.out or PUBLIC / "quality_pairs.png"
        rows = read(PUBLIC / "measurements.json")
        expected = {(steps, seq, f"{arm}{steps}") for steps in UPDATES for seq in read(FRAMES)
                    for arm in ("TCO", "PackedStorage")}
        first_pass = {(row["steps"], row["sequence"], row["arm"]) for row in rows if row["attempt"] == "attempt01"}
        if first_pass != expected or any(row["status"] == "completed" and "metrics" not in row for row in rows):
            parser.error("Final figure requires all first-pass receipts and scores for all completed deployments")
    plot(rows, output)


if __name__ == "__main__":
    main()
