"""Plot the recording-paired gains from the final scored spacing report."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator


PUBLIC = Path(__file__).resolve().parents[1] / "results/tco_matched_spacing_v1"
ENDPOINTS = {
    "accuracy_mm": "Surface accuracy",
    "completeness_mm": "Surface completeness",
    "median_absolute_log_shape_error": "Center depth shape",
}
METHODS = {"TCO10": ("--", "o"), "TCO40": ("-", "s")}
RECORDINGS = {
    "office/seq-07": ("Office 07", "#0072B2"),
    "pumpkin/seq-01": ("Pumpkin 01", "#D55E00"),
    "redkitchen/seq-03": ("Red Kitchen 03", "#9566A7"),
    "stairs/seq-01": ("Stairs 01", "#008869"),
}
STRIDE_LABELS = {4: "Short\n4 frames", 20: "Medium\n20 frames", 80: "Long\n80 frames"}
TERMINAL = {"completed", "timeout", "oom", "late", "method_error"}


def final_gains(report):
    if len(report["rows"]) != 48 or any(row["status"] not in TERMINAL for row in report["rows"]):
        raise ValueError("The figure requires the final scored 48-row report.")
    if any(row["status"] == "completed" and not row.get("score_sha256") for row in report["rows"]):
        raise ValueError("The figure requires sealed scores from all completed runs.")
    selected = [row for row in report["analysis"]["gains"]
                if row["reference"] == "FrozenSupplied" and row["candidate"] in METHODS]
    gains = {(row["metric"], row["candidate"], row["stride_frames"]): row["recordings"] for row in selected}
    expected = {(endpoint, method, stride) for endpoint in ENDPOINTS for method in METHODS for stride in STRIDE_LABELS}
    if len(selected) != len(gains) or set(gains) != expected or any(set(v) != set(RECORDINGS) for v in gains.values()):
        raise ValueError("Endpoint, horizon, stride, or recording differs from the registered panel.")
    return gains


def plot(gains, output, report_sha256, raster=None):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#1E2B34",
                         "axes.labelcolor": "#1E2B34", "xtick.color": "#293641", "ytick.color": "#293641"})
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 4.1), dpi=190)
    fig.subplots_adjust(left=.103, right=.977, top=.75, bottom=.27, wspace=.39)
    fig.text(.094, .94, "TCO gains across five-view frame spacing", fontsize=17, weight="bold")
    subtitle = "Paired against frozen VGGT depth placed with supplied cameras"
    if raster == [224, 294]:
        subtitle += " · 224 × 294 sensitivity panel"
    fig.text(.094, .878, subtitle, fontsize=10, color="#455762")
    for axis, (endpoint, title) in zip(axes, ENDPOINTS.items()):
        axis.set_title(title, loc="left", weight="bold", pad=9, fontsize=11)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e3e9eb", linewidth=.8)
        axis.axhline(0, color="#5c6b73", linewidth=1.1, zorder=1)
        available = {method: 0 for method in METHODS}
        for recording, (_, color) in RECORDINGS.items():
            for method, (style, marker) in METHODS.items():
                values = [gains[endpoint, method, stride][recording] for stride in STRIDE_LABELS]
                available[method] += sum(value is not None for value in values)
                axis.plot(range(3), values, color=color, linestyle=style, marker=marker, linewidth=1.55,
                          markersize=4, markerfacecolor="white" if method == "TCO10" else color,
                          markeredgewidth=1.15, zorder=2)
        if not any(available.values()):
            axis.set_yticks([0])
            axis.set_ylim(-10, 10)
            axis.text(.5, .66, "No paired scores", transform=axis.transAxes, ha="center", color="#455762")
        else:
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.set_xticks(range(3), list(STRIDE_LABELS.values()))
        axis.set_xlim(-.16, 2.16)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if value == 0 else f"{value:+g}"))
        axis.tick_params(length=0, pad=5)
        axis.spines[["top", "left", "right", "bottom"]].set_visible(False)
    axes[0].set_ylabel("Relative error reduction (%)", labelpad=11)
    legend = [Line2D([], [], color=color, linewidth=2.5, label=label) for label, color in RECORDINGS.values()]
    legend += [Line2D([], [], color="#293641", linestyle=style, marker=marker, markersize=4,
                      markerfacecolor="white" if method == "TCO10" else "#293641", label=method)
               for method, (style, marker) in METHODS.items()]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.087, .105), ncol=6, frameon=False,
               handlelength=2.05, columnspacing=1.5, fontsize=9)
    no_pairs = [method for method in METHODS if all(value is None
                for (_, candidate, _), recordings in gains.items() if candidate == method
                for value in recordings.values())]
    footer = "Higher values indicate lower error. Gaps indicate unavailable paired scores."
    if no_pairs:
        footer += f" No pairs for {' or '.join(no_pairs)}."
    fig.text(.094, .043, footer,
             fontsize=9, color="#455762")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white", metadata={"Source report SHA-256": report_sha256})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=PUBLIC / "results.json")
    parser.add_argument("--output", type=Path, default=PUBLIC / "paired_spacing_gains.png")
    args = parser.parse_args()
    data = args.report.read_bytes()
    report = json.loads(data)
    plot(final_gains(report), args.output, hashlib.sha256(data).hexdigest(), report.get("raster_hw"))


if __name__ == "__main__":
    main()
