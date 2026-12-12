"""Summarize paired error and factorial effects for the fresh focal roster."""
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import mean

from score_tco_fresh_focal import ARMS, BASE, METHODS, METRICS, RASTERS
from score_tco_spacing_3080 import require
from tco_final_ln_protocol import read, seal


CONTRASTS = {
    "focal_given_native_principal_point": (ARMS[1], ARMS[0]),
    "principal_point_given_native_focal": (ARMS[2], ARMS[0]),
    "principal_point_given_supplied_focal": (ARMS[3], ARMS[1]),
    "focal_given_supplied_principal_point": (ARMS[3], ARMS[2]),
}
LABELS = dict(zip(METHODS, ("FrozenSupplied", "TCO40 native", "TCO40 focal only",
                             "TCO40 principal point only", "TCO40 both")))


def paired_row(row):
    values = row["metrics"]
    ratios = {
        name: {key: 100 * (1 - values[name][key] / values[BASE][key]) for key in METRICS}
        for name in METHODS
    } if row["paired"] else {}
    return dict(row, improvement_percent=ratios)


def paired_errors(rows):
    paired = [row for row in rows if row["paired"]]
    result = dict(registered=len(rows), paired=len(paired))
    if not paired:
        return result
    result["methods"] = {}
    for name in METHODS:
        percentages = [row["improvement_percent"][name] for row in paired]
        result["methods"][name] = dict(
            mean_error_mm={key: mean(row["metrics"][name][key] for row in paired) for key in METRICS},
            mean_improvement_percent={key: mean(r[key] for r in percentages) for key in METRICS},
            improved={key: sum(r[key] > 0 for r in percentages) for key in METRICS},
            improved_both=sum(all(r[key] > 0 for key in METRICS) for r in percentages),
            worsened_more_than_five_percent={key: sum(r[key] < -5 for r in percentages) for key in METRICS},
            worsened_more_than_five_percent_either=sum(any(r[key] < -5 for key in METRICS) for r in percentages),
        )
    result["contrasts"] = {}
    for name, (treatment, control) in CONTRASTS.items():
        result["contrasts"][name] = {
            key: dict(
                mean_reduction_mm=mean(
                    row["metrics"][control][key] - row["metrics"][treatment][key] for row in paired),
                mean_improvement_points=mean(
                    row["improvement_percent"][treatment][key] - row["improvement_percent"][control][key]
                    for row in paired),
                reduced=sum(row["metrics"][treatment][key] < row["metrics"][control][key] for row in paired),
            )
            for key in METRICS
        }
    return result


def by_window_field(rows, field):
    key = lambda row: row["window"][field]
    return {str(value): paired_errors(list(group)) for value, group in groupby(sorted(rows, key=key), key=key)}


def room_balanced(room_results):
    rooms = [room for room in room_results.values() if room["paired"]]
    if not rooms:
        return {}
    return {
        name: {
            key: {
                metric: mean(room["methods"][name][key][metric] for room in rooms)
                for metric in METRICS
            }
            for key in ("mean_error_mm", "mean_improvement_percent")
        }
        for name in METHODS
    }


def summarize(rows):
    panels = {}
    for panel, raster in RASTERS.items():
        subset = [row for row in rows if row["window"]["raster"] == raster]
        audits = [row["audit"]["factorial"] for row in subset if "factorial" in row["audit"]]
        calibration = [row["audit"]["calibration"] for row in subset]
        shifts = sorted({tuple(xy) for audit in calibration
                         for xy in audit["principal_point_shift_from_decoder_center_xy_px"]})
        norms = sorted({n for audit in calibration for n in audit["principal_point_shift_lengths_px"]})
        focal_ratios = [xy for audit in audits for xy in audit["focal_length_change_xy_percent"]]
        recordings = by_window_field(subset, "recording")
        panels[panel] = dict(equal_window=paired_errors(subset), by_recording=recordings,
                             room_balanced=room_balanced(recordings), by_stride=by_window_field(subset, "stride_frames"),
                             endpoint_status={source: dict(Counter(row["input_status"][source] for row in subset))
                                              for source in ("FrozenVGGT", "TCO40")},
                             recorded_intrinsics=dict(
                                 adapted_windows=len(audits), calibration_windows=len(calibration),
                                 principal_point_shifts_xy_px=[list(xy) for xy in shifts],
                                 principal_point_shift_lengths_px=norms,
                                 supplied_vs_native_focal_change_percent=[
                                     dict(min=min(axis), max=max(axis), mean=mean(axis)) for axis in zip(*focal_ratios)
                                 ],
                             ))
    paired_sets = [{row["window"]["id"] for row in rows if row["window"]["raster"] == raster and row["paired"]}
                   for raster in RASTERS.values()]
    shared = sorted(set.intersection(*paired_sets))
    shared_results = {}
    for panel, raster in RASTERS.items():
        matched = [r for r in rows if r["window"]["raster"] == raster and r["window"]["id"] in shared]
        shared_results[panel] = paired_errors(matched)
    for identifier in shared:
        windows = [r["window"]["frames"] for r in rows if r["window"]["id"] == identifier]
        require(windows[0] == windows[1], f"Cross-raster pairing changes source frames: {identifier}")
    return dict(by_raster=panels, shared_completed_windows=shared, shared_window_results=shared_results)


def show_pair(values, spec="+.2f"):
    return " / ".join(format(values[key], spec) for key in METRICS)


def display_panel(lines, raster, data, rows):
    panel = data["equal_window"]
    lines.extend([f"## {raster.replace('x', ' × ')}", "",
                  f"**{panel['paired']}/{panel['registered']}** windows completed all five readouts.", ""])
    for source, counts in data["endpoint_status"].items():
        status = ", ".join(f"{n} {label}" for label, n in sorted(counts.items()))
        lines.append(f"- {source} had {status}.")
    lines.append("")
    intr = data["recorded_intrinsics"]
    if intr["calibration_windows"]:
        shifts = ", ".join(f"({x:+.6f}, {y:+.6f})" for x, y in intr["principal_point_shifts_xy_px"])
        lengths = ", ".join(f"{n:.6f}" for n in intr["principal_point_shift_lengths_px"])
        lines.extend([f"The supplied principal point differs from the decoder's raster center by {shifts} px in (x, y), "
                      f"or {lengths} px in magnitude, across {intr['calibration_windows']} input windows.", ""])
    if intr["adapted_windows"]:
        fx, fy = intr["supplied_vs_native_focal_change_percent"]
        lines.extend([f"Across views, supplied focal-length changes ranged from {fx['min']:+.2f}% to {fx['max']:+.2f}% "
                      f"for fx and {fy['min']:+.2f}% to {fy['max']:+.2f}% for fy.", ""])
    if panel["paired"]:
        lines.extend(["| Readout | Mean error mm | Mean gain vs FrozenSupplied % | Improved both | >5% worse on either |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for name in METHODS:
            value = panel["methods"][name]
            lines.append(f"| {LABELS[name]} | {show_pair(value['mean_error_mm'], '.2f')} | "
                         f"{show_pair(value['mean_improvement_percent'])} | "
                         f"{value['improved_both']}/{panel['paired']} | "
                         f"{value['worsened_more_than_five_percent_either']}/{panel['paired']} |")
        lines.extend(["", "| Substitution on the same adapted depth and pose | Error reduction mm | Gain difference pp |",
                      "| --- | ---: | ---: |"])
        for name, desc in zip(CONTRASTS, ("Add focal lengths to native", "Add principal point to native",
                                          "Add principal point to focal only", "Add focal lengths to principal point only")):
            effect = panel["contrasts"][name]
            delta = {key: effect[key]["mean_reduction_mm"] for key in METRICS}
            pp = {key: effect[key]["mean_improvement_points"] for key in METRICS}
            lines.append(f"| {desc} | {show_pair(delta, '+.4f')} | {show_pair(pp, '+.4f')} |")
        lines.append("")

    lines.extend(["| Recording or stride | Paired | Native gain % | Focal only gain % | Principal point only gain % | "
                  "Both gain % | Both minus focal pp |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for prefix, groups in (("", data["by_recording"]), ("Stride ", data["by_stride"])):
        for label, value in groups.items():
            cells = [show_pair(value["methods"][name]["mean_improvement_percent"]) if value["paired"] else "—"
                     for name in ARMS]
            if value["paired"]:
                contrast = value["contrasts"]["principal_point_given_supplied_focal"]
                cells.append(show_pair({key: contrast[key]["mean_improvement_points"] for key in METRICS}, "+.4f"))
            else:
                cells.append("—")
            lines.append(f"| {prefix}{label} | {value['paired']}/{value['registered']} | " + " | ".join(cells) + " |")
    room_results = data["room_balanced"]
    if room_results:
        cells = " | ".join(show_pair(room_results[name]["mean_improvement_percent"]) for name in ARMS)
        recordings = sum(value["paired"] > 0 for value in data["by_recording"].values())
        effect = {key: room_results[ARMS[3]]["mean_improvement_percent"][key] -
                  room_results[ARMS[1]]["mean_improvement_percent"][key] for key in METRICS}
        lines.append(f"| Equal-room mean | {recordings}/{len(data['by_recording'])} rooms | "
                     f"{cells} | {show_pair(effect, '+.4f')} |")
    lines.extend(["", "| Recording / stride | Frozen supplied mm | Native mm (% gain) | Focal only mm (% gain) | "
                      "Principal point only mm (% gain) | Both mm (% gain) |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in rows:
        window = row["window"]
        cells = []
        for name in METHODS:
            if name not in row["metrics"]:
                source = "FrozenVGGT" if name == BASE else "TCO40"
                cells.append(row["input_status"][source])
                continue
            error = show_pair(row["metrics"][name], ".2f")
            improvement = row["improvement_percent"].get(name)
            cells.append(f"{error} ({show_pair(improvement)})" if name != BASE and improvement else error)
        lines.append(f"| {window['recording']} / {window['stride_frames']} | " + " | ".join(cells) + " |")
    lines.append("")


def markdown(results):
    summary, rows = results["summary"], results["rows"]
    lines = [
        "# Fresh TCO40 focal-length and principal-point substitutions",
        "",
        "The study uses 12 five-view windows from six Microsoft 7-Scenes recordings. The same original frames "
        "appear at both rasters. Each adapted arm uses the saved TCO40 axial depth, predicted pose and depth "
        "scale, with only the specified intrinsics changed at projection. FrozenSupplied projects frozen VGGT "
        "depth with supplied intrinsics, supplied poses and the registered camera-derived scale.",
        "",
        "Paired values show accuracy / completeness. Errors are in mm and lower is better. Gains average "
        "the within-window percentage error reduction from the matching FrozenSupplied result. "
        "The scorer uses the same GT-valid support for every method, with Umeyama alignment followed by rigid "
        "ICP and directed nearest-neighbor distances. Percentage-point contrasts use the same frozen denominator.",
        "",
    ]
    for raster in RASTERS:
        panel = summary["by_raster"][raster]["equal_window"]
        if not panel["paired"]:
            continue
        gain = show_pair(panel["methods"][ARMS[1]]["mean_improvement_percent"])
        increment = panel["contrasts"]["principal_point_given_supplied_focal"]
        increment_pp = show_pair({key: increment[key]["mean_improvement_points"] for key in METRICS}, "+.4f")
        lines.append(f"- At {raster.replace('x', ' × ')}, focal only averaged **{gain}%** vs FrozenSupplied "
                     f"over {panel['paired']}/{panel['registered']} paired windows. Adding the principal point "
                     f"changed the gains by **{increment_pp} percentage points**.")
    lines.append("")
    for panel, raster in RASTERS.items():
        display_panel(lines, panel, summary["by_raster"][panel], [r for r in rows if r["window"]["raster"] == raster])
    matched = summary["shared_completed_windows"]
    lines.extend(["## Shared windows across rasters", "",
                  f"Both rasters completed all five readouts on {len(matched)}/12 shared source windows. "
                  "Any differences between rasters are descriptive because raster size changes both the model input and evaluation support.", ""])
    if matched:
        lines.extend(["| Raster | Native gain % | Focal only gain % | Principal point only gain % | Both gain % |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for panel, data in summary["shared_window_results"].items():
            cells = [show_pair(data["methods"][name]["mean_improvement_percent"]) for name in ARMS]
            lines.append(f"| {panel.replace('x', ' × ')} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["VGGT fixes the principal point at the raster center. The nominal 7-Scenes calibration uses a common "
                  "principal point across these recordings, so this arm tests the effect of a small, fixed offset at each "
                  "raster. Six rooms and one optimizer seed limit generalization.", ""])
    return "\n".join(lines)


def publish(plan, score_dir, output):
    rows = []
    for task in plan["tasks"]:
        job = task["window"]
        raster = "x".join(map(str, job["raster"]))
        cached = read(score_dir / f"{raster}_{job['id']}.json")
        require(cached["task"] == task, f"Score cache differs from frozen plan: {raster}/{job['id']}")
        rows.append(paired_row(cached["result"]))
    result = dict(registration_sha256=plan["registration_sha256"], sources=plan["sources"],
                  prediction_seal_sha256=plan["prediction_seal_sha256"],
                  rows=rows, summary=summarize(rows), rental_compute_usd=0)
    seal(output / "factorial_results.json", result)
    target = Path(output) / "factorial_report.md"
    payload = markdown(result).encode("utf-8")
    if target.is_file():
        require(target.read_bytes() == payload, f"Existing report differs from regenerated results: {target}")
    else:
        with target.open("xb") as stream:
            stream.write(payload)
