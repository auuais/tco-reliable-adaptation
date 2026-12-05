"""Verify and summarize the public six-seed paired depth-checkpoint study."""
import argparse
from collections import Counter
from math import expm1, log, sqrt
from statistics import mean, stdev

from report_tco_depth_checkpoint_paired import (
    CHECKPOINT, HEADLINES, IDENTITY, METRICS, ROOT, STORAGE, check, digest, json_bytes, metric_checks, read,
    CAP, row, same, sha256, validate_model,
)


STUDY = "tco_frontier_depth_checkpoint_seed_repeat_v1"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
RESULT = ROOT / "results" / STUDY
EVIDENCE = RESULT / "evidence.json"
PILOT = ROOT / "results/tco_frontier_depth_checkpoint_paired_v1/evidence.json"
SEEDS = (17, 117, 1017, 2017, 3017, 4017)
ROOMS = ("courtyard", "office/seq-02")
ARMS = (CHECKPOINT, STORAGE)
ERRORS = ("accuracy_mm", "completeness_mm")
T95 = {1: 6.313751515, 2: 2.919985580, 3: 2.353363435, 4: 2.131846786, 5: 2.015048373}
LIMIT = log(1.05)


def project():
    """Bind every scheduled row to its public registration and latest terminal state."""
    reg = read(REGISTER)
    public = read(RESULT / "rows.json")
    reg_hash = digest(REGISTER)
    check(public["study_sha256"] == reg_hash, "Run ledger does not match the registration")
    evaluation = reg["evaluation"]
    check(reg["seeds"] == list(SEEDS) and reg["rooms"] == list(ROOMS)
          and reg["operational_limit_seconds"] == 210 and reg["teardown_reserve_seconds"] == 30
          and reg["cap_mib"] == 8960 and reg["steps"] == 10 and reg["active_fp32_tensors"] == 384
          and evaluation["primary_readout"] == "supplied" and evaluation["separate_readout"] == "native"
          and evaluation["max_ratio"] == 1.05 and evaluation["endpoints"] == list(ERRORS), "Registered design differs")
    check(digest(ROOT / reg["protocol"]["path"]) == reg["protocol"]["sha256"], "Study protocol changed")
    stamp = read(RESULT / "registration_receipt.json")
    check(stamp["study_sha256"] == reg_hash and stamp["scheduled_jobs"] == 24, "Prelaunch seal differs")
    finish = RESULT / "queue_complete.json"
    if public["complete"]:
        seal = read(finish)
        check(seal["rows_sha256"] == digest(RESULT / "rows.json") and seal["study_sha256"] == reg_hash,
              "Complete queue differs from seal")
    scheduled = {(job["room"], job["seed"], job["arm"]): job for job in reg["jobs"]}
    check(set(scheduled) == {(r, s, a) for r in ROOMS for s in SEEDS for a in ARMS}
          and len(reg["jobs"]) == 24, "Registration changed the six-seed roster")
    check(sorted(j["launch_ordinal"] for j in reg["jobs"]) == list(range(1, 25)),
          "Launch order is not a full permutation")
    for block, seed in enumerate(SEEDS, 1):
        room_order = ROOMS if block % 2 else ROOMS[::-1]
        for room_position, room in enumerate(room_order, 1):
            arms = ARMS[::-1] if (block - 1 + ROOMS.index(room)) % 2 else ARMS
            for arm_position, arm in enumerate(arms, 1):
                job = scheduled[room, seed, arm]
                check((job["seed_block"], job["room_position"], job["arm_position"], job["launch_ordinal"])
                      == (block, room_position, arm_position, (block-1)*4 + (room_position-1)*2 + arm_position),
                      "Counterbalanced order differs")
    available = {r["id"]: r for r in public["rows"]}
    check(len(available) == len(public["rows"]) and set(available) <= {j["id"] for j in scheduled.values()},
          "Duplicate or unregistered row")
    fields = IDENTITY + ("id", "arm", "seed_block", "room_position", "arm_position", "launch_ordinal")
    rows = []
    for job in sorted(scheduled.values(), key=lambda j: j["launch_ordinal"]):
        value = available.get(job["id"])
        projected = {k: job[k] for k in fields}
        if value is None:
            projected["status"] = "missing"
            rows.append(projected)
            continue
        check(same(job, value, fields), f"Receipt identity differs at {job['id']}")
        projected["status"] = value["status"]
        if "terminal" in value:
            terminal = value["terminal"]
            check(sha256(json_bytes(terminal)).hexdigest() == value["terminal_sha256"],
                  f"Terminal seal differs at {job['id']}")
            projected.update(terminal_sha256=value["terminal_sha256"], failure_stage=value.get("failure_stage"),
                             occupied_seconds=terminal["occupied_seconds"], stopped=terminal["stopped"])
        if value["status"] == "completed":
            validate_model(value, reg["runtime"]["worker_runtime"])
            model_fields = ("receipt_sha256", "view_permutations", "cap_mib", "completed_adam_updates", "active_counts",
                            "packed_projections", "adam_state_counts", "allocation_retries", "oom_count")
            projected.update({k: value[k] for k in model_fields})
            projected["resources"] = {}
            for readout in HEADLINES:
                prefix = "supplied_" if readout == "supplied" else ""
                warm = value[prefix + "scene_seconds"]
                allocated, reserved = value[prefix + "peak_allocated"], value[prefix + "peak_reserved"]
                check(warm > 0 and 0 < allocated <= CAP and reserved >= allocated, "Model resource limits differ")
                projected["resources"][readout] = dict(
                    scene_seconds=warm, cold_seconds=value["cold_seconds"] - value["scene_seconds"] + warm,
                    peak_allocated_bytes=allocated, peak_reserved_bytes=reserved)
            if job["arm"] == CHECKPOINT:
                projected["checkpoint_replays"] = value["depth_checkpoint_scopes"]["depth.recompute[0:5]"]
            else:
                projected["depth_paths"] = dict(Counter(t["path"] for t in value["depth_storage_tapes"]))
            if "scores" in value:
                scores = {s["readout"]: s for s in value["scores"]}
                metric_checks(scores, value)
                content = {"rows": value["scores"], "receipt_sha256": value["receipt_sha256"]}
                check(sha256(json_bytes(content)).hexdigest() == value["score_sha256"],
                      f"Score hash differs at {job['id']}")
                keys = tuple(key for _, key, _ in METRICS) + ("valid_points", "emitted_points", "protocol")
                projected.update(score_sha256=value["score_sha256"],
                                 scores={readout: {k: scores[readout][k] for k in keys} for readout in HEADLINES})
        rows.append(projected)
    prior = read(PILOT)
    pilot = []
    for panel in prior["panels"]:
        for field, arm in (("checkpoint", CHECKPOINT), ("fresh_storage", STORAGE)):
            row = panel[field]
            check(same(row, scheduled[panel["room"], 17, arm], IDENTITY), "Prior pilot inputs changed")
            pilot.append({key: row[key] for key in ("room", "arm", "score_sha256", "receipt_sha256", "scores")})
    return dict(study=STUDY, registration_sha256=reg_hash, raw_ledger_sha256=digest(RESULT / "rows.json"),
                completed_queue=public["complete"], rows=rows, prior_seed17=pilot, prior_evidence_sha256=digest(PILOT))


def pair_rows(evidence, field="scores"):
    jobs = {(r["room"], r["seed"], r["arm"]): r for r in evidence["rows"]}
    check(len(jobs) == len(evidence["rows"]) == 24, "Portable roster is incomplete")
    ready = {}
    for room in ROOMS:
        for seed in SEEDS:
            a, b = (jobs[room, seed, arm] for arm in ARMS)
            check(same(a, b, IDENTITY), f"Model or reference identity differs for {room}, seed {seed}")
            if a["status"] == b["status"] == "completed":
                check(a["view_permutations"] == b["view_permutations"], "Paired source schedule differs")
            if field not in a or field not in b:
                continue
            if field == "scores":
                for readout in HEADLINES:
                    check(same(a["scores"][readout], b["scores"][readout], ("valid_points", "emitted_points", "protocol")),
                          f"Scoring support differs for {room}, seed {seed}")
            ready[room, seed] = (a, b)
    return ready


def both_scores(pair, readout, field="scores"):
    return [r[field][readout] for r in pair]


def log_ratio(pair, readout, key, field="scores"):
    a, b = both_scores(pair, readout, field)
    return log(b[key] / a[key])


def upper(values):
    if len(values) < 2:
        return None
    return mean(values) + T95[len(values)-1] * stdev(values) / sqrt(len(values))


def fmt_percent(value):
    return "—" if value is None else f"{100*expm1(value):+.2f}%"


def log_values(pairs, readout, rooms, seeds, key, field="scores"):
    return [mean(log_ratio(pairs[room, seed], readout, key, field) for room in rooms) for seed in seeds]


def decision(changes, complete):
    return "Incomplete" if not complete else "Pass" if all(change <= LIMIT for change in changes) else "Fail"


def summary_rows(pairs):
    for rooms, label in ((ROOMS, "Equal room"), ((ROOMS[0],), ROOMS[0]), ((ROOMS[1],), ROOMS[1])):
        seeds = [seed for seed in SEEDS if all((room, seed) in pairs for room in rooms)]
        complete = len(seeds) == len(SEEDS)
        for readout in ("supplied", "native"):
            values = [log_values(pairs, readout, rooms, seeds, key) for key in ERRORS]
            points = [mean(column) if column else None for column in values]
            bounds = [upper(column) for column in values]
            available = [pair for (room, _), pair in pairs.items() if room in rooms]
            pass_cases = sum(all(log_ratio(pair, readout, key) <= LIMIT for key in ERRORS) for pair in available)
            possible = len(available)
            yield row(label, readout, len(seeds), *(fmt_percent(x) for x in points), *(fmt_percent(x) for x in bounds),
                      decision(points, complete), decision(bounds, complete), f"{pass_cases}/{possible} observed",
                      decision([LIMIT+1] if pass_cases != possible else [LIMIT], complete))


def pair_table(pairs):
    for room in ROOMS:
        for seed in SEEDS:
            if (room, seed) not in pairs:
                yield row(room, seed, "—", "—", "—", "—", "—", "Incomplete score pair")
                continue
            pair = pairs[room, seed]
            for readout in ("supplied", "native"):
                cells = []
                for key, divisor in (("accuracy_mm", 1), ("completeness_mm", 1), ("scene_seconds", 1),
                                     ("peak_allocated_bytes", 2**20), ("peak_reserved_bytes", 2**20)):
                    a, b = [scores[key] / divisor for scores in both_scores(pair, readout)]
                    cells.append(f"{a:.2f} → {b:.2f} ({100*(b/a-1):+.2f}%)")
                yield row(room, seed, readout, *cells)


def resource_rows(pairs):
    for readout in ("supplied", "native"):
        for title, key in (("Warm", "scene_seconds"), ("Cold", "cold_seconds"),
                           ("Peak allocated", "peak_allocated_bytes"), ("Peak reserved", "peak_reserved_bytes")):
            values = [log_ratio(pair, readout, key, "resources") for pair in pairs.values()]
            seeds = [seed for seed in SEEDS if all((room, seed) in pairs for room in ROOMS)]
            blocks = log_values(pairs, readout, ROOMS, seeds, key, "resources")
            reductions = sum(x < 0 for x in values)
            all_pairs = "Incomplete" if len(pairs) != 12 else "Pass" if reductions == 12 else "Fail"
            yield row(readout, title, fmt_percent(mean(blocks) if blocks else None),
                      f"{reductions}/{len(values)}", all_pairs)


def mean_error_rows(pairs):
    for room in ROOMS:
        group = [pair for (pair_room, _), pair in pairs.items() if pair_room == room]
        if not group:
            continue
        for readout in ("supplied", "native"):
            means = [tuple(mean(both_scores(pair, readout)[arm][key] for pair in group) for arm in (0, 1))
                     for key in ERRORS]
            yield row(room, readout, len(group), *(f"{a:.2f} → {b:.2f} ({100*(b/a-1):+.2f}%)" for a, b in means))


def disposition(evidence):
    for room in ROOMS:
        for arm in ARMS:
            cases = [r for r in evidence["rows"] if r["room"] == room and r["arm"] == arm]
            counts = Counter(r["status"] for r in cases)
            retry = sum(r.get("allocation_retries", 0) for r in cases)
            oom = sum(r.get("oom_count", 0) for r in cases)
            if arm == CHECKPOINT:
                depth = f"{sum(r.get('checkpoint_replays', 0) for r in cases)} replays"
            else:
                depth_paths = Counter()
                for case in cases:
                    depth_paths.update(case.get("depth_paths", {}))
                depth = ", ".join(f"{n} {path}" for path, n in sorted(depth_paths.items())) or "—"
            yield row(room, arm, ", ".join(f"{n} {s}" for s, n in sorted(counts.items())),
                      sum("scores" in r for r in cases), retry, oom, depth)


def prior_rows(evidence):
    previous = {(r["room"], r["arm"]): r for r in evidence["prior_seed17"]}
    for current in evidence["rows"]:
        if current["seed"] != 17 or "scores" not in current:
            continue
        before = previous[current["room"], current["arm"]]
        metrics = (("supplied", "accuracy_mm"), ("supplied", "completeness_mm"),
                   ("native", "accuracy_mm"), ("native", "completeness_mm"), ("native", "scene_seconds"))
        yield row(current["room"], current["arm"], *(f"{before['scores'][readout][key]:.2f} → "
                   f"{current['scores'][readout][key]:.2f}" for readout, key in metrics))


def seed17_sensitivity(pairs):
    seeds = [seed for seed in SEEDS if seed != 17 and all((room, seed) in pairs for room in ROOMS)]
    for readout in ("supplied", "native"):
        groups = [log_values(pairs, readout, ROOMS, seeds, key) for key in ERRORS]
        points = [mean(values) if values else None for values in groups]
        bounds = [upper(values) for values in groups]
        yield row(readout, len(seeds), *(fmt_percent(x) for x in points), *(fmt_percent(x) for x in bounds))


def verdict(pairs, resources):
    lines = []
    if len(pairs) == 12:
        for readout in ("supplied", "native"):
            blocks = [log_values(pairs, readout, ROOMS, SEEDS, key) for key in ERRORS]
            in_margin = sum(all(log_ratio(pair, readout, key) <= LIMIT for key in ERRORS) for pair in pairs.values())
            lines.append(f"**{readout.capitalize()} cameras.** Accuracy and completeness changed by "
                         f"{fmt_percent(mean(blocks[0]))} and {fmt_percent(mean(blocks[1]))}. Their one-sided "
                         f"95% upper limits were {fmt_percent(upper(blocks[0]))} and {fmt_percent(upper(blocks[1]))}. "
                         f"{in_margin}/12 cases met both +5% margins.")
    if len(resources) == 12:
        lower = [sum(log_ratio(pair, "native", key, "resources") < 0 for pair in resources.values())
                 for key in ("peak_allocated_bytes", "peak_reserved_bytes")]
        lines.append(f"**Memory.** Storage reduced the native allocated peak in {lower[0]}/12 cases and "
                     f"the reserved peak in {lower[1]}/12 cases.")
    return [part for line in lines for part in (line, "")]


def plot(evidence):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    pairs = pair_rows(evidence)
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(9.3, 5.3), dpi=200)
    labels = ("Courtyard", "Office / seq-02")
    colors = ("#006BA4", "#A54E00")
    marks = ("o", "D")
    offsets = (-.14, .14)
    for i, (room, label) in enumerate(zip(ROOMS, labels)):
        for j, readout in enumerate(("supplied", "native")):
            ax = axes[i, j]
            ax.axvline(0, color="#c1c7cc", lw=.9, zorder=1)
            ax.axvline(5, color="#42474c", lw=1.1, ls="--", zorder=1)
            ax.grid(axis="y", color="#e8ebed", linewidth=.7)
            ax.set_axisbelow(True)
            ax.set_yticks(list(range(len(SEEDS))))
            ax.set_yticklabels([str(s) for s in SEEDS])
            ax.set_ylim(len(SEEDS)-.5, -.5)
            for pos, seed in enumerate(SEEDS):
                if (room, seed) not in pairs:
                    continue
                for key, color, marker, offset in zip(ERRORS, colors, marks, offsets):
                    ax.scatter(100*expm1(log_ratio(pairs[room, seed], readout, key)), pos+offset,
                               marker=marker, color=color, s=27, edgecolors="white", linewidths=.35, zorder=2)
            ax.set_title(f"{label} • {readout.capitalize()} cameras", loc="left", fontsize=10, fontweight="semibold")
            for border in ("top", "right", "left"):
                ax.spines[border].set_visible(False)
            ax.spines["bottom"].set_color("#c1c7cc")
            ax.tick_params(axis="both", labelsize=9, length=0)
            if j == 0:
                ax.set_ylabel("Seed", fontsize=10)
    handles = [Line2D([], [], color=color, marker=marker, markersize=6, linestyle="none", label=name)
               for color, marker, name in zip(colors, marks, ("Accuracy", "Completeness"))]
    handles.append(Line2D([], [], color="#42474c", lw=1.1, linestyle="--", label="+5% margin"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .008), ncol=3, frameon=False, fontsize=9)
    fig.text(.51, .085, "PackedStorage vs checkpoint error change (%)", ha="center", fontsize=10)
    fig.subplots_adjust(left=.095, right=.97, top=.92, bottom=.14, hspace=.38, wspace=.12)
    fig.savefig(RESULT / "paired_geometry.png", dpi=240, facecolor="white")
    plt.close(fig)


def report(evidence):
    pairs = pair_rows(evidence)
    resources = pair_rows(evidence, "resources")
    status = "Final sealed queue" if evidence["completed_queue"] else "Partial snapshot"
    lines = ["# Six-seed packed depth storage versus checkpointing", "",
        f"**{status}.** {len(pairs)}/12 room–seed pairs have both scores. This study uses fresh runs at seeds "
        "17, 117, 1017, 2017, 3017 and 4017 on Office and Courtyard. The previous seed-17 pilot remains separate. "
        "Both arms used ten real Adam updates, five input views, packed frozen projections and an 8,960 MiB "
        "allocator cap on the RTX 3080. Fresh processes alternated the room and arm launched first. "
        "The occupied limit was 210 seconds per attempt, including 30 seconds reserved for teardown. "
        "[Protocol](protocol.md) · [Registration](../../manifests/" + STUDY + ".json) · "
        "[Portable evidence](evidence.json) · [Independent audit](independent_audit.json)", "",
        *verdict(pairs, resources),
        "## Geometry decisions", "",
        "Supplied-camera accuracy and completeness are the primary endpoints. Native-camera results are shown "
        "separately. Changes are Storage / Checkpoint − 1 and lower errors favor storage. For the equal-room "
        "analysis, average the two within-room log ratios for each seed and use the six seed means as the "
        "independent blocks. Rooms are fixed. The one-sided upper limit is a Student t limit on the log "
        "scale, using five degrees of freedom with all six seed blocks. Each endpoint has a separate 95% "
        "upper limit. The joint decision requires both to clear +5%. Point and every-case decisions use "
        "the same margin and are separately shown. The all-room analysis uses only complete two-room "
        "seed blocks. Incomplete planned comparisons are marked explicitly.", "",
        row("Scope", "Readout", "Seed blocks", "Accuracy Δ", "Completeness Δ",
            "Accuracy 95% upper", "Completeness 95% upper", "Both point ≤+5%", "Both upper ≤+5%",
            "Cases with both ≤+5%", "Every case passes"),
        row(*(["---"] * 11)), *summary_rows(pairs), "",
        "## Arithmetic mean errors", "",
        "Checkpoint → Storage in millimeters. Parentheses give the signed ratio of arithmetic means within "
        "room, a sensitivity calculation alongside the paired geometric estimate.", "",
        row("Room", "Readout", "Pairs", "Mean accuracy mm", "Mean completeness mm"),
        row(*(["---"] * 5)), *mean_error_rows(pairs), "",
        "## Time and memory", "",
        "Geometric changes match the equal-room seed-block weighting. Reduction counts cover all "
        "available matched model receipts, independently of score completion. The primary memory criterion is a strictly lower allocated peak in "
        "every one of the 12 planned matched cases. Reserved peak is a secondary result. The all-lower column "
        "is descriptive for timing metrics. "
        "Warm time is the released scene clock and cold time also includes model checkpoint loading. "
        "Each four-launch block places checkpointing first and last, so a nonlinear timing drift "
        "within a block can still affect the measured arm difference.", "",
        row("Readout", "Metric", "Weighted Δ", "Strict reductions", "Every case lower"),
        row(*(["---"] * 5)), *resource_rows(resources), "",
        "## Per-pair results", "",
        "Checkpoint → Storage with signed percent differences. Ground-truth distance errors use the same scoring "
        "support across both arms. Model inputs and reference hashes, seed, optimizer scope, packing counts "
        "and matched source orders were verified in the released evidence. Each completed arm had 384 active "
        "adapter tensors on every update, 192 packed frozen projections and 384 FP32 adapter factors.", "",
        row("Room", "Seed", "Readout", "Accuracy mm", "Completeness mm", "Warm s", "Allocated MiB", "Reserved MiB"),
        row(*(["---"] * 8)), *pair_table(pairs), "",
        "[Paired geometry figure](paired_geometry.png)", "",
        "## Repeatability at seed 17", "",
        "Previous pilot → current run for each arm, using the same input and seed. The earlier scores do not "
        "enter any current estimate. [Previous pilot](../tco_frontier_depth_checkpoint_paired_v1/README.md)", "",
        row("Room", "Arm", "Supplied accuracy mm", "Supplied completeness mm", "Native accuracy mm",
            "Native completeness mm", "Native warm s"),
        row(*(["---"] * 7)), *prior_rows(evidence), "",
        "The following exploratory sensitivity omits the new seed-17 block and keeps the same statistic.", "",
        row("Readout", "Seed blocks", "Accuracy Δ", "Completeness Δ", "Accuracy 95% upper", "Completeness 95% upper"),
        row(*(["---"] * 6)), *seed17_sensitivity(pairs), "",
        "## Run disposition", "",
        "All scheduled runs are counted. Retry and OOM totals reflect model receipts that reached completion. "
        "The portable evidence keeps job status, seal hashes and failure stages when available.", "",
        row("Room", "Arm", "Model outcomes", "Scored", "Allocation retries", "OOMs", "Depth backward"),
        row(*(["---"] * 7)), *disposition(evidence), "",
        "## Reproduce", "",
        "The reducer uses the Python standard library. Use `--refresh-evidence` to verify and project the "
        "original sealed public queue before rendering. Drawing the static figure requires Matplotlib.", "",
        "```powershell", "python -X utf8 scripts/report_tco_depth_checkpoint_seed_repeat.py --write",
        "python scripts/report_tco_depth_checkpoint_seed_repeat.py --plot", "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-evidence", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    evidence = project() if args.refresh_evidence else read(EVIDENCE)
    text = report(evidence)
    if args.refresh_evidence:
        EVIDENCE.write_bytes(json_bytes(evidence))
    if args.write:
        (RESULT / "README.md").write_bytes(text.encode("utf-8"))
    if args.plot:
        plot(evidence)
    if not (args.write or args.plot):
        print(text, end="")


if __name__ == "__main__":
    main()
