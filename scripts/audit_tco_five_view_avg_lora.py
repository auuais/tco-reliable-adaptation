"""Independently check the sealed pilot results and render a site-level chart."""
import argparse
from collections import Counter
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

import run_tco_five_view_avg_lora as pilot
import score_tco_fixed_camera as scoring
from tco_final_ln_protocol import read, seal, sha

ARMS = ("control", "average")
VIEWS = ("native", "supplied")
METRICS = ("accuracy_mm", "completeness_mm")
SEEDS = (7, 77)
REPEATS = (1, 2)
MIB = 1024 ** 2


def same(value, expected):
    if expected is None or value is None:
        assert value is expected
    else:
        assert isclose(value, expected, rel_tol=1e-11, abs_tol=1e-11), (value, expected)


def signed_rows():
    registration = read(pilot.REGISTER)
    escrow = read(pilot.PREDICTIONS)
    scored_path = pilot.PUBLIC / "rows.json"
    observations = read(scored_path)
    assert observations["predictions_sha256"] == sha(pilot.PREDICTIONS)
    assert escrow["registration_sha256"] == sha(pilot.REGISTER)
    rows = observations["rows"]
    assert len(rows) == len(escrow["rows"]) == len(registration["jobs"]) == 32
    expected = {(site["room"], seed, repeat, arm)
                for site, seed, repeat, arm in product(read(pilot.INTAKE)["rooms"], SEEDS, REPEATS, ARMS)}
    assert {(r["room"], r["seed"], r["repeat"], r["method"]) for r in rows} == expected
    supports, schedules, tasks = {}, {}, []
    for job, prediction, row in zip(registration["jobs"], escrow["rows"], rows):
        assert all(row[k] == v for k, v in job.items())
        assert {k: v for k, v in row.items() if k not in ("score_sha256", "geometry")} == prediction
        attempt = pilot.PRIVATE / "cases" / row["attempt_path"]
        for filename, key in (("terminal.json", "terminal_sha256"), ("occupied.json", "occupied_sha256"),
                              ("start.json", "start_sha256")):
            assert sha(attempt / filename) == row[key]
        terminal = read(attempt / "terminal.json")
        occupied = read(attempt / "occupied.json")
        assert occupied["occupied_seconds"] == row["occupied_seconds"]
        assert occupied["deadline_seconds"] == 210
        classification = "late" if terminal["status"] == "completed" and not occupied["delivered"] else terminal["status"]
        assert row["status"] == classification
        if row["status"] != "completed":
            assert "geometry" not in row
            continue
        assert 0 < row["occupied_seconds"] <= 210 and occupied["delivered"]
        model = attempt / "model"
        complete = model / "complete.json"
        assert sha(complete) == row["receipt_sha256"]
        receipt = read(complete)
        assert receipt["runtime"]["gpu"] == "NVIDIA GeForce RTX 3080"
        assert receipt["cap_mib"] == 8960 and receipt["completed_adam_updates"] == row["steps"] == 10
        assert bool(receipt.get("effective_lora_average_receipt")) == (row["method"] == "average")
        for prefix in ("", "supplied_"):
            assert 0 < row[prefix + "scene_seconds"] == receipt[prefix + "scene_seconds"]
            assert 0 < row[prefix + "peak_allocated"] <= row[prefix + "peak_reserved"]
            assert row[prefix + "peak_allocated"] <= 8960 * MIB
        assert sha(model / "prediction.npz") == row["predictions_sha256"]
        assert sha(model / "readouts.npz") == row["readouts_sha256"]
        schedule = row["view_permutations"]
        assert schedule == receipt["view_permutations"] and len(schedule) == 10
        assert all(sorted(order) == list(range(5)) for order in schedule)
        assert schedule == schedules.setdefault((row["room"], row["seed"]), schedule)
        if row["room"] not in supports:
            path = pilot.PREP / "reference" / (row["slug"] + ".npz")
            assert sha(path) == row["reference_file_sha256"]
            with np.load(path, allow_pickle=False) as f:
                supports[row["room"]] = int(f["valid_mask"].sum())
        score_path = pilot.PRIVATE / "scores" / "first" / (row["id"] + ".json")
        assert sha(score_path) == row["score_sha256"]
        unwrapped = read(score_path)
        assert unwrapped["receipt_sha256"] == row["receipt_sha256"]
        assert set(row["geometry"]) == set(VIEWS)
        for value in unwrapped["rows"]:
            name = value["readout"]
            if name not in VIEWS:
                continue
            assert value["predictions_sha256"] == row["predictions_sha256"]
            assert value["readouts_sha256"] == row["readouts_sha256"]
            assert value["reference_sha256"] == row["reference_sha256"]
            assert value["valid_points"] == supports[row["room"]]
            assert all(isfinite(value[key]) and value[key] > 0 for key in METRICS)
            assert {k:value[k] for k in (*METRICS, "valid_points", "protocol")} == row["geometry"][name]
        tasks.append(dict(job=job, path=row["attempt_path"], receipt_sha256=row["receipt_sha256"]))
    return rows, supports, tasks


def check_estimates(rows, summary):
    keymap = {(v["room"], v["seed"], v["method"], v["repeat"]):v for v in rows}
    sites = list(dict.fromkeys(v["room"] for v in rows))
    cohorts = {v["room"]: v["cohort"] for v in rows}
    out = {}
    for view, metric in product(VIEWS, METRICS):
        label = f"{view} {metric}"
        endpoint = summary["endpoints"][label]
        values = {}
        for site in sites:
            site_summary = endpoint["sites"][site]
            raw = np.full((2, 2, 2), np.nan)
            for s, a, r in product(range(2), repeat=3):
                job = keymap[site, SEEDS[s], ARMS[a], REPEATS[r]]
                if job["status"] == "completed":
                    raw[s, a, r] = job["geometry"][view][metric]
            seed_arm = raw.mean(axis=2)
            within_mm = np.abs(raw[:, :, 1] - raw[:, :, 0])
            within_pct = 100 * within_mm / seed_arm
            between_mm = np.abs(seed_arm[1] - seed_arm[0])
            between_pct = 100 * between_mm / seed_arm.mean(axis=0)
            effects_mm = seed_arm[:, 1] - seed_arm[:, 0]
            effects_pct = 100 * effects_mm / seed_arm[:, 0]
            for s, a in product(range(2), repeat=2):
                reported = site_summary["seeds"][s]["repeat"][ARMS[a]]
                if np.isfinite(seed_arm[s, a]):
                    assert reported["values_mm"] == list(raw[s, a])
                    same(reported["gap_mm"], within_mm[s, a])
                    same(reported["gap_percent"], within_pct[s, a])
                else:
                    assert reported is None
            for s, entry in enumerate(site_summary["seeds"]):
                if np.isfinite(effects_pct[s]):
                    same(entry["effect"]["control_mm"], seed_arm[s, 0])
                    same(entry["effect"]["average_mm"], seed_arm[s, 1])
                    same(entry["effect"]["change_mm"], effects_mm[s])
                    same(entry["effect"]["change_percent"], effects_pct[s])
                else:
                    assert entry["effect"] is None
            for a, arm in enumerate(ARMS):
                if np.isfinite(between_mm[a]):
                    same(site_summary["between_seeds"][arm]["gap_mm"], between_mm[a])
                    same(site_summary["between_seeds"][arm]["gap_percent"], between_pct[a])
            if np.isfinite(effects_pct).all():
                values[site] = dict(control_mm=float(seed_arm[:,0].mean()), average_mm=float(seed_arm[:,1].mean()),
                                    change_mm=float(effects_mm.mean()), change_percent=float(effects_pct.mean()),
                                    within_mm=within_mm.mean(axis=0), within_pct=within_pct.mean(axis=0),
                                    between_mm=between_mm, between_pct=between_pct)
                for key in ("control_mm", "average_mm", "change_mm", "change_percent"):
                    same(site_summary["effect"][key], values[site][key])
            else:
                assert site_summary["effect"] is None
        for cohort, reported in [(None, endpoint["overall"]), *endpoint["cohorts"].items()]:
            selected = [v for k, v in values.items() if cohort is None or cohorts[k] == cohort]
            n = len(selected)
            assert reported["n"] == n
            if not n:
                continue
            pct = np.array([row["change_percent"] for row in selected])
            for key in ("control_mm", "average_mm", "change_mm", "change_percent"):
                same(reported[key], np.mean([row[key] for row in selected]))
            assert reported["favorable"] == int((pct < 0).sum())
            assert reported["improved_gt5"] == int((pct < -5).sum())
            assert reported["worsened_gt5"] == int((pct > 5).sum())
            upper = pct.mean() + 2.3533634348018264 * pct.std(ddof=1) / sqrt(n) if n == 4 else None
            same(reported["upper95_percent"], upper)
        if values:
            for arm, unit in product(ARMS, ("mm", "pct")):
                a = ARMS.index(arm)
                reported = endpoint["variation"][arm]["gap_mm" if unit == "mm" else "gap_percent"]
                same(reported["within"], np.mean([v[f"within_{unit}"][a] for v in values.values()]))
                same(reported["between_seeds"], np.mean([v[f"between_{unit}"][a] for v in values.values()]))
        out[label] = {site:v["change_percent"] for site,v in values.items()}
    return out


def check_resources(rows, summary):
    paired = {(row["room"], row["seed"], row["repeat"], row["method"]):row for row in rows}
    pairs = [(row, paired[row["room"], row["seed"], row["repeat"], "average"])
             for row in rows if row["method"] == "control"]
    fields = dict([
        ("Warm native (s)", ("scene_seconds", 1)),
        ("Warm supplied (s)", ("supplied_scene_seconds", 1)),
        ("Cold process (s)", ("cold_seconds", 1)),
        ("Occupied (s)", ("occupied_seconds", 1)),
        ("Peak live native (MiB)", ("peak_allocated", MIB)),
        ("Peak live supplied (MiB)", ("supplied_peak_allocated", MIB)),
        ("Peak reserved native (MiB)", ("peak_reserved", MIB)),
        ("Peak reserved supplied (MiB)", ("supplied_peak_reserved", MIB)),
        ("Allocation retries", ("allocation_retries", 1)),
        ("CUDA OOM events", ("oom_count", 1)),
    ])
    for label, (field, divisor) in fields.items():
        report = summary["resources"][label]
        available = [(c[field], a[field]) for c, a in pairs if field in c and field in a]
        differences = [(a-c)/divisor for c,a in available]
        ratios = [100*(a-c)/c for c,a in available if c > 0]
        assert report["matched_n"] == len(available)
        same(report["matched_median_difference"], median(differences) if differences else None)
        same(report["matched_min_difference"], min(differences) if differences else None)
        same(report["matched_max_difference"], max(differences) if differences else None)
        same(report["matched_median_change_percent"], median(ratios) if ratios else None)
        for arm in ARMS:
            vals = [r[field]/divisor for r in rows if field in r and r["method"] == arm]
            assert report[arm]["n"] == len(vals)
            if vals:
                same(report[arm]["median"], median(vals))
                same(report[arm]["max"], max(vals))
                same(report[arm]["total"], sum(vals))


def rescore_sample(tasks):
    samples = {}
    for task in tasks:
        job = task["job"]
        samples.setdefault(job["dataset"], {}).setdefault(job["method"], task)
    chosen = [task for methods in samples.values() for task in methods.values()]
    with patch.multiple(scoring, PRIVATE=pilot.PRIVATE, PUBLIC=pilot.PUBLIC, STUDY=pilot.STUDY,
                        PREP=pilot.PREP, FRESH_PREP=pilot.PREP):
        scoring.launch(chosen, independent=True)
    out = []
    for task in chosen:
        identifier = task["job"]["id"]
        originals, repeats = [pilot.PRIVATE/"scores"/mode/(identifier+".json") for mode in ("first", "independent")]
        original, repeat = read(originals), read(repeats)
        assert original["receipt_sha256"] == repeat["receipt_sha256"] == task["receipt_sha256"]
        orig = {r["readout"]:r for r in original["rows"]}
        rerun = {r["readout"]:r for r in repeat["rows"]}
        delta = {}
        for view in VIEWS:
            assert orig[view]["protocol"] == rerun[view]["protocol"]
            assert orig[view]["valid_points"] == rerun[view]["valid_points"]
            delta[view] = {k:rerun[view][k] - orig[view][k] for k in METRICS}
        out.append(dict(id=identifier, original_sha256=sha(originals), repeat_sha256=sha(repeats),
                        difference_mm=delta))
    return out


def chart(effects, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    sites = list(read(pilot.INTAKE)["rooms"])
    y = np.arange(len(sites))
    labels = [f"ARKitScenes · {s['visit']}" if s["dataset"] == "arkitscenes"
              else f"Hypersim · {s['publisher_scene']}" for s in sites]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    max_effect = max((abs(x) for endpoint in effects.values() for x in endpoint.values()), default=1)
    limit = max(2, max_effect * 1.38)
    for ax, readout in zip(axes, VIEWS):
        ax.axvline(0, color="#334155", lw=1.25, zorder=1)
        for k, (metric, label, color, marker) in enumerate(zip(
            METRICS, ("Accuracy", "Completeness"), ("#1678A2", "#B55C05"), ("o", "s")
        )):
            yy = y + [-0.13, 0.13][k]
            xx = np.array([effects[f"{readout} {metric}"].get(s["room"], np.nan) for s in sites])
            ax.scatter(xx, yy, label=label, color=color, marker=marker, s=38, zorder=3)
            for x, pos in zip(xx, yy):
                if np.isfinite(x):
                    offset = 7 if x >= 0 else -7
                    ax.annotate(f"{x:+.2f}%", (x, pos), xytext=(offset, 0), textcoords="offset points",
                                ha="left" if x >= 0 else "right", va="center", color=color, fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_ylim(len(sites)-0.55, -0.55)
        ax.set_xlim(-limit, limit)
        ax.set_title(readout.capitalize() + " cameras", loc="left", fontweight="bold")
        ax.grid(axis="x", color="#E2E8F0", linewidth=.8)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Effective LoRA averaging across four fresh sites", x=.04, ha="left", fontsize=16, fontweight="bold")
    fig.text(.04, .88, "Change vs PackedStorage10 (%) · Lower directed surface distances are better", fontsize=10)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower right", bbox_to_anchor=(.97,.025), ncol=2, frameon=False)
    fig.text(.04, .055, "Each point averages the two seed-level effects across two repeats per arm.", fontsize=9)
    fig.subplots_adjust(left=.23, right=.96, bottom=.19, top=.78, wspace=.17)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--chart", type=Path)
    args = parser.parse_args()
    rows, supports, tasks = signed_rows()
    summary_path = pilot.PUBLIC / "summary.json"
    summary = read(summary_path)
    assert summary["scored_rows_sha256"] == sha(pilot.PUBLIC/"rows.json")
    assert summary["scored"] == len(tasks)
    assert summary["delivery"] == {
        arm: dict(Counter(r["status"] for r in rows if r["method"] == arm)) for arm in ARMS
    }
    effects = check_estimates(rows, summary)
    check_resources(rows, summary)
    gate = len(tasks) == 32 and all(
        sum(site_effects.values()) / len(site_effects) <= (-1 if label.startswith("native") else 1)
        for label, site_effects in effects.items()
    )
    assert gate == summary["gate"]
    seal(pilot.PUBLIC/"independent_audit.json", dict(summary_sha256=sha(summary_path), completed=len(tasks),
         gate=gate, per_site_percent=effects, mask_points_by_site=supports, independently_checked=[
             "registration-to-escrow and escrow-to-score hash chains",
             "registered device, update count, schedule, live allocation and occupied bounds",
             "native/supplied readout identity and fixed reference support",
             "site/seed means, raw and normalized repeat and seed gaps, equal-site effects and bounds",
             "matched timing, memory, allocation retries and OOM reductions",
         ]))
    if args.chart:
        chart(effects, args.chart)
    if args.rescore:
        samples = rescore_sample(tasks)
        max_delta = max((abs(value) for s in samples for block in s["difference_mm"].values()
                         for value in block.values()), default=None)
        seal(pilot.PUBLIC/"independent_rescore.json", dict(scored_rows_sha256=sha(pilot.PUBLIC/"rows.json"),
                                                          max_abs_difference_mm=max_delta, samples=samples))
    print(f"Verified {len(tasks)}/32 scored attempts; gate={gate}")


if __name__ == "__main__":
    main()
