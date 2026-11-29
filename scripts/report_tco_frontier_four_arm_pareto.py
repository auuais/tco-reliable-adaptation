"""Compare four exposed optimization arms on the same observed ordinary cases."""
from pathlib import Path

import numpy as np

from report_tco_fixed_camera_cache import add, comparison, resource_summary, room_key, signature
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_score_snapshot import snapshot


PUBLIC = ROOT / "results/tco_frontier_v1"
FINAL = PUBLIC / "stage1_gpu/final_original.json"
PACKED = PUBLIC / "depth_storage/replication_decision.json"
OUTPUT = PUBLIC / "four_arm_pareto"
ARMS = ("Full10", "Cache10", "Narrow", "PackedDirect10", "PackedStorage10")
FIELDS = ("accuracy_mm", "completeness_mm", "scene_seconds", "peak_allocated_bytes")


def inputs():
    committed(FINAL, PACKED, Path(__file__))
    packed_hashes = {p.replace("\\", "/"): h for p, h in read(PACKED)["evidence"].items()}
    sources = {"stage1_gpu": (read(FINAL)["score_file_sha256"], ARMS[:3]),
               "projection": (packed_hashes["results/tco_frontier_v1/projection/gpu_rows.json"], (ARMS[3],)),
               "depth_storage": (packed_hashes["results/tco_frontier_v1/depth_storage/gpu_rows.json"], (ARMS[4],))}
    index, receipts, all_rows = {}, {}, {}
    for folder, (expected, methods) in sources.items():
        path = PUBLIC / folder / "gpu_rows.json"
        committed(path)
        data, digest = snapshot(path, expected)
        receipts[path.relative_to(ROOT).as_posix()] = digest
        for r in data["rows"]:
            if r["arm"] not in methods or r["phase"] != "clean" or r["steps"] != 10 or r["cohort"] != "exposed":
                continue
            if r["status"] == "completed" and r["readout"] == "supplied":
                add(index, r, "supplied")
                all_rows[r["arm"], room_key(r), r["seed"]] = r
    return index, receipts, all_rows


def points_independent(rows, arm, group):
    """Recompute point estimates from source rows with independent NumPy reductions."""
    by_room = []
    for room, seeds in sorted(group.items()):
        by_arm = []
        for name in (arm, "Full10"):
            observations = [[rows[name, room, s][metric] for metric in FIELDS] for s in seeds]
            by_arm.append(np.median(np.asarray(observations, dtype=np.float64), axis=0))
        by_room.append(by_arm[0] / by_arm[1])
    return np.mean(by_room, axis=0)


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def report():
    index, sources, rows = inputs()
    room_seeds = {}
    for arm, room, seed in rows:
        if arm == "Full10":
            room_seeds.setdefault(room, []).append(seed)
    room_seeds = {r: sorted(seeds) for r, seeds in sorted(room_seeds.items())}
    registered = set((r, s) for r in room_seeds for s in (17, 117, 1017))
    present = set((r, s) for r, ss in room_seeds.items() for s in ss)
    if len(registered) != 15 or len(present) != 12 or any(set(ss) - {17, 117, 1017} for ss in room_seeds.values()):
        raise ValueError("Expected twelve completed ordinary conditions from the fixed fifteen-case original")
    missing = {("7scenes/fire/seq-03", 117), ("7scenes/office/seq-02", 117), ("7scenes/office/seq-02", 1017)}
    if registered - present != missing:
        raise ValueError("Ordinary missing cases differ from the frozen original screen")
    selected = {}
    for arm in ARMS[1:]:
        observed = {(r, s) for a, r, s in rows if a == arm}
        if not present <= observed or observed - registered:
            raise ValueError(f"Failed to match all ordinary conditions to {arm}")
        for room, seed in present:
            candidate, control = [rows[a, room, seed] for a in (arm, "Full10")]
            if (signature(candidate) != signature(control) or candidate["emitted_points"] != control["emitted_points"]
                    or candidate["protocol"] != control["protocol"]):
                raise ValueError("Mismatched frames, surface support or evaluation protocol")
        cmp = comparison(index, room_seeds, arm + "/supplied", "Full10/supplied", FIELDS, draws=10000)
        ratios = [cmp["metrics"][field]["ratio"] for field in FIELDS]
        verification = points_independent(rows, arm, room_seeds)
        np.testing.assert_allclose(verification, ratios, rtol=1e-12, atol=1e-13)
        upper = [cmp["metrics"][field]["upper_95"] for field in FIELDS]
        timing = resource_summary(cmp)
        selected[arm] = dict(comparison=cmp, primary_ratios=ratios, one_sided_95_upper_ratios=upper,
            accuracy_point_within_5pct=ratios[0] <= 1.05, completeness_point_within_5pct=ratios[1] <= 1.05,
            both_error_points_within_5pct=max(ratios[:2]) <= 1.05,
            both_error_upper_bounds_within_5pct=max(upper[:2]) <= 1.05, practical=timing,
            independent_point_max_abs_difference=float(np.max(np.abs(verification - ratios))),
            completed_at_original_deadline=len(observed),
            matched_view_order_count=sum(rows[arm, r, s]["view_permutations"] == rows["Full10", r, s]["view_permutations"]
                                         for r, s in present))
    for arm, result in selected.items():
        result["dominated_by"] = sorted(other for other, that in selected.items()
                                        if dominates(that["primary_ratios"], result["primary_ratios"]))
    frontier = sorted(arm for arm, result in selected.items() if not result["dominated_by"])
    pairs = []
    for room, seed in sorted(present):
        cases = {}
        for arm in ARMS:
            r = rows[arm, room, seed]
            cases[arm] = dict(id=r["id"], score_sha256=r["score_sha256"], model_receipt_sha256=r["model_receipt_sha256"],
                              **{m:r[m] for m in FIELDS})
        pairs.append(dict(room=room, seed=seed, cases=cases))
    return dict(metrics=list(FIELDS), sources=sources, final_cache_registry_sha256=sha(FINAL), packed_release_sha256=sha(PACKED),
                script_sha256=sha(Path(__file__)), observed_ordinary=12, registered_ordinary=15, rooms=room_seeds,
                missing_ordinary=[dict(room=r, seed=s) for r, s in sorted(registered - present)],
                matched=pairs, optimized=selected, nondominated_on_four_point_ratios=frontier,
                scope="Five exposed rooms, supplied-camera readouts, equal-room ratios of paired-arm seed medians. Each of four methods uses the identical 12 available original ordinary room/seed conditions. No missing geometry or time is imputed. Conditional 10000-draw paired hierarchical upper bounds cannot account for the three omitted original ordinary geometries. The Pareto order compares point estimates and carries no fresh selection.", rental_compute_usd=0)


def markdown(result):
    lines = ["# Four methods on the same 12 exposed Full10 pairs", "",
             "Each arm used ten updates and the supplied cameras. The percentages compare each method with ordinary ten-update TCO. Negative error changes and larger peak savings are favorable. Speedup is the reciprocal of the equal-room time ratio.", "",
             "| Method | Accuracy error | Completeness error | Speedup | Peak live memory saved | Both error points within +5% | Both practical resource targets |",
             "|---|---:|---:|---:|---:|:---:|:---:|"]
    for name, row in result["optimized"].items():
        a, c, t, m = row["primary_ratios"]
        both = row["practical"]["speedup_at_least_1_25"] and row["practical"]["live_saving_at_least_20_percent"]
        lines.append(f"| {name} | {(a-1)*100:+.2f}% | {(c-1)*100:+.2f}% | {1/t:.3f}× | {(1-m)*100:.2f}% | {'Yes' if row['both_error_points_within_5pct'] else 'No'} | {'Yes' if both else 'No'} |")
    hits = [name for name, row in result["optimized"].items() if row["both_error_points_within_5pct"]
            and row["practical"]["speedup_at_least_1_25"] and row["practical"]["live_saving_at_least_20_percent"]]
    lines += ["", "**Methods meeting all four point targets:** " + ", ".join(hits) + ". The practical targets are a speedup of at least 1.25× and a peak-live saving of at least 20%.",
              "", "**Nondominated on the four point estimates:** " + ", ".join(result["nondominated_on_four_point_ratios"]) + ". A method dominates another when it is at least as good on all four ratios and strictly better on at least one.", "",
              "| One-sided 95% upper ratio versus Full10 | Accuracy error | Completeness error | Scene time | Peak live bytes |",
              "|---|---:|---:|---:|---:|"]
    for name, row in result["optimized"].items():
        fields = " | ".join(f"{x:.4f}" for x in row["one_sided_95_upper_ratios"])
        lines.append(f"| {name} | {fields} |")
    packed = result["optimized"]["PackedStorage10"]["one_sided_95_upper_ratios"]
    lines += ["", f"PackedStorage10's upper bounds correspond to {(packed[0]-1)*100:+.2f}% accuracy error and {(packed[1]-1)*100:+.2f}% completeness error. The latter narrowly crosses the 5% limit on these observed pairs.",
              "", "Each room contributes equally. Within each room, compute the two arm medians over its available paired seeds before dividing. The one-sided bounds come from 10,000 paired room/seed bootstrap draws. A ratio of 1.05 is the error limit; 0.80 is the ratio corresponding to either practical resource target.", "",
              "Three ordinary runs exhausted both 1,200-second attempts: Fire at seed 117 and Office at seeds 117 and 1017. Office contributes one observed seed, Fire two, and the other three rooms contribute three each. These bounds cover the five exposed rooms conditional on successful ordinary reconstruction. The missing surfaces and times limit inference about the full 15-case roster. A separate NumPy reduction reproduced all sixteen metric ratios.", "",
              "[Per-room estimates, absolute units, matched rows and source hashes](comparison.json)"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    data = report()
    seal(OUTPUT / "comparison.json", data)
    text = markdown(data)
    path = OUTPUT / "README.md"
    if path.exists() and path.read_text(encoding="utf8") != text:
        raise ValueError("Previously published Pareto report differs")
    if not path.exists():
        path.write_bytes(text.encode())
    print("Non-dominated among the four optimized arms:", data["nondominated_on_four_point_ratios"])
