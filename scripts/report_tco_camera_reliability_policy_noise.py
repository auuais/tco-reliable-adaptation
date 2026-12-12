"""Summarize paired camera reliability outcomes and complete denominators."""
from statistics import mean

from score_tco_camera_reliability_policy_noise import ADAPTED, FROZEN, METRICS, validate_policy_score
from run_tco_camera_reliability_policy_noise import (
    PROTOCOL, PUBLIC, SCRATCH, completed, make_job, policy_windows,
)
from tco_final_ln_protocol import read, seal, sha


def relative_delta(candidate, baseline):
    return {metric: 100 * (candidate[metric] / baseline[metric] - 1) for metric in METRICS}


def harmful(scores,baseline):
    return max(relative_delta(scores, baseline).values()) > 5


def mean_metrics(rows, target):
    return {metric: mean(row[target][metric] for row in rows) for metric in METRICS} if rows else None


def paired_policy(pairs):
    result = dict(completed=len(pairs), adapted_count=sum(row["adapt"] for row in pairs))
    if not pairs:
        return result
    for method in (FROZEN, ADAPTED, "Policy"):
        collection = []
        for row in pairs:
            scores = row["scores"]
            collection.append(dict(raw=scores[method],
                                   relative_vs_frozen=relative_delta(scores[method], scores[FROZEN]),
                                   relative_vs_adapted=relative_delta(scores[method], scores[ADAPTED])))
        result[method] = {name: mean_metrics(collection, name) for name in collection[0]}
        result[method]["harm_count_vs_frozen"] = sum(harmful(r["scores"][method], r["scores"][FROZEN]) for r in pairs)
    for method in (FROZEN, ADAPTED, "Policy"):
        result[method]["raw_mean_relative_vs_frozen"] = relative_delta(result[method]["raw"], result[FROZEN]["raw"])
        result[method]["raw_mean_relative_vs_adapted"] = relative_delta(result[method]["raw"], result[ADAPTED]["raw"])
    result["native_readout_diagnostics_mean_mm"] = {
        arm:{metric:mean(row["scores"][arm][metric] for row in pairs) for metric in METRICS}
        for arm in ("FrozenNative", "TCO40Native") if all(arm in row["scores"] for row in pairs)
    }
    native_comparisons = {}
    for arm in ("TCO40Native", ADAPTED, "Policy"):
        if not all(arm in row["scores"] and "FrozenNative" in row["scores"] for row in pairs):
            continue
        per_site = [dict(id=row["id"], relative_error_percent=relative_delta(row["scores"][arm],
                                                                           row["scores"]["FrozenNative"]))
                    for row in pairs]
        mean_raw_arm = mean_metrics([row["scores"] for row in pairs], arm)
        native_comparisons[arm] = dict(
            mean_paired_relative_error_percent=mean_metrics(per_site, "relative_error_percent"),
            raw_mean_relative_error_percent=relative_delta(mean_raw_arm, result["native_readout_diagnostics_mean_mm"]["FrozenNative"]),
            per_site=per_site,
        )
    result["versus_frozen_native_diagnostics"] = native_comparisons
    clocks = [row["timings"] for row in pairs]
    result["mean_post_checkpoint_seconds"] = dict(
        frozen_supplied_measured_stage_composition=mean(t["frozen_supplied_seconds"] for t in clocks),
        tco_supplied_focal_estimate=mean(t["adapted_focal_seconds"] for t in clocks),
        policy_native_screening_estimate=mean(t["estimated_policy_warm_seconds"] for t in clocks),
        policy_shared_model_only_screening_estimate=mean(t["estimated_policy_shared_screening_seconds"] for t in clocks),
        observed_frozen_shared_model=mean(t["observed_frozen_shared_model_seconds"] for t in clocks),
        observed_frozen_native_readout=mean(t["observed_frozen_native_readout_seconds"] for t in clocks),
        observed_frozen_supplied_readout=mean(t["observed_frozen_supplied_readout_seconds"] for t in clocks),
        observed_tco_shared_model=mean(t["observed_tco_shared_model_seconds"] for t in clocks),
        observed_tco_native_readout=mean(t["observed_tco_native_readout_seconds"] for t in clocks),
        observed_cpu_decision=mean(t["decision_seconds"] for t in clocks),
        observed_cpu_focal_reprojection_already_exported=mean(t["adapted_focal_prepared_cpu_seconds"] for t in clocks),
    )
    result["observed_or_proxy_max_peak_memory_bytes"] = {
        arm:{key:max(row["peak_memory_bytes"][arm][key] for row in pairs) for key in ("allocated", "reserved")}
        for arm in ("frozen_native", "frozen_supplied", "tco_native_proxy_for_cpu_focal", "policy_sequential_max_proxy")
    }
    return result


def policy_attempt_ledger(roster, storage_panel):
    evidence = []
    for row in roster:
        for method in ("FrozenVGGT", "TCO40"):
            task, _ = make_job("policy", row, method)
            home = SCRATCH / storage_panel / task["id"]
            winner = completed(home, task)
            attempts = []
            for attempt in sorted(home.glob("attempt_*")):
                terminal_path = attempt/"terminal.json"
                record = dict(attempt=attempt.name)
                if terminal_path.is_file():
                    terminal = read(terminal_path)
                    record.update(terminal, terminal_sha256=sha(terminal_path))
                else:
                    record["status"] = "active"
                log = attempt/"docker.log"
                if log.is_file() and terminal_path.is_file():
                    identity = sha(log)
                    if record.get("worker_log_sha256", identity) != identity:
                        raise ValueError(f"Local worker log changed: {attempt}")
                    record["worker_log_sha256"] = identity
                attempts.append(record)
            evidence.append(dict(slug=row["slug"], model_method=method, attempts=attempts,
                                 prediction_attempt=winner.parent.name if winner is not None else None))
    return evidence


def summarize_policy(rows, protocol, registered_rows, storage_panel):
    expected = protocol["policy"]["test_sites"]
    roster = {row["slug"]: row for row in registered_rows}
    expected_slugs = {dataset:sorted(row["slug"] for row in roster.values() if row["dataset"] == dataset)
                      for dataset in expected}
    expected_sites = {dataset:sorted({row["site_group"] for row in roster.values() if row["dataset"] == dataset})
                      for dataset in expected}
    if (len(roster) != len(registered_rows)
            or any(len(expected_slugs[d]) != expected[d] or len(expected_sites[d]) != expected[d] for d in expected)):
        raise ValueError("Invalid exact six-site, 3+3 held-out roster")
    if len(set(row["id"] for row in rows)) != len(rows) or {row["id"] for row in rows} - set(roster):
        raise ValueError("Held-out scored identities differ from the preregistered roster")
    for row in rows:
        validate_policy_score(row, roster[row["id"]], storage_panel)
    paired = list(rows)
    total = paired_policy(paired)
    strata = {dataset: dict(paired_policy([row for row in paired if row["dataset"] == dataset]),
                            expected=count) for dataset, count in expected.items()}
    verdict = None
    if len(paired) == sum(expected.values()):
        deltas = total["Policy"]["relative_vs_adapted"]
        raw_deltas = total["Policy"]["raw_mean_relative_vs_adapted"]
        always_harm = total[ADAPTED]["harm_count_vs_frozen"]
        policy_harm = total["Policy"]["harm_count_vs_frozen"]
        direction = lambda x: (x > 0) - (x < 0)
        verdict = dict(at_least_three_percent_lower_error_vs_always_on_both=all(v <= -3 for v in deltas.values()),
                       lower_raw_mean_error_vs_always_on_both=all(v < 0 for v in raw_deltas.values()),
                       directional_disagreement={m:direction(deltas[m]) != direction(raw_deltas[m]) for m in METRICS},
                       halved_harm_count_vs_frozen=(2 * policy_harm <= always_harm if always_harm else None),
                       strata_better_than_always_on_both=[name for name, row in strata.items()
                                                         if all(v < 0 for v in row["Policy"]["relative_vs_adapted"].values())])
    return dict(expected=sum(expected.values()), completed=len(paired), total=total,
                exact_roster_slugs=expected_slugs, registered_distinct_site_groups=expected_sites,
                paired_slugs=sorted(row["id"] for row in paired),
                execution_attempts=policy_attempt_ledger(registered_rows, storage_panel),
                strata=strata, descriptive_checks=verdict, rows=rows)


def summarize_noise(rows, protocol):
    anchors = {row["id"]:row for row in rows if row["readout"] == "clean"}
    scores = {}
    registered = [w["id"] for w in protocol["noise"]["windows"]]
    for condition in protocol["noise"]["grid"]:
        observations = [row for row in rows if row["readout"] == condition and row["id"] in anchors]
        pairs = []
        for row in observations:
            cells = dict(row["scores"], **anchors[row["id"]]["scores"])
            cc = cells["clean_train_clean_projection"]
            nc = cells["noisy_train_clean_projection"]
            cn = cells["clean_train_noisy_projection"]
            nn = cells["noisy_train_noisy_projection"]
            pairs.append(dict(id=row["id"], adaptation_only=relative_delta(nc,cc),
                              projection_only=relative_delta(cn,cc), both=relative_delta(nn,cc),
                              interaction_pp={k:100 * (nn[k] - nc[k] - cn[k] + cc[k])/cc[k] for k in METRICS},
                              deployment_vs_frozen_noisy=relative_delta(nn,cells["frozen_noisy_projection"]),
                              harm_vs_frozen_noisy=harmful(nn,cells["frozen_noisy_projection"]),
                              frozen_projection_only=relative_delta(cells["frozen_noisy_projection"],cells[FROZEN]),
                              policy_adapt=row["adapt"]))
            if "noisy_train_noisy_focal" in cells:
                focal_clean = cells[ADAPTED]
                pairs[-1].update(focal_adaptation_only=relative_delta(cells["noisy_train_clean_focal"], focal_clean),
                                 focal_projection_only=relative_delta(cells["clean_train_noisy_focal"], focal_clean),
                                 focal_both=relative_delta(cells["noisy_train_noisy_focal"], focal_clean),
                                 focal_deployment_vs_frozen_noisy=relative_delta(cells["noisy_train_noisy_focal"],
                                                                                cells["frozen_noisy_projection"]),
                                 focal_harm_vs_frozen_noisy=harmful(cells["noisy_train_noisy_focal"],
                                                                  cells["frozen_noisy_projection"]))
        keys = ("adaptation_only", "projection_only", "both", "interaction_pp",
                "frozen_projection_only", "deployment_vs_frozen_noisy", "focal_adaptation_only",
                "focal_projection_only", "focal_both", "focal_deployment_vs_frozen_noisy")
        scores[condition] = dict(expected=len(registered), completed=len(pairs), rows=pairs,
                                 harm_count_vs_frozen_noisy=sum(p["harm_vs_frozen_noisy"] for p in pairs),
                                 policy_adapt_count=sum(p["policy_adapt"] for p in pairs),
                                 harm_count_adapting=sum(p["harm_vs_frozen_noisy"] and p["policy_adapt"] for p in pairs),
                                 focal_harm_count_vs_frozen_noisy=(sum(p.get("focal_harm_vs_frozen_noisy", False)
                                                                      for p in pairs) if condition.startswith("focal_") else None),
                                 mean_relative_error_change_percent={k:mean_metrics([p for p in pairs if k in p],k)
                                                                     for k in keys})
    return dict(clean_anchors=len(anchors), expected=len(registered)*len(scores),
                completed=sum(row["completed"] for row in scores.values()), conditions=scores, cells=rows)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("noise","noisecontrol","noise_projection","policy","policy_a40"))
    parser.add_argument("--label", default="summary")
    args = parser.parse_args()
    if "/" in args.label or "\\" in args.label:
        raise ValueError("Use a file stem for the summary label")
    if args.panel == "noise_projection":
        root = PUBLIC / "noise"
        anchors = {row["id"]: row["scores"] for row in (read(path) for path in (root/"cells").glob("*__clean.json"))}
        paths = sorted((root/"projection_cells").glob("*.json"))
        registered = read(PROTOCOL)["noise"]
        conditions = {}
        for name in registered["grid"]:
            pairs = []
            for path in paths:
                row = read(path)
                if row["readout"] != name or row["id"] not in anchors:
                    continue
                clean = anchors[row["id"]]
                scores = row["scores"]
                pair = dict(id=row["id"],
                            frozen_supplied=relative_delta(scores["frozen_noisy_projection"], clean[FROZEN]),
                            adapted_supplied=relative_delta(scores["clean_train_noisy_projection"],
                                                            clean["clean_train_clean_projection"]))
                if "clean_train_noisy_focal" in scores:
                    pair["adapted_focal_only"] = relative_delta(scores["clean_train_noisy_focal"], clean[ADAPTED])
                pairs.append(pair)
            conditions[name] = dict(completed=len(pairs), expected=len(registered["windows"]), rows=pairs,
                                    mean_relative_error_change_percent={
                                        k: mean_metrics([p for p in pairs if k in p], k)
                                        for k in ("frozen_supplied", "adapted_supplied", "adapted_focal_only")})
        seal(root/f"projection_{args.label}.json",
             dict(protocol_sha256=sha(PROTOCOL), completed=sum(v["completed"] for v in conditions.values()),
                  expected=len(registered["windows"])*len(conditions), conditions=conditions,
                  projection_cell_sha256={path.name:sha(path) for path in paths}))
        return
    if args.panel == "noisecontrol":
        root = PUBLIC / "noise"
        protocol = root / "clean_repeat_protocol.json"
        paths = sorted((root / "repeat_cells").glob("*.json"))
        rows = [read(path) for path in paths]
        changes = {}
        for arm in ("supplied", "focal"):
            diffs = [row["scores"][arm]["relative_change_percent"] for row in rows]
            changes[arm] = {metric: dict(mean_absolute=mean(abs(v[metric]) for v in diffs),
                                         max_absolute=max(abs(v[metric]) for v in diffs))
                            for metric in METRICS} if diffs else None
        seal(root/f"clean_repeat_{args.label}.json",
             dict(clean_repeat_protocol_sha256=sha(protocol), count=len(rows), expected=4,
                  paired_relative_change_percent=changes, rows=rows))
        return
    root = PUBLIC / ("policy" if args.panel == "policy_a40" else args.panel)
    paths = sorted((root/("a40_cells" if args.panel == "policy_a40" else "cells")).glob("*.json"))
    rows = [read(path) for path in paths]
    protocol = read(PROTOCOL)
    if args.panel in ("policy", "policy_a40"):
        result = summarize_policy(rows, protocol, policy_windows(), args.panel)
        result["timing_and_aggregation_supplement_sha256"] = sha(root/"timing_and_aggregation_supplement.json")
    else:
        result = summarize_noise(rows, protocol)
    stem = f"a40_{args.label}" if args.panel == "policy_a40" else args.label
    seal(root/f"{stem}.json", dict(result, protocol_sha256=sha(PROTOCOL),
                                        cell_sha256={path.name:sha(path) for path in paths}))


if __name__ == "__main__":
    main()
