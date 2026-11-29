"""Measure how the two development datasets contribute to the fixed-deadline result."""
import argparse
from math import isclose

from lock_tco_frontier_confirmation import index_rows
from report_tco_fixed_camera_cache import comparison
from tco_final_ln_protocol import read, seal, sha
from tco_frontier_completion import SOURCES, first
from tco_frontier_score_snapshot import snapshot


METRICS = ("accuracy_mm", "completeness_mm", "scene_seconds", "peak_allocated_bytes")
OUTPUT = first.PUBLIC / "original_datasets.json"


def dataset_comparisons(arm):
    registry, _, candidate_folder, _ = SOURCES[arm]
    baseline_registry, _, baseline_folder, _ = SOURCES["Full10"]
    evidence_path = candidate_folder / "replication_deadline_availability.json"
    evidence = read(evidence_path)
    index = {}
    for folder, manifest, key in ((candidate_folder, registry, "candidate_sha256"),
                                  (baseline_folder, baseline_registry, "control_sha256")):
        release, _ = snapshot(folder / "gpu_rows.json", evidence[key])
        if release["registration_sha256"] != sha(manifest):
            raise ValueError("Score snapshot belongs to a different registration")
        index_rows(read(manifest), release, index)

    registered = {}
    for job in read(registry)["jobs"]:
        if job["phase"] == "clean" and job["arm"] == arm:
            site = job["dataset"] + "/" + job["room"]
            registered.setdefault(job["dataset"], {}).setdefault(site, []).append(job["seed"])

    datasets = {}
    for dataset, sites in registered.items():
        matched = {site: evidence["per_room_observed_seeds"][site] for site in sites}
        if any(not set(seeds) <= set(sites[site]) for site, seeds in matched.items()):
            raise ValueError("Unregistered room or seed")
        registered_pairs = sum(map(len, sites.values()))
        observed_pairs = sum(map(len, matched.values()))
        out = dict(registered_pairs=registered_pairs, matched_pairs=observed_pairs, matched_seeds=matched, readouts={})
        for readout in ("native", "supplied"):
            left, right = arm + "/" + readout, "Full10/" + readout
            result = comparison(index, matched, left, right, METRICS)
            original_rooms = evidence["conditional_estimates"][readout]["per_room"]
            for site in sites:
                for metric in METRICS:
                    if result["per_room"][site][metric] != original_rooms[site][metric]:
                        raise ValueError("Development dataset replay changed a room measurement")
            out["readouts"][readout] = dict(metrics=result["metrics"], rooms_improving_both=result["wins_both"])
        datasets[dataset] = out
    for metric in METRICS:
        by_room = sum(len(d["matched_seeds"]) * d["readouts"]["supplied"]["metrics"][metric]["ratio"]
                      for d in datasets.values()) / sum(len(d["matched_seeds"]) for d in datasets.values())
        if not isclose(by_room, evidence["conditional_estimates"]["supplied"]["metrics"][metric]["ratio"], rel_tol=1e-12):
            raise ValueError("Dataset estimates do not reconstruct the published equal-room mean")
    if sum(d["matched_pairs"] for d in datasets.values()) != evidence["matched_observed_pairs"]:
        raise ValueError("Dropped or duplicated observed pair")
    return dict(availability_sha256=sha(evidence_path), datasets=datasets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = dict(methods={arm: dataset_comparisons(arm) for arm in ("PackedDirect10", "PackedStorage10")},
                  confidence="Descriptive one-sided 95% bounds from 10,000 paired room and seed draws on the available "
                             "development pairs. Three standard 7-Scenes seeds have no surface; their errors are unknown.",
                  rental_compute_usd=0)
    if args.verify:
        if read(OUTPUT) != result:
            raise ValueError("Published development dataset comparisons differ")
    else:
        seal(OUTPUT, result)
    for dataset, data in result["methods"]["PackedStorage10"]["datasets"].items():
        metrics = data["readouts"]["supplied"]["metrics"]
        print(dataset, data["matched_pairs"], "/", data["registered_pairs"],
              {key: round(metrics[key]["percent_change"], 3) for key in METRICS})


if __name__ == "__main__":
    main()
