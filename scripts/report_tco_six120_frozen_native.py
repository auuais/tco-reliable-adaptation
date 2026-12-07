"""Compare standard TCO and unadapted VGGT on matched six120 native reconstructions."""

import argparse
from collections import Counter, defaultdict
import re
from pathlib import Path

import numpy as np

from publish_tco_six120 import DATASETS, ROOT, read, registration
from publish_tco_six120_forty import check_ledger
from publish_tco_six120_forty_completion_only import build
from tco_final_ln_protocol import seal, sha

TEN = Path("results/tco_six120_v1/public")
FORTY = Path("results/tco_six120_forty_v1/public")
EXTENSION = FORTY.parent / "completion_only/public/attempts_and_selection.json"
BASELINE = FORTY.parent / "frozen_native/rows.json"
ENDPOINTS = ("accuracy_mm", "completeness_mm")
READOUTS = {
    "direct": "Image-only VGGT direct world_points from the point head",
    "native": "Image-only VGGT depth unprojected with its predicted cameras",
}
WINDOW_HASHES = ("input_sha256", "reference_sha256", "input_file_sha256", "reference_file_sha256")
METHODS = ("NativeTCO40", "PackedStorage40")
FORTY_MANIFEST = Path("manifests/tco_six120_forty_v1.json")
SCORE_PROTOCOL = "upstream_Umeyama_then_rigid_ICP_0.1m_then_nearest_neighbor"
DRAWS, SEED = 10_000, 20261202


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_match(row, window, label, *, readout="native"):
    require(all(row[key] == window[key] for key in WINDOW_HASHES), f"Packet mismatch for {label}")
    require(row.get("site_group", row.get("site_id")) == window["site_group"], f"Site mismatch for {label}")
    if "frames" in row:
        require(row["frames"] == window["frames"], f"Frame mismatch for {label}")
    if "valid_reference_points_per_view" in row:
        require(row["valid_reference_points_per_view"] == window["valid_reference_points_per_view"],
                f"Reference support mismatch for {label}")
    geometry = row["geometry"][readout]
    require(geometry["valid_points"] == sum(window["valid_reference_points_per_view"]),
            f"Native reference support mismatch for {label}")


def read_tco():
    source_pins = {}

    def load(path):
        data, source_pins[path.as_posix()] = read(path)
        return data

    ten_registration = load(TEN / "registration.json")
    require(ten_registration == registration(), "Published Full10 roster differs from frozen registration")
    forty_registration = load(FORTY / "registration.json")
    extension = load(EXTENSION)
    require(extension == build(existing=extension), "Published TCO40 extension selection failed verification")
    completion = load(TEN / "completion.json")["outcomes"]
    roster, ten, forty = {}, {}, {}

    for dataset in DATASETS:
        windows = {window["slug"]: window for window, _ in ten_registration["datasets"][dataset]["schedule"]}
        roster.update({(dataset, slug): window for slug, window in windows.items()})
        first = load(TEN / f"{dataset}.json")
        expected_sha = forty_registration["cohort"]["datasets"][dataset]["published_ten_step_first_pass"]["sha256"]
        require(source_pins[(TEN / f"{dataset}.json").as_posix()] == expected_sha, f"Full10 first-pass seal differs for {dataset}")
        recovery_path = TEN / "recovery" / f"{dataset}.json"
        recovery = load(recovery_path) if (ROOT / recovery_path).exists() else {}
        for phase, ledger in (("first", first), ("recovery", recovery), ("completion", completion.get(dataset, {}))):
            for row in ledger.get("rows", ()):
                if row["deployment"] != "Full10" or row["score_status"] != "scored":
                    continue
                key = dataset, row["slug"]
                require(row["dataset"] == dataset and row["status"] == "completed"
                        and row["completed_adam_updates"] == row["readout_update"] == 10, f"Invalid Full10 row {key}")
                verify_match(row, roster[key], key)
                require(key not in ten, f"Multiple scored Full10 phases for {key}")
                ten[key] = dict(row, selected_pass=phase)

        ledger = load(FORTY / f"{dataset}.json")
        optional = extension["datasets"][dataset]
        require(source_pins[(FORTY / f"{dataset}.json").as_posix()] == optional["primary_ledger_sha256"],
                f"TCO40 ledger seal differs for {dataset}")
        check_ledger(ledger, forty_registration, extension["registration_sha256"], dataset, complete=True)
        phases = {phase: ledger[phase]["attempts"] for phase in ("first", "retry")}
        phases["completion"] = (optional["completion"] or {}).get("attempts", [])
        require(set(windows) == set(optional["selections"]), f"Roster mismatch for {dataset}")
        for slug, membership in optional["selections"].items():
            phase = membership["through_completion"]["geometry_pass"]
            if phase is None:
                continue
            arms = {row["deployment"]: row for row in phases[phase] if row["slug"] == slug}
            key = dataset, slug
            require(set(arms) == set(METHODS) and all(
                row["status"] == "completed" and row["score_status"] == "scored"
                and row["completed_adam_updates"] == row["readout_update"] == 40 for row in arms.values()),
                f"Invalid TCO40 same-pass pair for {key}")
            row = arms["NativeTCO40"]
            verify_match(row, roster[key], key)
            forty[key] = dict(row, selected_pass=phase)

    require(len(roster) == 120 and ten.keys() == roster.keys() and len(forty) == 99,
            "Unexpected registered cohort, Full10 coverage or TCO40 same-pass count")
    return roster, ten, forty, source_pins


def read_frozen(path, roster, readout):
    baseline, digest = read(path)
    manifest, manifest_sha = read(FORTY_MANIFEST)
    evaluator_sha = sha(ROOT / "scripts/score_tco_fixed_camera.py")
    driver_sha = sha(ROOT / "scripts/run_experiment.py")
    require(baseline["registration_sha256"] == manifest_sha and baseline["optimizer_updates"] == 0
            and baseline["checkpoint_sha256"] == manifest["runtime"]["checkpoint_sha256"]
            and baseline["evaluator_sha256"] == evaluator_sha and baseline["evaluation_driver_sha256"] == driver_sha
            and baseline["original_shards"] == {name: group["original_shard"]["sha256"]
                                               for name, group in manifest["groups"].items()},
            "Frozen VGGT registration, checkpoint or scoring code differs")
    rows = {}
    for row in baseline["rows"]:
        key = row["dataset"], row["slug"]
        require(key in roster and key not in rows, f"Unexpected or duplicate frozen VGGT row {key}")
        verify_match(row, roster[key], key, readout=readout)
        require(row["optimizer_updates"] == 0 and row["status"] == "completed" and row["score_status"] == "scored"
                and row["checkpoint_sha256"] == baseline["checkpoint_sha256"]
                and row["roster_sha256"] == baseline["roster_sha256"]
                and row["seed"] == manifest["seed"] and row["frames"] == roster[key]["frames"]
                and row["valid_reference_points_per_view"] == roster[key]["valid_reference_points_per_view"]
                and row["geometry"][readout]["protocol"] == SCORE_PROTOCOL
                and re.fullmatch(r"[0-9a-f]{64}", row["prediction_sha256"]),
                f"Frozen VGGT prediction or score provenance differs for {key}")
        rows[key] = dict(row, native_score=row["geometry"][readout])
    return rows, digest, {key: value for key, value in baseline.items() if key != "rows"}


def site_means(keys, roster, observe):
    sites = defaultdict(lambda: defaultdict(list))
    for key in sorted(keys):
        window = roster[key]
        sites[window["site_group"]][window.get("recording") or window["slug"]].append(observe(key))
    values = np.array([np.mean([np.mean(rows, axis=0) for rows in recordings.values()], axis=0)
                       for recordings in sites.values()])
    return values, sum(map(len, sites.values()))


def dataset_stats(keys, endpoint, roster, frozen, adapted):
    def observe(key):
        reference = frozen[key]["native_score"][endpoint]
        tco = adapted[key]["geometry"]["native"][endpoint]
        require(np.isfinite([reference, tco]).all() and min(reference, tco) > 0,
                f"Invalid {endpoint} at {key}")
        return reference, tco, 1 - tco / reference, np.log(tco) - np.log(reference)

    return site_means(keys, roster, observe)


def effects(dataset_means):
    frozen_error, tco_error, arithmetic_pair, log_pair = np.moveaxis(dataset_means.mean(axis=-2), -1, 0)
    return dict(
        frozen_mean_mm=frozen_error,
        tco_mean_mm=tco_error,
        mean_dataset_reduction_percent=100 * (1 - dataset_means[..., 1] / dataset_means[..., 0]).mean(axis=-1),
        pooled_distance_reduction_percent=100 * (1 - tco_error / frozen_error),
        mean_window_reduction_percent=100 * arithmetic_pair,
        geometric_window_reduction_percent=-100 * np.expm1(log_pair),
    )


def summarize(groups):
    point = effects(np.stack([sites.mean(axis=0) for sites in groups]))
    result = {key: float(value) for key, value in point.items()}
    result["ci95"] = None
    if all(len(sites) >= 2 for sites in groups):
        rng = np.random.default_rng(SEED)
        draws = np.stack([sites[rng.integers(len(sites), size=(DRAWS, len(sites)))].mean(axis=1)
                          for sites in groups], axis=1)
        result["ci95"] = {key: np.quantile(value, (.025, .975)).tolist() for key, value in effects(draws).items()}
    return result


def compare(expected, roster, frozen, adapted, datasets):
    observed = expected & frozen.keys()
    counts = Counter(dataset for dataset, _ in observed)
    planned = Counter(dataset for dataset, _ in expected)
    result = dict(expected_pairs=len(expected), scored_pairs=len(observed), complete=expected == observed,
                  dataset_coverage={name: {"expected": planned[name], "scored": counts[name]} for name in datasets},
                  missing=[list(key) for key in sorted(expected - observed)], endpoints={})
    for endpoint in ENDPOINTS:
        groups, per_dataset = [], {}
        for dataset in datasets:
            if not counts[dataset]:
                per_dataset[dataset] = None
                continue
            keys = [key for key in observed if key[0] == dataset]
            values, recordings = dataset_stats(keys, endpoint, roster, frozen, adapted)
            groups.append(values)
            per_dataset[dataset] = dict(pairs=len(keys), physical_sites=len(values), recordings=recordings,
                                        **summarize([values]))
        benchmark = summarize(groups) if len(groups) == len(datasets) else None
        if benchmark is not None:
            benchmark.update(physical_sites=sum(map(len, groups)),
                             recordings=sum(row["recordings"] for row in per_dataset.values()))
        result["endpoints"][endpoint] = dict(equal_dataset=benchmark, datasets=per_dataset)
    return result


def full_roster_reduction_upper_bound(roster, frozen, forty):
    if frozen.keys() != roster.keys():
        return None

    endpoints = {}
    for endpoint in ENDPOINTS:
        datasets = {}
        for dataset in DATASETS:
            keys = [key for key in roster if key[0] == dataset]

            def observe(key):
                frozen_mm = frozen[key]["native_score"][endpoint]
                tco_mm = forty[key]["geometry"]["native"][endpoint] if key in forty else 0
                return frozen_mm, tco_mm

            sites, _ = site_means(keys, roster, observe)
            frozen_mean, best_tco_mean = map(float, sites.mean(axis=0))
            datasets[dataset] = dict(windows=len(keys), unknown_tco40_errors=sum(key not in forty for key in keys),
                                     frozen_mean_mm=frozen_mean, minimum_possible_tco40_mean_mm=best_tco_mean,
                                     reduction_upper_bound_percent=100 * (1 - best_tco_mean / frozen_mean))
        endpoints[endpoint] = dict(
            mean_dataset_reduction_upper_bound_percent=float(np.mean([
                info["reduction_upper_bound_percent"] for info in datasets.values()])), datasets=datasets)
    return dict(windows=len(roster), unknown_tco40_errors=len(roster) - len(forty),
                method="Extremal upper bound from setting unknown TCO40 errors to their nonnegative minimum of zero",
                endpoints=endpoints)


def calculate(path, *, readout="direct", allow_partial=False):
    roster, ten, forty, source_pins = read_tco()
    frozen, baseline_sha, baseline_provenance = read_frozen(path, roster, readout)
    if not allow_partial:
        require(roster.keys() == frozen.keys(), f"Expected frozen VGGT scores for 120 windows, got {len(frozen)}")
    fully_covered = tuple(dataset for dataset in DATASETS if sum(key[0] == dataset for key in forty) == 20)
    common = ten.keys() & forty.keys()
    four_complete = {key for key in common if key[0] in fully_covered}
    expected = dict(
        full10_all120=(ten.keys(), ten, DATASETS),
        full10_common99=(common, ten, DATASETS),
        tco40_common99=(common, forty, DATASETS),
        full10_four_complete_datasets=(four_complete, ten, fully_covered),
        tco40_four_complete_datasets=(four_complete, forty, fully_covered),
    )
    pairs = []
    for dataset, slug in sorted(frozen):
        key = dataset, slug
        window = roster[key]
        frozen_row = frozen[key]
        pairs.append(dict(dataset=dataset, slug=slug, site_group=window["site_group"],
                          recording=window.get("recording") or slug, frames=window["frames"],
                          **{field: window[field] for field in WINDOW_HASHES},
                          valid_reference_points_per_view=window["valid_reference_points_per_view"],
                          frozen_prediction_sha256=frozen_row.get("prediction_sha256"),
                          frozen_score=frozen_row["native_score"],
                          full10_id=ten[key]["id"], full10_pass=ten[key]["selected_pass"],
                          full10_score_sha256=ten[key]["score_sha256"],
                          full10_native=ten[key]["geometry"]["native"],
                          tco40_id=forty[key]["id"] if key in forty else None,
                          tco40_pass=forty[key]["selected_pass"] if key in forty else None,
                          tco40_score_sha256=forty[key]["score_sha256"] if key in forty else None,
                          tco40_native=forty[key]["geometry"]["native"] if key in forty else None))
    return dict(
        sources={"frozen_vggt": str(path), "frozen_vggt_sha256": baseline_sha,
                 "frozen_vggt_provenance": baseline_provenance, "tco_inputs_sha256": source_pins},
        weighting="Equal windows per recording, recordings per physical site, sites per dataset and datasets per benchmark",
        tco_camera_policy="TCO depth unprojected with adapted predicted cameras",
        frozen_readout=READOUTS[readout],
        bootstrap=dict(unit="paired physical site within each dataset", draws=DRAWS, seed=SEED,
                       interval="95% percentile, requires two represented sites per contributing dataset"),
        estimands=dict(
            mean_dataset_reduction_percent="Mean of dataset-level 100 * (1 - mean TCO error / mean frozen error)",
            pooled_distance_reduction_percent="100 * (1 - equal-dataset mean TCO error / equal-dataset mean frozen error)",
            mean_window_reduction_percent="Hierarchical arithmetic mean of within-window 100 * (1 - TCO error / frozen error)",
            geometric_window_reduction_percent="100 * (1 - exp(hierarchical mean of within-window log TCO/frozen ratio))",
        ),
        positive_percent="TCO reduced error",
        forty_selection="Earliest pass with scored NativeTCO40 and PackedStorage40 on the same window",
        full10_selection="Scored Full10 from first pass, registered recovery or completion",
        missingness="Comparisons condition on scoring. Site intervals do not account for failed or missing runs.",
        input_checks=dict(exact_packet_fields=list(WINDOW_HASHES), site=True,
                          frozen_frames=True, reference_valid_point_count=True, frozen_scoring_protocol=SCORE_PROTOCOL,
                          verified_exact_adam_updates={"Full10": 10, "NativeTCO40": 40},
                          expected_window_count=len(roster), frozen_rows_matched=len(frozen)),
        comparisons={name: compare(keys, roster, frozen, arm, datasets)
                     for name, (keys, arm, datasets) in expected.items()},
        tco40_full_roster_reduction_upper_bound=full_roster_reduction_upper_bound(roster, frozen, forty),
        pairs=pairs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=BASELINE)
    parser.add_argument("--readout", choices=READOUTS, default="direct")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="Report available scores with explicit missing counts")
    args = parser.parse_args()
    output = args.output or args.frozen.with_name(f"paired_summary_{args.readout}.json")
    seal(ROOT / output, calculate(args.frozen, readout=args.readout, allow_partial=args.allow_partial))


if __name__ == "__main__":
    main()
