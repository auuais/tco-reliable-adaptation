"""Write the prospective local fixed-camera Cache10 registration."""
import argparse
from pathlib import Path
import random
import subprocess

from tco_final_ln_protocol import ROOT, read, seal, sha

STUDY = "tco_fixed_camera_cache10_v1"
PREVIOUS = "results/tco_two_track_v1"
HISTORICAL = "results/tco_one_percent_v1"
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
PRIVATE = ROOT / "reports" / STUDY
PUBLIC = ROOT / "results" / STUDY
PREP = Path("E:/ResearchData/TCO/preparation/tco_two_track_v1")
FRESH_PREP = PREP.parent / STUDY
MIRROR = Path("E:/ResearchData/TCO/research_results") / STUDY

ARCHIVE_SOURCES = [
    (f"{HISTORICAL}/evidence.json", "development", 99),
    (f"{HISTORICAL}/confirmation_evidence.json", "transfer", 216),
    (f"{PREVIOUS}/a_development_rows.json", "development", 45),
    (f"{PREVIOUS}/a_alternative_rows.json", "development", 9),
    (f"{PREVIOUS}/a_stress_hybrid_rows.json", "stress", 18),
]

INPUT_SOURCES = {cohort: f"{PREVIOUS}/{cohort}_inputs.json" for cohort in ("development", "stress")}
SEEDS = {"development": [42, 43, 44], "stress": [7, 77, 777]}
PILOTS = {"office/seq-02": 7, "chess/seq-03": 42}
CORE = {"Full10": 10, "Cache10": 10, "Fixed10": 10}
CONTROL = {"ZERO": 0, "Full4": 4, "Full5": 5}
MECHANISMS = {"Fixed10FrozenScale": 10, "Fixed10FrozenScaleAux": 10}
PINS = [
    "scripts/run_experiment.py",
    "scripts/tco_one_percent_geometry.py",
    "scripts/tco_frozen_prefix.py",
    "scripts/tco_two_track_hybrid.py",
    "scripts/run_tco_two_track_a.py",
    "configs/7scenes_baseline.yaml",
    f"{PREVIOUS}/runtime.json",
]


def create_jobs():
    rng = random.Random(20261129)
    groups = {"engineering": [], "pilot": [], "matrix": [], "mechanism": []}
    rooms = [dict(row, cohort=cohort) for cohort, path in INPUT_SOURCES.items()
             for row in read(ROOT / path)["rooms"]]
    for row in rooms:
        seeds = SEEDS[row["cohort"]]
        for seed in seeds:
            phase = "pilot" if PILOTS.get(row["room"]) == seed else "matrix"
            arms = dict(CORE, **(CONTROL if seed == seeds[0] else {}))
            block = list(arms)
            rng.shuffle(block)
            for arm in block:
                groups[phase].append(dict(
                    row, id=f'{row["slug"]}_{seed}_{arm}', seed=seed, arm=arm, steps=arms[arm],
                    profile="clean", phase="clean", batch=phase,
                ))
        if row["room"] in PILOTS:
            seed = PILOTS[row["room"]]
            for arm, steps in MECHANISMS.items():
                groups["mechanism"].append(dict(
                    row, id=f'{row["slug"]}_{seed}_{arm}', seed=seed, arm=arm, steps=steps,
                    profile="clean", phase="mechanism", batch="mechanism",
                ))
        if row["room"] == "office/seq-02":
            for name, cache, skip in (("reference", False, False), ("cache", True, False),
                                      ("deployment", True, True)):
                groups["engineering"].append(dict(
                    row, id=f'eng_office_{name}', seed=7, arm="Fixed10", steps=2,
                    profile="engineering", phase="engineering", batch="engineering",
                    reuse_prefix=cache, skip_camera_head=skip,
                ))
    office_first = sorted(groups["pilot"], key=lambda row: row["room"] != "office/seq-02")
    return groups["engineering"] + office_first + groups["matrix"] + groups["mechanism"]


def registration():
    runtime = read(ROOT / f"{PREVIOUS}/runtime.json")
    return {
        "study": STUDY,
        "registered_date_kst": "2026-11-29",
        "starting_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "handoff": "docs/TCO_FIXED_CAMERA_CACHE10_SOL_HANDOFF.md",
        "rental_compute_usd": 0,
        "weekly_remaining_stop_percent": 1,
        "runtime": {key: runtime[key] for key in ("cap_mib", "gpu", "nominal_memory_mib",
                    "docker_image", "checkpoint_sha256", "upstream_commit", "upstream_modified_files",
                    "worker_runtime")},
        "pins": {name: sha(ROOT / name) for name in PINS},
        "archive": {
            "sources": [dict(path=name, cohort=cohort, sha256=sha(ROOT / name), expected_slots=count)
                        for name, cohort, count in ARCHIVE_SOURCES],
            "expected_distinct_windows": 15,
            "minimum_observable_pairs": 2,
            "minimum_baseline_in_native_units": 1e-6,
            "required_readouts": ["native", "rebuilt", "supplied"],
            "cross_swaps": {
                "office": {"dataset": "7scenes", "room": "office/seq-02",
                           "arms": ["Narrow", "Full10"], "seeds": SEEDS["stress"]},
                "regression": "Largest adverse mean accuracy percentage from Cache10 native to supplied, "
                              "among complete matched Cache10 and Full10 rooms; ties by dataset then room."
            },
        },
        "input_sources": {cohort: dict(path=name, sha256=sha(ROOT / name))
                          for cohort, name in INPUT_SOURCES.items()},
        "seeds": SEEDS,
        "jobs": create_jobs(),
        "model": {
            "views": 5, "width": 518, "lora_rank": 4, "lora_alpha": 16, "lora_dropout": 0,
            "learning_rate": 0.0003, "cached_suffix_paired_stages": 12, "suffix_factors": 192,
            "fixed_scale": "detached initial median camera baseline ratio times exp(scene-local FP32 log scale)",
            "initial_log_scale": 0, "log_scale_lr": 0.0003, "rgb_loss_weight": 0.2,
            "fixed_uses_aux_camera_losses": False, "use_reference_depth": False,
        },
        "evaluation": {
            "alignment": "upstream_Umeyama_then_rigid_ICP_0.1m_then_nearest_neighbor",
            "units": "mm", "pairing": "ratio of matched seed medians; equal weighting across rooms",
            "accuracy_ratio_limit": 1.01, "completeness_ratio_limit": 1.03, "time_ratio_exclusive_limit": 1,
            "quality_references": ["Full10/native", "Full10/supplied"],
            "time_reference": "Full10/native",
            "candidates": ["Cache10/supplied", "Fixed10/supplied"],
            "gate_cohorts": ["development", "stress"], "gate_individual_room": "office/seq-02",
            "rank_by": ["mean room median development seconds", "mean room median development peak",
                        "prefer Cache10/supplied for exact tie"],
            "time_matched_control": "Full4 or Full5 with nearest mean development time; smaller step count wins a tie",
            "resource_targets": {"speedup": 1.25, "peak_allocated_reduction": 0.20},
            "fresh_if_eligible": {"dataset": "ARKitScenes Validation", "visits": 6, "seeds": SEEDS["stress"],
                                  "selection": "deterministic sorted eligibility and exposure exclusion from handoff"},
            "bootstrap": {"draws": 10000, "seed": 20261129, "upper_quantile": 0.95},
            "watchdog_seconds": 1200,
            "retry_statuses": ["timeout", "interrupted", "provisioning"],
            "max_attempts": 2,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", required=True)
    parser.parse_args()
    if MANIFEST.exists():
        raise SystemExit(f"Already registered at {MANIFEST}")
    seal(MANIFEST, registration())
    print(MANIFEST)
