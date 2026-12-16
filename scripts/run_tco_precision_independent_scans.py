"""Run the published independent-scan study on the local RTX 3080 and CPU Docker."""

import re

import run_tco_precision_fresh_sites as runner
from run_tco_camera_reliability_policy_noise import checked_file
from tco_final_ln_protocol import IMAGE, ROOT, read, sha


STUDY = "tco_precision_independent_scans_v1"
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
SCRATCH = runner.DATA / "runs" / STUDY
PREP = runner.DATA / "preparation" / STUDY
PRIOR_COMMIT = "b46627c40e0fc7713879b678a679c1e5f1405384"
PRIOR_MANIFEST = "manifests/tco_precision_fresh_sites_v1.json"
LAUNCHER = "scripts/run_tco_precision_independent_scans.py"
PRIOR_SOURCES = (*runner.MODEL_SOURCES, *runner.SCORE_SOURCES, *runner.LAUNCH_SOURCES)
READOUTS = ["native", "full_supplied_normalized", "full_supplied_frozen_scale", "full_supplied_raw"]


def validate_design(plan):
    expected = dict(
        study=STUDY, baseline_commit=PRIOR_COMMIT, historical_manifest=PRIOR_MANIFEST,
        image=IMAGE, gpu="NVIDIA GeForce RTX 3080", model_allocator_cap_mib=runner.CAP_MIB,
        checkpoint_sha256=runner.WEIGHT_SHA, origin_m=[0, 0, 0], first_attempt_seconds=210,
        recovery_seconds=[1800, 3600], raster_hw=[392, 518], views=5, updates=10, rate=0.0003,
        lora_rank=4, lora_alpha=16, seeds=[7, 17, 42], arms=["stock", "stable"],
        domains=["arkitscenes"], sites_per_domain=12, primary_readout="full_supplied_normalized",
        readouts=READOUTS, endpoints=["accuracy_mm", "completeness_mm"], runpod_usd=0,
        reference_source="publisher_faro_mesh_rendered_axial_depth",
    )
    mismatched = [key for key, expected_value in expected.items() if plan.get(key) != expected_value]
    if mismatched:
        raise ValueError(f"Independent-scan registration differs on {', '.join(mismatched)}")
    if plan["frozen_fits"] != 12 or plan["primary_fits"] != 72:
        raise ValueError("Independent-scan site and primary-fit counts differ from registration")
    repeat = dict(seed=7, arms=plan["arms"], sites="all", fits=24)
    if any(plan["repeat"].get(key) != value for key, value in repeat.items()):
        raise ValueError("Invalid independent-scan repeat registration")


def jobs_for(plan, ordered, job_factory):
    frozen = [job_factory(row, 7, "frozen", "frozen") for row in ordered]
    primary = []
    for seed_index, seed in enumerate(plan["seeds"]):
        for row in ordered:
            arms = plan["arms"][::(-1 if (row["site_rank"] - 1 + seed_index) % 2 else 1)]
            primary.extend(job_factory(row, seed, arm, "primary") for arm in arms)
    repeats = []
    for row in ordered:
        arms = plan["arms"][::(1 if (row["site_rank"] - 1) % 2 else -1)]
        repeats.extend(job_factory(row, plan["repeat"]["seed"], arm, "repeat") for arm in arms)
    return frozen + primary + repeats


def registration():
    plan = read(MANIFEST)
    validate_design(plan)
    packets = read(runner.locked_path(plan, "source_packets"))
    lock_path = runner.locked_path(plan, "site_lock")
    if (packets["site_lock_sha256"] != packets["source_lock_sha256"] or packets["study"] != STUDY
            or packets["scores_opened"] is not False):
        raise ValueError("Packet roster lacks the prospective source-lock linkage")
    checked_file(lock_path, packets["site_lock_sha256"])
    locked = read(lock_path)
    if (locked["study"] != STUDY or locked["plan_sha256"] != sha(runner.locked_path(plan, "protocol"))
            or locked["registration_sha256"] != sha(MANIFEST)
            or locked["scores_opened"] is not False or locked["reference_payloads_opened"] is not False):
        raise ValueError("Invalid prospective independent-scan site source lock")

    domain = "arkitscenes"
    if any(locked[domain][field] != plan[key]
           for field, key in (("reference_source", "reference_source"), ("revision", "source_revision"))):
        raise ValueError("Source revision or independent reference differs from registration")
    sites = sorted(packets["rooms"], key=lambda row: row["site_rank"])
    windows = sorted(locked[domain]["windows"], key=lambda window: window["site_rank"])
    if ([row["site_rank"] for row in sites] != list(range(1, plan["frozen_fits"] + 1))
            or len({row["site_group"] for row in sites}) != len(sites)):
        raise ValueError("Invalid rank or repeated site group in the independent-scan packet roster")
    rows = {}
    for row, window in zip(sites, windows, strict=True):
        slug = row["slug"]
        room = f"arkit/{window['visit']}/{window['video']}"
        if (not re.fullmatch(r"[a-z0-9_-]+", slug) or slug in rows or len(row["frames"]) != plan["views"]
                or len(set(row["frames"])) != plan["views"] or row["raster"] != plan["raster_hw"]
                or row["dataset"] != domain or row["room"] != room or slug != room.replace("/", "__")
                or row["split"] != locked[domain]["split"] or row["split"] != plan["source_splits"][domain]
                or row["reference_source"] != plan["reference_source"]
                or any(row[key] != window[key] for key in ("site_group", "frames", "site_rank", "site_rank_sha256"))):
            raise ValueError(f"Prepared packet identity differs from the independent-scan site lock: {slug}")
        rows[slug] = row
    return plan, rows, jobs_for(plan, sites, runner.model_job)


def code_provenance(plan, launch_commit):
    commit = runner.git("rev-parse", f"{launch_commit}^{{commit}}")
    static_paths = set(PRIOR_SOURCES) | {PRIOR_MANIFEST}
    runner.git("merge-base", "--is-ancestor", PRIOR_COMMIT, commit)
    if runner.git("diff", "--name-only", PRIOR_COMMIT, commit, "--", *sorted(static_paths)):
        raise ValueError("Prior worker, scorer or execution dependency changed")
    publication = ("protocol", "historical_manifest", "site_lock", "source_packets")
    paths = {MANIFEST, *(runner.locked_path(plan, key) for key in publication),
             *(ROOT / name for name in static_paths | {LAUNCHER})}
    for path in sorted(paths):
        runner.bytes_at(path, commit)
    checked_file(ROOT / runner.MODEL, runner.MODEL_SHA)
    upstream = runner.git("rev-parse", "HEAD", cwd=runner.UPSTREAM)
    changes = runner.git("status", "--porcelain", "--untracked-files=all", cwd=runner.UPSTREAM).strip()
    if upstream != plan["upstream"] or changes != "M utils/interfaces.py":
        raise ValueError("Prior upstream checkout or patch set differs")
    checked_file(runner.UPSTREAM / "utils/interfaces.py", runner.EXPORT_PATCH)
    prior = read(runner.locked_path(plan, "historical_manifest"))
    runtime_fields = ("image", "upstream", "gpu", "model_allocator_cap_mib", "checkpoint_sha256")
    if any(prior[key] != plan[key] for key in runtime_fields):
        raise ValueError("Prior runtime differs from the independent-scan registration")
    return dict(launch_commit=commit, upstream=upstream, upstream_export_patch_sha256=runner.EXPORT_PATCH,
                source_files={path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(paths)})


def main():
    # Scope the adapter to this command. The earlier study still imports its original constants.
    runner.__doc__ = __doc__
    runner.STUDY = STUDY
    runner.MANIFEST = MANIFEST
    runner.SCRATCH = SCRATCH
    runner.PREP = PREP
    runner.registration = registration
    runner.code_provenance = code_provenance
    runner.main()


if __name__ == "__main__":
    main()
