"""Replay matched forty-update geometry independently in a CPU-only container."""

import argparse
from collections import Counter
from math import exp, fsum, log
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

from report_tco_six120_forty import (DATASETS, GEOMETRY, METHODS, ROOT, STUDY, load_study, pair, require,
                                    summarize)
from tco_final_ln_protocol import IMAGE, read, seal, sha


def verify_attempt(row, private):
    work = private / row["pass_name"]
    attempt = work / "cases" / row["attempt_path"]
    terminal_path = attempt / "terminal.json"
    terminal = read(terminal_path)
    require(row["terminal_sha256"] == sha(terminal_path) and all(terminal[key] == row[key] for key in
            ("id", "status", "occupied_seconds")), f"Terminal receipt changed: {row['id']}")
    if row["status"] != "completed":
        require(row["score_status"] == "prediction_missing", f"Unexpected score state: {row['id']}")
        return
    model = attempt / "model" / "complete.json"
    worker = read(model)
    require(sha(model) == terminal["complete_sha256"] == row["receipt_sha256"] and worker["id"] == row["id"],
            f"Worker receipt changed: {row['id']}")
    keys = ("completed_adam_updates", "readout_update", "view_permutations", "scene_seconds", "supplied_scene_seconds",
            "peak_allocated", "peak_reserved", "supplied_peak_allocated", "supplied_peak_reserved", "allocation_retries")
    require(all(worker[key] == row[key] for key in keys) and worker["completed_adam_updates"] == 40,
            f"Worker metrics changed: {row['id']}")
    require(0 < worker["scene_seconds"] <= worker["cold_seconds"] <= terminal["occupied_seconds"],
            f"Warm/cold stopwatch inconsistency: {row['id']}")
    score_path = work / "scores" / row["dataset"] / f"{row['id']}.json"
    score = read(score_path)
    require(sha(score_path) == row["score_sha256"] and score["id"] == row["id"]
            and score["model_receipt_sha256"] == row["receipt_sha256"] and score["status"] == row["score_status"]
            and score.get("geometry") == row["geometry"], f"Score receipt changed: {row['id']}")


def independent_effect(groups, endpoint):
    camera, metric = endpoint.split("_", 1)
    estimates = []
    for group in groups:
        values = []
        for slug, block in group.items():
            if pair(block, "score_status"):
                row = block[METHODS[0]]
                control, candidate = (block[arm]["geometry"][camera][metric] for arm in METHODS)
                values.append((str(row["site_group"]), row.get("recording") or slug, log(candidate / control)))
        if not values:
            return None
        windows = Counter((site, recording) for site, recording, _ in values)
        recordings = Counter(site for site, _ in windows)
        estimates.append(fsum(change / (windows[site, recording] * recordings[site] * len(recordings))
                              for site, recording, change in values))
    return 100 * (exp(fsum(estimates) / len(estimates)) - 1)


def verify_aggregation(data, summary):
    for name, key in (("first", "first"), ("earliest_complete_same_pass", "final")):
        by_dataset = {dataset: [record[key]] for dataset, record in data.items()}
        equal_dataset = [record[key] for record in data.values()]
        checks = [(equal_dataset, summary["equal_dataset"][name])]
        checks.extend((by_dataset[dataset], summary["datasets"][dataset]["effects"][name]) for dataset in DATASETS)
        for groups, effects in checks:
            for endpoint in GEOMETRY:
                independent = independent_effect(groups, endpoint)
                value = effects[endpoint]
                require((independent is None and value is None) or
                        (independent is not None and abs(independent - value["paired_geometric_percent"]) < 1e-9),
                        f"Independent weighted change differs for {name}/{endpoint}")


def select(manifest, data, *, first_only):
    for dataset in manifest["dataset_dispatch_order"]:
        if first_only and data[dataset]["first_sha"] is None:
            continue
        group = data[dataset]["first" if first_only else "final"]
        schedule = data[dataset]["group"]["schedule"]
        roster = schedule if first_only else reversed(schedule)
        for window, _ in roster:
            block = group.get(window["slug"], {})
            if pair(block, "score_status"):
                yield dataset, block
                if first_only:
                    return
                break
        else:
            if not first_only:
                for window, _ in reversed(schedule):
                    slug = window["slug"]
                    for phase in ("retry", "first"):
                        scored = {method: row for method, row in data[dataset][phase].get(slug, {}).items()
                                  if row["score_status"] == "scored"}
                        if scored:
                            yield dataset, scored
                            break
                    else:
                        continue
                    break


def geometry(task, sources):
    import numpy as np

    from audit_tco_six120_independent import GEOMETRY_REPLAY_TOLERANCE_MM, independent_metric
    from prepare_tco_final_ln_data import array_signature

    model_input, reference_path, model = sources
    require(sha(model_input) == task["input_file_sha256"] and sha(reference_path) == task["reference_file_sha256"],
            "Frozen input or reference packet differs")
    with np.load(model_input, allow_pickle=False) as arrays:
        inputs = dict(rgb=arrays["images"], poses=arrays["extrs"], intrinsics=arrays["intrs"])
    with np.load(reference_path, allow_pickle=False) as arrays:
        surface, mask = arrays["pointclouds"], arrays["valid_mask"]
    require(array_signature(inputs) == task["input_sha256"] and
            array_signature(dict(surface=surface, mask=mask)) == task["reference_sha256"] and
            mask.reshape(5, -1).sum(1).tolist() == task["valid_reference_points_per_view"], "Reference support differs")
    receipt = read(model / "complete.json")
    require(sha(model / "complete.json") == task["receipt_sha256"], "Worker receipt differs")
    prediction, readouts = model / "prediction.npz", model / "readouts.npz"
    require(sha(prediction) == task["predictions_sha256"] == receipt["predictions_sha256"] and
            sha(readouts) == task["readouts_sha256"] == receipt["readouts_sha256"], "Prediction archive differs")
    with np.load(prediction, allow_pickle=False) as native, np.load(readouts, allow_pickle=False) as diagnostic:
        require(array_signature(dict(native)) == receipt["output_sha256"] and
                array_signature(dict(diagnostic)) == receipt["readouts_array_sha256"], "Prediction arrays differ")
        clouds = dict(native=native["canonical"], supplied=diagnostic["canonical_supplied"])
    result = {}
    for camera, cloud in clouds.items():
        require(cloud.shape == surface.shape and np.isfinite(cloud).all(), f"Invalid {camera} prediction")
        estimate = independent_metric(cloud[mask], surface[mask])
        residuals = {key: estimate[key] - task["geometry"][camera][key] for key in ("accuracy_mm", "completeness_mm")}
        require(max(map(abs, residuals.values())) <= GEOMETRY_REPLAY_TOLERANCE_MM,
                f"Independent score differs for {task['id']}/{camera}: {residuals}")
        result[camera] = dict(replayed=estimate, residual_mm=residuals)
    return dict(id=task["id"], pass_name=task["pass_name"], geometry=result,
                prediction_sha256=task["predictions_sha256"], reference_file_sha256=task["reference_file_sha256"])


def inside():
    import torch

    require(not torch.cuda.is_available(), "Replay must remain CPU-only")
    tasks = read("/audit/plan.json")["tasks"]
    records = [geometry(task, tuple(Path(f"/replay/{i}/{name}") for name in ("input.npz", "truth.npz", "model")))
               for i, task in enumerate(tasks)]
    seal(Path("/audit/replay.json"), dict(records=records))


def replay(choices, manifest, private):
    from run_tco_final_ln_local import docker_base, mount
    from run_profiled_d1_local import host_lock

    name = "tco-six120-forty-audit-" + uuid4().hex[:12]
    cmd = docker_base(name)
    cmd[cmd.index("--label") + 1] = "tco.study=tco-six120-forty-independent-audit"
    cmd[cmd.index("--cpus") + 1] = "2"
    cmd[cmd.index("create")] = "run"
    cmd.insert(cmd.index("run") + 1, "--rm")
    tasks = []
    for dataset, block in choices:
        packets = Path(manifest["groups"][dataset]["packets"])
        for row in block.values():
            target = f"/replay/{len(tasks)}"
            for folder, filename in (("model", "input.npz"), ("reference", "truth.npz")):
                cmd += mount(packets / folder / f"{row['slug']}.npz", f"{target}/{filename}")
            cmd += mount(private / row["pass_name"] / "cases" / row["attempt_path"] / "model", f"{target}/model")
            tasks.append(row)
    with TemporaryDirectory(prefix="tco-forty-audit-") as directory:
        temporary = Path(directory)
        seal(temporary / "plan.json", dict(tasks=tasks))
        cmd += mount(temporary, "/audit", True)
        cmd += [IMAGE, "python", "-B", "scripts/audit_tco_six120_forty.py", "--inside"]
        with host_lock():
            subprocess.run(cmd, check=True)
        return read(temporary / "replay.json")["records"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests" / f"{STUDY}.json")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / STUDY)
    parser.add_argument("--first-pair", action="store_true", help="Replay the first scored pair in sealed dispatch order")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        inside()
        return
    manifest, data, pins = load_study(args.manifest, args.results, partial=args.first_pair)
    choices = list(select(manifest, data, first_only=args.first_pair))
    require(choices, "No sealed, complete scored pair to replay yet")
    private = Path(manifest["private_root"])
    if args.first_pair:
        for _, block in choices:
            for row in block.values():
                verify_attempt(row, private)
    else:
        summary = summarize(args.manifest, args.results)
        require(summary == read(args.results / "public" / "summary.json"), "Public report summary differs")
        verify_aggregation(data, summary)
        for dataset in data.values():
            for phase in ("first", "retry"):
                for block in dataset[phase].values():
                    for row in block.values():
                        verify_attempt(row, private)
    records = replay(choices, manifest, private)
    basename = "independent_first_scored_pair.json" if args.first_pair else "independent_final_audit.json"
    output = args.results / "public" / basename
    selection = "first scored complete pair in dispatch order" if args.first_pair else (
        "last scored complete pair by original window ordinal in each dataset after allowed retries, "
        "or last available scored arm for datasets without a pair")
    missing = None if args.first_pair else sorted(set(data) - {dataset for dataset, block in choices if len(block) == 2})
    unverified = None if args.first_pair else sorted(set(data) - {dataset for dataset, _ in choices})
    seal(output, dict(**pins, records=records, selection=selection, datasets_without_scored_pairs=missing,
                      datasets_without_scored_cases=unverified,
                      all_attempt_receipts_verified=not args.first_pair,
                      equal_dataset_and_site_weighting_verified=not args.first_pair))
    print(output)


if __name__ == "__main__":
    main()
