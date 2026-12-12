"""Score the eight registered secondary clean focal readouts from rotation caches."""

import argparse
from pathlib import Path
import subprocess
from uuid import uuid4

from run_tco_camera_reliability_policy_noise import (
    ARCHIVE, PROTOCOL, PUBLIC, ROOT, SCRATCH, committed, completed, jobs, make_job,
)
from tco_final_ln_protocol import IMAGE, read, seal, sha


REGISTRATION = ROOT / "docs/TCO_CAMERA_RELIABILITY_CLEAN_REFERENCE.md"
OUTPUT = PUBLIC / "noise/clean_reference_sensitivity/rotation_focal_cells"
RUNS = SCRATCH.parent


def tasks():
    windows = {row["id"]: row for row in read(PROTOCOL)["noise"]["windows"]}
    plan, recorded = [], 0
    for row, method in jobs("noise"):
        if row["name"] not in ("rot01", "rot02"):
            continue
        recorded += 1
        slug, condition = row["slug"], row["name"]
        key = f"{slug}__{condition}.json"
        crossed_path = PUBLIC / "noise/cells" / key
        if not crossed_path.is_file():
            continue
        crossed = read(crossed_path)
        if (crossed["id"], crossed["readout"]) != (slug, condition) or len(crossed["provenance"]) != 3:
            raise ValueError(f"Expected a scored noisy adaptation: {crossed_path}")
        job, _ = make_job("noise", row, method)
        model = completed(SCRATCH / "noise" / job["id"], job)
        expected = crossed["provenance"][2]["receipt_sha256"]
        if model is None or sha(model / "complete.json") != expected:
            raise ValueError(f"Primary score model receipt differs: {crossed_path}")
        task = dict(key=key, window=windows[slug], condition=condition,
                    model="/runs/" + model.relative_to(RUNS).as_posix(), model_receipt_sha256=expected,
                    perturbed_score_sha256=sha(crossed_path),
                    valid_points=crossed["scores"]["noisy_train_clean_projection"]["valid_points"])
        path = OUTPUT / key
        if path.is_file():
            value = read(path)
            if value["perturbed_score_sha256"] != task["perturbed_score_sha256"]:
                raise ValueError(f"Secondary score does not match primary score: {key}")
            continue
        plan.append(task)
    if recorded != 8:
        raise ValueError(f"Expected eight prescribed rotation cells, found {recorded}")
    return plan


def score(task):
    import torch
    from score_tco_camera_reliability_policy_noise import measure, model_input, render, score_prediction
    from run_tco_courtyard_camera import seed_model

    if torch.cuda.is_available():
        raise ValueError("CPU-only scoring requires an isolated evaluator")
    torch.set_num_threads(1)
    seed_model(7)
    row = task["window"]
    root = Path("/runs") / ARCHIVE.name / "inputs/224x294"
    packet, truth = model_input(root / row["model_path"], root / row["reference_path"], row)
    prediction, provenance = score_prediction(Path(task["model"]), task["model_receipt_sha256"])
    scores = measure(render(prediction, packet, "focal"), truth)
    if scores["valid_points"] != task["valid_points"]:
        raise ValueError(f"Changed score support: {task['key']}")
    seal(Path("/out") / task["key"], dict(
        id=row["id"], readout=task["condition"], perturbed_score_sha256=task["perturbed_score_sha256"],
        reference_file_sha256=row["reference_file_sha256"], input_file_sha256=row["input_file_sha256"],
        model=provenance, score=scores))
    print(task["key"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        for task in read("/tasks.json"):
            score(task)
        return
    from run_tco_final_ln_local import DOCKER, docker_base, mount

    committed(REGISTRATION)
    plan = tasks()
    if not plan:
        print("No unscored completed rotation cases.", flush=True)
        return
    name = "tco-rotation-clean-focal-" + uuid4().hex[:10]
    attempt = SCRATCH / "score_scratch" / name
    seal(attempt / "tasks.json", plan)
    output = attempt / "cells"
    output.mkdir()
    command = docker_base(name)
    command[command.index("--label") + 1] = "tco.study=reliability_secondary_rotation_focal"
    command[command.index("--cpus") + 1] = "1"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        command[command.index(key + "=3")] = key + "=1"
    command[command.index("create"):command.index("create") + 1] = ["run", "--rm"]
    command += mount(attempt / "tasks.json", "/tasks.json") + mount(RUNS, "/runs") + mount(output, "/out", True)
    command += [IMAGE, "python", "-u", f"scripts/{Path(__file__).name}", "--inside"]
    print(f"Scoring {len(plan)} cached rotation readouts in {attempt}", flush=True)
    with (attempt / "stdout.log").open("xb") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                       timeout=240 + 450 * len(plan))
    for task in plan:
        value = read(output / task["key"])
        if value["model"]["receipt_sha256"] != task["model_receipt_sha256"]:
            raise ValueError(f"Changed output receipt: {task['key']}")
        seal(OUTPUT / task["key"], value)


if __name__ == "__main__":
    main()
