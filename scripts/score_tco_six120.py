"""Score sealed Phase 1 reconstruction endpoints on local CPU reference support."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np

from prepare_tco_final_ln_data import array_signature
from run_profiled_d0_local import DOCKER
from run_profiled_d1_local import host_lock
from run_tco_final_ln_local import docker_base, mount
from score_tco_fixed_camera import metric
from tco_final_ln_protocol import IMAGE, read, seal, sha
from tco_six120_protocol import PRIVATE, PUBLIC, REGISTER, STUDY, require, shard_path


SCORE_WORKERS = 3


def score(task):
    import torch

    require(not torch.cuda.is_available(), "The reference scorer must remain CPU-only")
    row = task
    directory = Path("/cases") / row["attempt_path"] / "model"
    receipt = read(directory / "complete.json")
    require(sha(directory / "complete.json") == row["receipt_sha256"] and receipt["id"] == row["id"]
            and receipt["completed_adam_updates"] == row["completed_adam_updates"], "Model receipt changed")
    require(receipt["rental_compute_usd"] == 0 and receipt["cap_mib"] == 8960
            and receipt["runtime"]["gpu"] == "NVIDIA GeForce RTX 3080", "Model differs from local study limits")

    model_path = Path("/model_packets") / f'{row["slug"]}.npz'
    truth_path = Path("/reference_packets") / f'{row["slug"]}.npz'
    require(sha(model_path) == row["input_file_sha256"] and sha(truth_path) == row["reference_file_sha256"],
            "Registered packets changed")
    with np.load(model_path, allow_pickle=False) as source:
        rgb, poses, intrinsics = source["images"], source["extrs"], source["intrs"]
    with np.load(truth_path, allow_pickle=False) as reference:
        surface, mask = reference["pointclouds"], reference["valid_mask"]
    require(array_signature(dict(rgb=rgb, poses=poses, intrinsics=intrinsics)) == row["input_sha256"] and
            array_signature(dict(surface=surface, mask=mask)) == row["reference_sha256"], "Registered arrays changed")
    counts = mask.reshape(5, -1).sum(1).tolist()
    require(counts == row["valid_reference_points_per_view"], "Reference support changed")

    prediction, readouts = directory / "prediction.npz", directory / "readouts.npz"
    require(sha(prediction) == receipt["predictions_sha256"] and sha(readouts) == receipt["readouts_sha256"],
            "Sealed prediction files changed")
    with np.load(prediction, allow_pickle=False) as arrays:
        require(array_signature(dict(arrays)) == receipt["output_sha256"], "Native prediction arrays changed")
        native = arrays["canonical"]
    with np.load(readouts, allow_pickle=False) as arrays:
        require(array_signature(dict(arrays)) == receipt["readouts_array_sha256"], "Diagnostic arrays changed")
        if "canonical_native" in arrays:
            require(np.array_equal(native, arrays["canonical_native"]), "Native prediction and readout disagree")
        supplied = arrays["canonical_supplied"]
    return dict(
        native=metric(native, rgb, surface, mask, row["seed"]),
        supplied=metric(supplied, rgb, surface, mask, row["seed"]),
    )


def score_and_seal(task):
    path = Path("/case_scores") / f'{task["id"]}.json'
    record = dict(id=task["id"], model_receipt_sha256=task["receipt_sha256"])
    try:
        record.update(status="scored", geometry=score(task))
    except Exception as exc:
        record.update(status="score_error", error=f"{type(exc).__name__}: {exc}")
    seal(path, record)
    print(record["status"], task["id"], record.get("error", ""), flush=True)


def inside():
    with ProcessPoolExecutor(max_workers=SCORE_WORKERS, mp_context=get_context("spawn")) as pool:
        for _ in pool.map(score_and_seal, read(Path("/scoring_plan.json"))["tasks"]):
            pass


def launch(dataset, tasks, predictions, packets, score_dir):
    pending = [task for task in tasks if not (score_dir / f'{task["id"]}.json').is_file()]
    if not pending:
        return
    name = "tco-six120-score-" + uuid4().hex[:12]
    logs = PRIVATE / "scoring" / dataset / name
    plan = logs / "plan.json"
    seal(plan, dict(predictions_sha256=sha(predictions), tasks=pending))
    score_dir.mkdir(parents=True, exist_ok=True)
    cmd = docker_base(name)
    cmd[cmd.index("--label") + 1] = f"tco.study={STUDY}-reference-score"
    cmd[cmd.index("--cpus") + 1] = str(SCORE_WORKERS * 2)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        cmd[cmd.index(key + "=3")] = key + "=2"
    cmd[cmd.index("create")] = "run"
    cmd.insert(cmd.index("run") + 1, "--rm")
    cmd += mount(plan, "/scoring_plan.json") + mount(packets / "model", "/model_packets")
    cmd += mount(packets / "reference", "/reference_packets") + mount(PRIVATE / "cases", "/cases")
    cmd += mount(score_dir, "/case_scores", True)
    cmd += [IMAGE, "python", "-B", "-u", "scripts/score_tco_six120.py", "--inside"]
    with (logs / "stdout.log").open("xb") as log:
        try:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180 + 360 * len(pending))
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=20, capture_output=True)


def run(dataset):
    from run_tco_six120 import collect, dataset_selectors, read_shard, read_study

    study = read_study()
    require(dataset in dataset_selectors(study), "Choose a preregistered dataset")
    shard = read_shard(dataset)
    predictions = PUBLIC / dataset / "predictions.json"
    release = read(predictions)
    require(release == collect(shard, require_finished=True), "Dataset prediction release differs from receipts")
    tasks = [row for row in release["rows"] if row["status"] == "completed"]
    score_dir = PRIVATE / "scores" / dataset
    with host_lock():
        launch(dataset, tasks, predictions, Path(shard["packets"]), score_dir)
        records = []
        for row in release["rows"]:
            if row["status"] != "completed":
                records.append(dict(row, score_status="prediction_missing"))
                continue
            path = score_dir / f'{row["id"]}.json'
            result = read(path)
            require(result["id"] == row["id"] and result["model_receipt_sha256"] == row["receipt_sha256"],
                    "Scored receipt differs from sealed prediction")
            result = dict(row, score_status=result["status"], score_sha256=sha(path),
                          geometry=result.get("geometry"), score_error=result.get("error"))
            records.append(result)
        seal(PUBLIC / dataset / "rows.json", dict(study_sha256=sha(REGISTER), dataset=dataset,
             dataset_manifest_sha256=sha(shard_path(dataset)), predictions_sha256=sha(predictions), rows=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        inside()
    else:
        run(args.dataset)


if __name__ == "__main__":
    main()
