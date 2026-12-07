"""Generate and score the zero-update VGGT native control for the registered six120 windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import subprocess
from time import perf_counter, sleep
from uuid import uuid4

from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


REGISTER = ROOT / "manifests/tco_six120_forty_v1.json"
CHECKPOINT = Path("E:/ResearchData/TCO/checkpoints/VGGT-1B")
QUALIFICATION = Path("E:/ResearchData/TCO/runs/tco_six120_frozen_native_both_v1")
WORK = Path("E:/ResearchData/TCO/runs/tco_six120_frozen_native_both_uncached_v1")
PUBLIC = ROOT / "results/tco_six120_forty_v1/frozen_native"
MOUNT = Path("/frozen")
PLAN = "roster.json"
WORKER = Path(__file__).resolve()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_plan(study):
    fields = ("slug", "room", "site_group", "frames", "input_file_sha256", "input_sha256",
              "reference_file_sha256", "reference_sha256", "valid_reference_points_per_view")
    rows = []
    shards = {}
    original = ROOT / "manifests/tco_six120_v1"
    for dataset in study["dataset_dispatch_order"]:
        group = study["groups"][dataset]
        path = original / f"{dataset}.json"
        digest = sha(path)
        require(digest == group["original_shard"]["sha256"], f"Changed shard: {dataset}")
        shard = read(path)
        require(shard["packets"] == group["packets"] and
                [window for window, _ in shard["schedule"]] ==
                [window for window, _ in group["schedule"]], f"Different study windows: {dataset}")
        shards[dataset] = digest
        for window, _ in group["schedule"]:
            row = {key: window[key] for key in fields}
            rows.append(dict(row, dataset=dataset, seed=study["seed"], site_id=row["site_group"]))
    require(len(rows) == study["case_count"] == len({(row["dataset"], row["slug"]) for row in rows}) == 120,
            "Incomplete or duplicate six120 roster")
    return dict(rows=rows, registration_sha256=sha(REGISTER), original_shards=shards,
                worker_sha256=sha(WORKER), checkpoint_sha256=study["runtime"]["checkpoint_sha256"],
                evaluator_sha256=sha(ROOT / "scripts/score_tco_fixed_camera.py"),
                evaluation_driver_sha256=sha(ROOT / "scripts/run_experiment.py"),
                frozen_source_sha256=sha(ROOT / "third_party/TCO/base_models/vggt/vggt/models/vggt.py"),
                docker_image=IMAGE, optimizer_updates=0, autocast_weight_cache=False, rental_compute_usd=0)


def output_path(row, branch, extension):
    return MOUNT / branch / row["dataset"] / (row["slug"] + extension)


def packet_path(row, branch):
    return Path("/packets") / row["dataset"] / branch / (row["slug"] + ".npz")


def predict():
    import numpy as np
    import torch
    from run_tco_courtyard_camera import seed_model
    from run_tco_final_ln_model import inputs, warm_local
    from run_tco_fixed_camera import cloud
    from run_tco_frozen_prefix import CHECKPOINT as MOUNTED_CHECKPOINT, export, signature
    from utils.geometry import extrinsics_to_se3, pose_encoding_to_extri_intri
    from vggt.models.vggt import VGGT

    plan = read(MOUNT / PLAN)
    pending = [row for row in plan["rows"] if not output_path(row, "prediction", ".json").is_file()]
    if not pending:
        return
    allocation_fraction = warm_local()
    load_start = perf_counter()
    model = VGGT.from_pretrained(MOUNTED_CHECKPOINT, enable_track=False).eval().cuda()
    torch.cuda.synchronize()
    print(f"Loaded frozen VGGT in {perf_counter() - load_start:.2f}s", flush=True)
    cuda_runtime = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                        cuda=torch.version.cuda, allocation_fraction=allocation_fraction)
    for row in pending:
        data, digest = inputs(packet_path(row, "model"), row["input_file_sha256"], fixed=False)
        require(digest == row["input_sha256"], f"Changed decoded input: {row['slug']}")
        seed_model(row["seed"])
        torch.cuda.manual_seed(row["seed"])
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            prediction = model(data["images"].cuda().unsqueeze(0))
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            extr, intr = pose_encoding_to_extri_intri(prediction["pose_enc"],
                                                     image_size_hw=data["images"].shape[-2:],
                                                     build_intrinsics=True)
            extr = extrinsics_to_se3(extr)
            arrays = dict(canonical=cloud(prediction["depth"], extr, intr),
                          world_points=export(prediction["world_points"][0]),
                          depth=export(prediction["depth"]), extrinsics=export(extr), intrinsics=export(intr))
        del prediction
        elapsed = perf_counter() - start
        require(all(np.isfinite(arrays[key]).all() for key in ("canonical", "world_points")),
                f"Invalid frozen points: {row['slug']}")
        path = output_path(row, "prediction", ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with partial.open("wb") as f:
            np.savez(f, **arrays)
        partial.replace(path)
        seal(path.with_suffix(".json"), dict(row, inference_seconds=elapsed, optimizer_updates=0,
             prediction_sha256=sha(path), output_array_sha256=signature(arrays),
             peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), runtime=cuda_runtime,
             roster_sha256=sha(MOUNT / PLAN), checkpoint_sha256=plan["checkpoint_sha256"]))
        print(f"Predicted {row['dataset']} {row['slug']} in {elapsed:.2f}s", flush=True)


def score(row):
    import numpy as np
    import torch
    from prepare_tco_final_ln_data import array_signature
    from score_tco_fixed_camera import metric

    require(not torch.cuda.is_available(), "Reference scoring must be CPU-only")
    out = output_path(row, "score", ".json")
    if out.is_file():
        return
    path = output_path(row, "prediction", ".npz")
    receipt = read(path.with_suffix(".json"))
    require(receipt["prediction_sha256"] == sha(path) and receipt["optimizer_updates"] == 0 and
            receipt["roster_sha256"] == sha(MOUNT / PLAN) and
            all(receipt[key] == value for key, value in row.items()), f"Changed frozen prediction: {row['slug']}")
    model = packet_path(row, "model")
    reference = packet_path(row, "reference")
    require(sha(model) == row["input_file_sha256"] and sha(reference) == row["reference_file_sha256"],
            f"Changed evaluation packets: {row['slug']}")
    with np.load(model, allow_pickle=False) as source:
        rgb, poses, intrinsics = source["images"], source["extrs"], source["intrs"]
    with np.load(reference, allow_pickle=False) as source:
        surface, mask = source["pointclouds"], source["valid_mask"]
    require(array_signature(dict(rgb=rgb, poses=poses, intrinsics=intrinsics)) == row["input_sha256"] and
            array_signature(dict(surface=surface, mask=mask)) == row["reference_sha256"] and
            mask.reshape(5, -1).sum(1).tolist() == row["valid_reference_points_per_view"],
            f"Changed evaluation arrays or mask: {row['slug']}")
    with np.load(path, allow_pickle=False) as source:
        require(array_signature(dict(source)) == receipt["output_array_sha256"], f"Changed outputs: {row['slug']}")
        native = metric(source["canonical"], rgb, surface, mask, row["seed"])
        direct = metric(source["world_points"], rgb, surface, mask, row["seed"])
    seal(out, dict(receipt, status="completed", score_status="scored", geometry=dict(native=native, direct=direct),
                   prediction_receipt_sha256=sha(path.with_suffix(".json"))))
    print(f"Scored {row['dataset']} {row['slug']} in "
          f"{native['scoring_seconds'] + direct['scoring_seconds']:.2f}s", flush=True)


def launch(study, phase, workers):
    from run_tco_final_ln_local import docker_base, mount

    name = "tco-six120-frozen-" + phase + "-" + uuid4().hex[:8]
    gpu = phase == "predict"
    cmd = docker_base(name, gpu)
    cmd[cmd.index("--label") + 1] = "tco.frozen=" + phase
    cmd[cmd.index("create")] = "run"
    cmd.insert(cmd.index("run") + 1, "--rm")
    if gpu:
        cmd += mount(CHECKPOINT, "/data/checkpoints/VGGT-1B")
    else:
        cmd[cmd.index("--cpus") + 1] = str(workers * 2)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            cmd[cmd.index(key + "=3")] = key + "=2"
    cmd += mount(WORK, MOUNT.as_posix(), True)
    for name, group in study["groups"].items():
        packets = Path(group["packets"])
        cmd += mount(packets / "model", f"/packets/{name}/model")
        if not gpu:
            cmd += mount(packets / "reference", f"/packets/{name}/reference")
    cmd += [IMAGE, "python", "-B", "-u", "scripts/" + WORKER.name, "--inside", phase,
            "--workers", str(workers)]
    start = perf_counter()
    subprocess.run(cmd, check=True)
    print(f"Finished {phase} in {perf_counter() - start:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("predict", "score", "all"), default="all")
    parser.add_argument("--inside", choices=("predict", "score"), help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.inside == "predict":
        predict()
        return
    if args.inside == "score":
        pending = read(MOUNT / PLAN)["rows"]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            while pending:
                ready = [row for row in pending if output_path(row, "prediction", ".json").is_file()]
                if not ready:
                    sleep(3)
                    continue
                list(pool.map(score, ready))
                ready_keys = {(row["dataset"], row["slug"]) for row in ready}
                pending = [row for row in pending if (row["dataset"], row["slug"]) not in ready_keys]
        return

    from run_profiled_d1_local import host_lock
    from run_tco_courtyard_camera_local import check_device_available
    from run_tco_final_ln_local import device

    study = read(REGISTER)
    plan = make_plan(study)
    seal(WORK / PLAN, plan)
    if args.phase in ("predict", "all"):
        require(sha(CHECKPOINT / "model.safetensors") == plan["checkpoint_sha256"], "Changed VGGT checkpoint")
        with host_lock():
            check_device_available()
            print(device(), flush=True)
            launch(study, "predict", args.workers)
    if args.phase in ("score", "all"):
        launch(study, "score", args.workers)
        rows = [read(WORK / "score" / row["dataset"] / (row["slug"] + ".json")) for row in plan["rows"]]
        qualification = []
        for row in rows:
            control = QUALIFICATION / "prediction" / row["dataset"] / (row["slug"] + ".json")
            if control.is_file():
                cached = read(control)
                require(cached["output_array_sha256"] == row["output_array_sha256"],
                        f"Uncached autocast changed predictions: {row['slug']}")
                qualification.append(dict(dataset=row["dataset"], slug=row["slug"],
                                          cached_receipt_sha256=sha(control),
                                          cached_seconds=cached["inference_seconds"],
                                          uncached_seconds=row["inference_seconds"],
                                          output_array_sha256=row["output_array_sha256"]))
        if QUALIFICATION.exists():
            require({item["dataset"] for item in qualification} >= {"kitti", "argoverse2"},
                    "Expected verification on both registered raster sizes")
        fields = dict(plan)
        fields.pop("rows")
        seal(PUBLIC / "rows.json", dict(fields, rows=rows, roster_sha256=sha(WORK / PLAN),
                                       autocast_cache_qualification=qualification))
        print(f"Published {len(rows)} frozen VGGT native scores", flush=True)


if __name__ == "__main__":
    main()
