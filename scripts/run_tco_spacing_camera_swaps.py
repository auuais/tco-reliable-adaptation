"""Replay post-hoc camera substitutions with sealed spacing depths on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from multiprocessing import get_context
from pathlib import Path
import subprocess
from uuid import uuid4

from score_tco_spacing_3080 import require
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


RUNS = Path("E:/ResearchData/TCO/runs")
OUTPUT = RUNS / "spacing_camera_swaps_v1"
PANELS = {"392x518": ("five_view_spacing_3080_v1", "tco_matched_spacing_v1"),
          "224x294": ("five_view_spacing_3080_294_v1", "tco_matched_spacing_294_v1")}
METHODS = ("FrozenSupplied", "TCO10", "TCO40")
METRICS = ("accuracy_mm", "completeness_mm")


def source_plan(panel, scratch, study):
    from report_tco_matched_spacing import history
    from run_tco_spacing_294 import verify_record as verify_small
    from run_tco_spacing_3080 import verify_record as verify_primary

    register = ROOT / "manifests" / (study + ".json")
    source = ROOT / "results" / study / "results.json"
    report = read(source)
    verify = verify_primary if panel == "392x518" else verify_small
    manifest, jobs = verify(read(register))
    windows = read(manifest)["windows"]
    require(report["windows"] == windows and report["registration_sha256"] == sha(register)
            and report["input_manifest_sha256"] == sha(manifest) == sha(scratch / "inputs/manifest.json"),
            f"Changed source registration, report or roster: {panel}")
    public = {(row["window_id"], row["method"]): row for row in report["rows"]}
    jobs_by_window = {(job["slug"], job["method"]): job for job in jobs}
    planned = []
    for window in windows:
        wid = window["id"]
        tasks, source_rows = {}, {}
        for method in METHODS:
            archive = public[wid, method]
            physical = "FrozenVGGT" if method == "FrozenSupplied" else method
            job = jobs_by_window[wid, physical]
            attempts, task = history(job, window, scratch)
            require(attempts and archive["job_id"] == job["id"] and archive["status"] == attempts[-1]["status"],
                    f"Changed source status: {panel}/{wid}/{method}")
            source_rows[method] = {key: archive[key] for key in ("job_id", "status")}
            if task is None:
                require(method != "FrozenSupplied", f"Missing supplied control: {panel}/{wid}")
                continue
            score_path = scratch / "scores" / (job["id"] + ".json")
            prior = read(score_path)
            prior_key = "supplied" if method == "FrozenSupplied" else "native"
            require(prior["model_receipt_sha256"] == task["receipt_sha256"] == archive["model_receipt_sha256"]
                    and sha(score_path) == archive["score_sha256"]
                    and all(archive[k] == value for k, value in prior["scores"][prior_key].items()),
                    f"Prior score differs from archived report: {panel}/{wid}/{method}")
            task.update(archive={k: archive[k] for k in (*METRICS, "valid_points", "emitted_points", "protocol",
                                                          "prediction_sha256", "readouts_sha256",
                                                          "final_predicted_scale", "score_sha256")})
            tasks[method] = task
        planned.append(dict(window_id=wid, recording=window["recording"], stride_frames=window["stride_frames"],
                            frames=window["frames"], source_rows=source_rows, tasks=tasks))
    return dict(source_results_sha256=sha(source), input_manifest_sha256=sha(manifest), windows=planned)


def build_readouts(task, method, cases, inputs):
    import numpy as np
    import torch
    from run_tco_fixed_camera import cloud
    from run_tco_frozen_prefix import signature
    from tco_fixed_camera_policy import gauge, homogeneous

    job, archive = task["job"], task["archive"]
    folder = cases / task["attempt_path"] / "model"
    receipt_path = folder / "complete.json"
    require(sha(receipt_path) == task["receipt_sha256"], f"Changed prediction receipt: {job['id']}")
    receipt = read(receipt_path)
    require(all(receipt.get(k) == v for k, v in job.items()) and receipt["completed_adam_updates"] == job["steps"]
            and receipt["rental_compute_usd"] == 0 and receipt["final_predicted_scale"] == archive["final_predicted_scale"],
            f"Changed job or camera gauge: {job['id']}")
    model, prediction, maps = inputs / task["model"], folder / "prediction.npz", folder / "readouts.npz"
    require(sha(model) == job["input_file_sha256"]
            and sha(prediction) == receipt["predictions_sha256"] == archive["prediction_sha256"]
            and sha(maps) == receipt["readouts_sha256"] == archive["readouts_sha256"],
            f"Changed camera or prediction files: {job['id']}")
    with np.load(model, allow_pickle=False) as data, np.load(prediction, allow_pickle=False) as saved, \
            np.load(maps, allow_pickle=False) as readouts:
        require(set(data.files) == {"images", "extrs", "intrs"}, "Model packet contains unexpected arrays")
        images, poses, intrinsics = data["images"], data["extrs"], data["intrs"]
        arrays, canonical = dict(saved), dict(readouts)
    require(signature(dict(rgb=images, poses=poses, intrinsics=intrinsics)) == job["input_sha256"]
            and signature(arrays) == receipt["output_sha256"]
            and signature(canonical) == receipt["readouts_array_sha256"]
            and np.array_equal(arrays["canonical"], canonical["canonical_native"]),
            f"Changed decoded camera or prediction arrays: {job['id']}")
    provenance = {key: archive[key] for key in ("prediction_sha256", "readouts_sha256", "score_sha256")}
    provenance["model_receipt_sha256"] = task["receipt_sha256"]
    if method == "FrozenSupplied":
        return {"native": canonical["canonical_supplied"]}, images, provenance

    depth = torch.from_numpy(arrays["depth"]).reshape(1, 5, *job["raster"])
    native_e = torch.from_numpy(arrays["extrinsics"]).reshape(1, 5, -1, 4)
    native_k = torch.from_numpy(arrays["intrinsics"]).reshape(1, 5, 3, 3)
    supplied_e = homogeneous(torch.from_numpy(poses).float().reshape(1, 5, -1, 4))
    supplied_k = torch.from_numpy(intrinsics).float().reshape(1, 5, 3, 3)
    scale, gauge_record = gauge(supplied_e, native_e)
    expected = receipt["final_predicted_scale"]
    require(gauge_record["pairs"] == expected["pairs"] and math.isclose(float(scale), expected["scale"], rel_tol=2e-5),
            f"CPU and saved camera gauge differ: {job['id']}")
    # The archived both-supplied control used this FP32 camera-derived scalar.
    scaled_depth = depth * depth.new_tensor(expected["scale"])
    native = cloud(depth, native_e, native_k)
    both = cloud(scaled_depth, supplied_e, supplied_k)
    require(np.allclose(native, canonical["canonical_native"], rtol=2e-5, atol=2e-5)
            and np.allclose(both, canonical["canonical_supplied"], rtol=2e-5, atol=2e-5),
            f"CPU unprojection differs from saved canonical maps: {job['id']}")
    provenance.update(gauge=gauge_record, archived_gauge=expected, depth_array_sha256=signature(dict(depth=arrays["depth"])),
                      native_geometry_max_abs_difference=float(np.max(np.abs(native - canonical["canonical_native"]))),
                      supplied_geometry_max_abs_difference=float(np.max(np.abs(both - canonical["canonical_supplied"]))))
    result = dict(native=canonical["canonical_native"], k_only=cloud(depth, native_e, supplied_k),
                  poses_only=cloud(scaled_depth, supplied_e, native_k), both=canonical["canonical_supplied"])
    provenance["geometry_sha256"] = {key: signature(dict(points=points)) for key, points in result.items()}
    return result, images, provenance


def score_window(bundle):
    import numpy as np
    import torch
    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric

    panel, window, path = bundle
    require(not torch.cuda.is_available(), "CPU scorer received a CUDA device")
    root = Path("/archive") / panel
    inputs = root / "inputs"
    methods, parity, provenance = {}, {}, {}
    for method, task in window["tasks"].items():
        maps, images, source = build_readouts(task, method, root / "cases", inputs)
        reference = inputs / task["reference"]
        require(sha(reference) == task["reference_file_sha256"], f"Changed reference file: {path}")
        with np.load(reference, allow_pickle=False) as truth:
            surface, mask = truth["pointclouds"], truth["valid_mask"]
        require(signature(dict(surface=surface, mask=mask)) == task["reference_sha256"]
                and mask.dtype == np.bool_ and mask.shape == surface.shape[:-1]
                and mask.reshape(5, -1).sum(1).tolist() == task["valid_points"] and np.isfinite(surface[mask]).all(),
                f"Changed reference arrays or support: {path}")
        scores = {key: metric(points, images, surface, mask, task["job"]["seed"]) for key, points in maps.items()}
        archive = task["archive"]
        differences = {key: abs(scores["native"][key] - archive[key]) for key in METRICS}
        require(all(value <= 1e-5 for value in differences.values())
                and all(all(score[key] == archive[key] for key in ("valid_points", "emitted_points", "protocol"))
                        for score in scores.values()), f"Replay parity failure: {path}/{method}: {differences}")
        methods[method], parity[method] = scores, differences
        provenance[method] = dict(source, reference_sha256=task["reference_sha256"],
                                  mask_sha256=signature(dict(mask=mask)))
    require(len({p["mask_sha256"] for p in provenance.values()}) == 1, f"Methods changed masks: {path}")
    row = {k: v for k, v in window.items() if k != "tasks"}
    temp = path.with_suffix(".tmp")
    seal(temp, dict(row, methods=methods, parity=parity, provenance=provenance, plan_window=window))
    temp.rename(path)
    print(panel, window["window_id"], list(methods), flush=True)


def launch(output):
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import docker_base, mount

    plan = {panel: source_plan(panel, RUNS / scratch, study) for panel, (scratch, study) in PANELS.items()}
    plan_path = output / "plan.json"
    seal(plan_path, plan)
    name = "tco-spacing-swaps-" + uuid4().hex[:12]
    command = docker_base(name)
    command[command.index("--label") + 1] = "tco.study=spacing_camera_swaps_v1"
    command[command.index("--cpus") + 1] = "12"
    index = command.index("create")
    command[index:index + 1] = ["run", "--rm"]
    command += mount(output, "/swap-output", True)
    for panel, (scratch, _) in PANELS.items():
        for directory in ("cases", "inputs"):
            command += mount(RUNS / scratch / directory, f"/archive/{panel}/{directory}")
    command += [IMAGE, "python", "-B", "-u", "scripts/run_tco_spacing_camera_swaps.py", "--inside"]
    with host_lock(), (output / (name + ".log")).open("wb") as log:
        try:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=4 * 3600)
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)


def inside():
    output = Path("/swap-output")
    plan = read(output / "plan.json")
    cases = output / "cases"
    cases.mkdir(exist_ok=True)
    bundles = [(panel, window, cases / f"{panel}_{window['window_id']}.json")
               for panel, value in plan.items() for window in value["windows"]]
    pending = [bundle for bundle in bundles if not bundle[2].exists()]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as workers:
        list(workers.map(score_window, pending))
    rows = {panel: {k: v for k, v in value.items() if k != "windows"} | dict(windows=[])
            for panel, value in plan.items()}
    for panel, window, path in bundles:
        entry = read(path)
        require(entry.pop("plan_window") == window, f"Cached window comes from different sources: {path}")
        rows[panel]["windows"].append(entry)
    seal(output / "rows.json", dict(panels=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    inside() if args.inside else launch(args.output)
