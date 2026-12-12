"""Replay the preregistered focal-aspect transfer on completed model caches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import subprocess
from uuid import uuid4
from zipfile import ZipFile

from score_tco_spacing_3080 import require
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


REGISTRATION = ROOT / "docs/TCO_CAMERA_RELIABILITY_ASPECT_TRANSFER.md"
RUNS = Path("E:/ResearchData/TCO/runs")
PREPARATION = RUNS.parent / "preparation"
STUDY = "tco_camera_reliability_v1"
WORK = RUNS / STUDY / "aspect_transfer"
PUBLIC = ROOT / "results" / STUDY
SCORES = ("frozen_supplied", "native", "supplied_focal", "aspect_repair")
ENDPOINTS = ("accuracy_mm", "completeness_mm")


def mounted(path):
    for source, target in ((RUNS, "/runs"), (PREPARATION, "/preparation")):
        if path.is_relative_to(source):
            return target + "/" + path.relative_to(source).as_posix()
    raise ValueError(f"Unpinned mount: {path}")


def model(directory, receipt_sha=None):
    receipt = directory / "complete.json"
    digest = sha(receipt)
    require(receipt_sha is None or digest == receipt_sha, f"Changed receipt: {directory}")
    return dict(directory=mounted(directory), sha256=digest)


def window_task(panel, window, root, frozen, adapted, aspect, controls, source):
    return dict(panel=panel, window=window, source=source, aspect=aspect, controls=controls,
                model=mounted(root / window["model_path"]), reference=mounted(root / window["reference_path"]),
                frozen=frozen, adapted=adapted)


def square(window):
    h, w = window["raster"]
    return dict(ratios=[(w / 640) / (h / 480)] * 5, native_wh=[640, 480], origin="7-Scenes square source camera")


def earlier_tasks():
    from run_tco_spacing_294 import SCRATCH, STUDY as SPACING
    from run_tco_spacing_camera_swaps import source_plan

    root = SCRATCH / "inputs"
    windows = {window["id"]: window for window in read(root / "manifest.json")["windows"]}
    plan = source_plan("224x294", SCRATCH, SPACING)
    status, tasks = [], []
    for entry in plan["windows"]:
        slug = entry["window_id"]
        window = windows[slug]
        status.append(dict(id=slug, panel="earlier_low", attempts=entry["source_rows"]))
        sources = entry["tasks"]
        if "TCO40" not in sources or "FrozenSupplied" not in sources:
            continue
        ref, att = [sources[key] for key in ("FrozenSupplied", "TCO40")]
        frozen = model(SCRATCH / "cases" / ref["attempt_path"] / "model", ref["receipt_sha256"])
        adapted = model(SCRATCH / "cases" / att["attempt_path"] / "model", att["receipt_sha256"])
        controls = {name: dict(scores=source["archive"], sha256=source["archive"]["score_sha256"])
                    for name, source in (("frozen_supplied", ref), ("native", att))}
        tasks.append(window_task("earlier_low", window, root, frozen, adapted, square(window), controls, "archive"))
    require(len(status) == 12, "Earlier roster changed")
    return status, tasks


def recovery_control(task, name):
    from score_tco_camera_reliability_raster import OUT, task_path

    path = OUT / task_path(task).name
    if not path.is_file():
        return None
    receipt = read(path)
    require(receipt["task"] == task, f"Recovery comparator differs: {path}")
    return dict(scores=receipt["scores"][name], sha256=sha(path))


def standard_tasks():
    from score_tco_camera_reliability_raster import REGISTER, collect
    from score_tco_camera_reliability_a40 import CLOUD, cloud_rows

    record = read(REGISTER)
    rows = collect(record, "recovery")
    if CLOUD.is_dir():
        rows.extend(cloud_rows(record))
    by_window = {}
    for entry in rows:
        if entry["cohort"] == "fresh":
            by_window.setdefault(entry["job"]["slug"], []).append(entry)
    status, tasks = [], []
    for slug, entries in by_window.items():
        frozen, = [entry for entry in entries if entry["job"]["method"] == "FrozenVGGT"]
        attempts = {entry["source"]: dict(status=entry["status"], job=entry["job"]["id"],
                                          terminals=[{key: value for key, value in attempt.items() if key in
                                                      ("status", "terminal_sha256", "complete_sha256", "occupied_seconds")}
                                                     for attempt in entry["attempts"]])
                    for entry in entries if entry["job"]["method"] == "TCO40"}
        status.append(dict(id=slug, panel="fresh_standard", attempts=attempts))
        if "score_task" not in frozen:
            continue
        ref = frozen["score_task"]
        for source in ("standard", "recovery", "a40_recovery", "a40_anchor"):
            candidate = next((entry for entry in entries if entry["source"] == source
                              and entry["job"]["method"] == "TCO40" and "score_task" in entry), None)
            if candidate is None:
                continue
            att = candidate["score_task"]
            require(all(att["window"][key] == ref["window"][key] for key in
                        ("id", "input_file_sha256", "reference_file_sha256")), "Recovery and baseline windows differ")
            controls = {name: cached for name, cached in (
                ("frozen_supplied", recovery_control(ref, "supplied")),
                ("native", recovery_control(att, "native")),
                ("supplied_focal", recovery_control(att, "supplied_focal")),
            ) if cached is not None}
            window = att["window"]
            tasks.append(window_task("fresh_standard_anchor" if source == "a40_anchor" else "fresh_standard",
                                     window, RUNS / att["packet_root"],
                                     model(RUNS / ref["case"] / "model", ref["receipt_sha256"]),
                                     model(RUNS / att["case"] / "model", att["receipt_sha256"]),
                                     square(window), controls, source))
    require(len(status) == 12, "Fresh standard roster changed")
    return status, tasks


def policy_aspect(row, locked, lock):
    import numpy as np
    from tco_hypersim_geometry import GL_TO_CV, camera_from_metadata

    h, w = row["raster"]
    if row["dataset"] == "arkitscenes":
        file = "lowres_wide_intrinsics.zip"
        source = PREPARATION / STUDY / "arkit_publisher" / str(row["video"]) / file
        with ZipFile(source) as archive:
            require(archive.namelist() == locked["members"][file], "Calibration members differ from policy lock")
            payloads = [archive.read(name) for name in locked["members"][file]]
        native = np.array([[float(value) for value in payload.decode("ascii").split()] for payload in payloads])
        require(np.isfinite(native).all() and (native[:, :4] > 0).all(), "Invalid published ARKit calibration")
        require(np.all(native[:, :2] == native[0, :2]) and (w, h) == (518, 14 * round(518 * native[0, 1] / native[0, 0] / 14)),
                "ARKit sampling raster does not close")
        nw, nh = native[0, :2]
        ratios = (native[:, 2] / native[:, 3] * (w / nw) / (h / nh)).tolist()
        details = dict(member_sha256=[sha256(value).hexdigest() for value in payloads],
                       source_archive=locked["archive_sources"][file], origin="ARKit publisher native calibration")
    else:
        file = "contrib/mikeroberts3000/metadata_camera_parameters.csv"
        source = PREPARATION / "tco_five_view_avg_lora_v1/hypersim_publisher/metadata" / file.replace("/", "__")
        require(sha(source) == lock["publisher_metadata_sha256"][file], "Hypersim metadata hash changed")
        with source.open(encoding="utf-8", newline="") as stream:
            camera, = [entry for entry in csv.DictReader(stream) if entry["scene_name"] == row["publisher_scene"]]
        view = camera_from_metadata(camera)
        nw, nh = view["size"]
        require(tuple(view["raster"]) == (w, h), "Hypersim sampling raster does not close")
        pixel_to_uv = np.array([[2 / nw, 0, 1 / nw - 1], [0, -2 / nh, 1 - 1 / nh], [0, 0, 1]])
        ray_map = np.array([[float(camera[f"M_cam_from_uv_{i}{j}"]) for j in range(3)] for i in range(3)])
        projection = np.linalg.inv(GL_TO_CV @ ray_map @ pixel_to_uv)
        projection /= projection[2, 2]
        derivative = projection[:2, :2] - np.outer(projection[:2, 2], projection[2, :2])
        require(np.isfinite(derivative).all() and (derivative.diagonal() > 0).all(), "Invalid central derivative")
        ratios = [float(derivative[0, 0] / derivative[1, 1] * (w / nw) / (h / nh))] * 5
        details = dict(rectification_zoom=view["zoom"], origin="Hypersim publisher central rectification derivative")
    with np.load(row["packet"], allow_pickle=False) as packet:
        k = packet["intrs"].astype(float)
        require(np.isfinite(k).all() and np.all(k[:, (0, 1, 2, 2), (1, 0, 0, 1)] == 0)
                and np.all(k[:, 2, 2] == 1), "Prepared policy camera is not zero-skew pinhole")
        measured = k[:, 0, 0] / k[:, 1, 1]
    require(np.allclose(ratios, measured, atol=0, rtol=1e-5), "Publisher aspect does not close to locked camera")
    return dict(ratios=ratios, native_wh=[int(nw), int(nh)], source_sha256=sha(source),
                max_aspect_relative_error=float(np.max(np.abs(np.array(ratios) / measured - 1))), **details)


def policy_tasks():
    from run_tco_camera_reliability_policy_noise import PREP, SCRATCH, completed, make_job, policy_windows

    status, tasks = [], []
    for row in policy_windows():
        slug = row["slug"]
        dataset = "arkit" if row["dataset"] == "arkitscenes" else "hypersim"
        lock_path = PUBLIC / "policy" / f"{dataset}_window_lock.json"
        lock = read(lock_path)
        member = "video" if dataset == "arkit" else "scene"
        key = row["video"] if dataset == "arkit" else row["publisher_scene"]
        locked, = [entry for entry in lock["windows"] if entry[member] == key]
        entry = dict(id=slug, panel="heldout", dataset=row["dataset"], attempts={})
        status.append(entry)
        try:
            aspect = policy_aspect(row, locked, lock)
            entry.update(metadata_eligible=True, aspect=aspect)
        except (OSError, ValueError, KeyError) as exc:
            entry.update(metadata_eligible=False, metadata_reason=str(exc))
            continue
        window = {k: v for k, v in row.items() if k not in ("packet", "name")}
        window.update(id=slug, model_path=f"model/{slug}.npz", reference_path=f"reference/{slug}.npz", seed=7)
        for storage in ("policy", "policy_a40"):
            folders = {}
            entry["attempts"][storage] = {}
            for method in ("FrozenVGGT", "TCO40"):
                job, _ = make_job("policy", row, method)
                home = SCRATCH / storage / job["id"]
                folders[method] = completed(home, job)
                terminals = []
                for terminal in sorted(home.glob("attempt_*/terminal.json")):
                    value = read(terminal)
                    terminals.append(dict(status=value["status"], sha256=sha(terminal),
                                          output_receipt_sha256=value.get("receipt_sha256")))
                state = "completed" if folders[method] else terminals[-1]["status"] if terminals else "pending"
                entry["attempts"][storage][method] = dict(status=state, terminals=terminals)
            if not all(folders.values()):
                continue
            frozen, adapted = (model(folders[key]) for key in ("FrozenVGGT", "TCO40"))
            score = PUBLIC / "policy" / ("cells" if storage == "policy" else "a40_cells") / f"{slug}.json"
            controls = {}
            if score.is_file():
                value = read(score)
                for label, published_name, method, receipt in (
                    ("frozen_supplied", "FrozenSupplied", "FrozenVGGT", frozen),
                    ("supplied_focal", "TCO40SuppliedFocal", "TCO40", adapted),
                    ("native", "TCO40Native", "TCO40", adapted),
                ):
                    if published_name not in value["scores"]:
                        continue
                    require(value["provenance"][method]["receipt_sha256"] == receipt["sha256"],
                            f"Policy comparator provenance differs: {score}")
                    controls[label] = dict(scores=value["scores"][published_name], sha256=sha(score))
            tasks.append(window_task("heldout", window, PREP, frozen, adapted, aspect, controls, storage))
            break
    require(len(status) == 6, "Incomplete policy roster")
    return status, tasks


def receipt_key(task):
    return f"{task['panel']}__{task['window']['id']}__{task['source']}.json"


def score_task(task):
    import numpy as np
    import torch
    from run_tco_fixed_camera import cloud
    from score_tco_camera_reliability_policy_noise import measure, model_input, render, score_prediction

    require(not torch.cuda.is_available(), "CPU scoring must be isolated")
    torch.set_num_threads(1)
    row = task["window"]
    packet, truth = model_input(Path(task["model"]), Path(task["reference"]), row)
    adapted, ap = score_prediction(Path(task["adapted"]["directory"]), task["adapted"]["sha256"])
    frozen, fp = score_prediction(Path(task["frozen"]["directory"]), task["frozen"]["sha256"])
    depth = torch.from_numpy(adapted["depth"]).reshape(1, 5, *row["raster"])
    pose = torch.from_numpy(adapted["extrinsics"]).reshape(1, 5, -1, 4)
    original = torch.from_numpy(adapted["intrinsics"]).reshape(1, 5, 3, 3)
    repaired = original.clone()
    repaired[0, :, 0, 0] = original[0, :, 1, 1] * original.new_tensor(task["aspect"]["ratios"])
    native = cloud(depth, pose, original)
    np.testing.assert_allclose(native, adapted["canonical"], atol=2e-5, rtol=2e-5)
    scores = {arm: cached["scores"] for arm, cached in task["controls"].items()}
    if "frozen_supplied" not in scores:
        scores["frozen_supplied"] = measure(render(frozen, packet, "supplied"), truth)
    if "supplied_focal" not in scores:
        scores["supplied_focal"] = measure(render(adapted, packet, "focal"), truth)
    if "native" not in scores:
        scores["native"] = measure(native, truth)
    scores["aspect_repair"] = measure(cloud(depth, pose, repaired), truth)
    points = int(truth["valid_mask"].sum())
    require(all(value["valid_points"] == points and all(np.isfinite(value[k]) and value[k] > 0 for k in ENDPOINTS)
                for value in scores.values()), "Different score support or invalid error")
    target = Path("/aspect_scores") / receipt_key(task)
    temp = target.with_suffix(".tmp")
    seal(temp, dict(task=task, result=dict(scores=scores, frozen=fp, adapted=ap, focal_fx_before=original[0, :, 0, 0].tolist(),
                                         focal_fx_after=repaired[0, :, 0, 0].tolist(),
                                         focal_fy=original[0, :, 1, 1].tolist(),
                                         canonical_replay_max_abs=float(np.max(np.abs(native - adapted["canonical"]))))))
    temp.rename(target)
    print(target.name, flush=True)


def launch(tasks, workers):
    from run_tco_final_ln_local import DOCKER, docker_base, mount

    name = "tco-aspect-transfer-" + uuid4().hex[:10]
    attempt = WORK / name
    plan = attempt / "tasks.json"
    seal(plan, tasks)
    command = docker_base(name)
    command[command.index("--label") + 1] = "tco.study=camera_reliability_aspect_transfer"
    command[command.index("--cpus") + 1] = str(workers)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        command[command.index(key + "=3")] = key + "=1"
    command[command.index("create"):command.index("create") + 1] = ["run", "--rm"]
    command += mount(plan, "/aspect_tasks.json") + mount(RUNS, "/runs") + mount(PREPARATION, "/preparation")
    command += mount(WORK / "scores", "/aspect_scores", True)
    command += [IMAGE, "python", "-B", "-u", f"scripts/{Path(__file__).name}", "--inside", "--workers", str(workers)]
    print(f"Aspect replay log: {attempt / 'stdout.log'}", flush=True)
    with (attempt / "stdout.log").open("xb") as log:
        try:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=240 + 900 * len(tasks))
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--availability-only", action="store_true")
    args = parser.parse_args()
    if args.inside:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            list(pool.map(score_task, read("/aspect_tasks.json")))
        return
    from run_tco_camera_reliability_policy_noise import committed

    committed(REGISTRATION)
    status, tasks = [], []
    for finder in (earlier_tasks, standard_tasks, policy_tasks):
        inventory, available = finder()
        status.extend(inventory)
        tasks.extend(available)
    print(f"Found {len(tasks)} cached pairs and {len(status)} registered windows", flush=True)
    if args.availability_only:
        print([entry for entry in status if entry["panel"] == "heldout"], flush=True)
        return
    from report_tco_camera_reliability_aspect_transfer import publish

    (WORK / "scores").mkdir(parents=True, exist_ok=True)
    pending = []
    for task in tasks:
        path = WORK / "scores" / receipt_key(task)
        if path.is_file():
            saved = read(path)["task"]
            require(all(saved[k] == task[k] for k in ("window", "aspect", "frozen", "adapted")),
                    f"Score provenance changed: {path}")
        else:
            pending.append(task)
    if pending:
        launch(pending, args.workers)
    publish(status, tasks)


if __name__ == "__main__":
    main()
