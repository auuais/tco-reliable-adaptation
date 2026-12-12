"""Generate fixed-image camera perturbations and replay registered TCO workers."""
import argparse
import hashlib
import re
import subprocess
from pathlib import Path
from time import monotonic

import numpy as np

from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha

STUDY = "tco_camera_reliability_v1"
PUBLIC = ROOT / "results" / STUDY
PROTOCOL = PUBLIC / "policy_noise_protocol.json"
SCRATCH = Path("E:/ResearchData/TCO/runs") / STUDY
PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
ARCHIVE = SCRATCH.parent / "tco_fresh_focal_v1"
SMALL_WORKER = "scripts/run_tco_spacing_294_worker.py"
FROZEN_WORKER = "scripts/run_tco_spacing_frozen.py"
FULL_WORKER = "scripts/tco_frontier_40step_worker.py"
NOISE_ORDER = ("focal_up03", "focal_down03", "rot01", "focal_up10", "focal_down10", "rot02")
FOCAL_DIAGONAL = (np.arange(2), np.arange(2))


def load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def signature(arrays):
    digest = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        value = np.ascontiguousarray(array)
        digest.update(repr((name, value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def input_signature(packet):
    return signature(dict(rgb=packet["images"], poses=packet["extrs"], intrinsics=packet["intrs"]))


def perturb(packet, condition, noise_seed, ordinal):
    """Rotate in camera-local coordinates about the optical center; preserve images."""
    from scipy.spatial.transform import Rotation

    rgb, extr, intr = (packet[key] for key in ("images", "extrs", "intrs"))
    extr, intr = extr.copy(), intr.copy()
    if "focal_factor" in condition:
        intr[..., FOCAL_DIAGONAL[0], FOCAL_DIAGONAL[1]] *= condition["focal_factor"]
    if "rotation_deg" in condition:
        stream = np.random.default_rng(np.random.SeedSequence([noise_seed, ordinal]))
        axes = stream.normal(size=(5, 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        matrices = Rotation.from_rotvec(axes * np.deg2rad(condition["rotation_deg"])).as_matrix()
        extr[..., :3, :] = matrices @ extr[..., :3, :]
    return dict(images=rgb, extrs=extr, intrs=intr)


def checked_file(path, expected):
    if sha(path) != expected:
        raise ValueError(f"File digest differs from locked source: {path}")


def committed(path):
    relative = path.relative_to(ROOT).as_posix()
    present = subprocess.check_output(["git", "rev-parse", f"HEAD:{relative}"], text=True, cwd=ROOT).strip()
    actual = subprocess.check_output(["git", "hash-object", "--", relative], text=True, cwd=ROOT).strip()
    if actual != present:
        raise ValueError(f"Commit the prospective record before model access: {relative}")


def stage_noise():
    committed(PROTOCOL)
    protocol = read(PROTOCOL)["noise"]
    roster = []
    for ordinal, window in enumerate(protocol["windows"]):
        slug = window["id"]
        clean = ARCHIVE / "inputs" / "224x294" / window["model_path"]
        checked_file(clean, window["input_file_sha256"])
        source = load_npz(clean)
        if input_signature(source) != window["input_sha256"]:
            raise ValueError(f"Decoded clean input differs: {slug}")
        for name, settings in protocol["grid"].items():
            noisy = perturb(source, settings, protocol["axes_seed"], ordinal)
            raster = list(noisy["images"].shape[-2:])
            destination = SCRATCH / "noise_packets" / f"{slug}_{name}.npz"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                with destination.open("xb") as output:
                    np.savez_compressed(output, **noisy)
            decoded = load_npz(destination)
            if set(decoded) != set(noisy) or any(not np.array_equal(decoded[key], array) for key, array in noisy.items()):
                raise ValueError(f"Perturbed input differs from the generated condition: {slug}/{name}")
            roster.append(dict(slug=slug, name=name, packet=destination.as_posix(), raster=raster,
                               frames=window["frame_ids"], dataset=window["dataset"] if "dataset" in window else "7scenes",
                               room=window["recording"], input_sha256=input_signature(noisy),
                               input_file_sha256=sha(destination), images_sha256=signature({"images": source["images"]})))
    seal(SCRATCH / "noise_jobs.json", dict(protocol_sha256=sha(PROTOCOL), windows=roster))


def policy_windows():
    rows = []
    for cohort, dataset in (("arkit", "arkitscenes"), ("hypersim", "hypersim")):
        packets = PUBLIC / "policy" / f"{cohort}_packets.json"
        committed(packets)
        value = read(packets)
        checked_file(PUBLIC / "policy" / f"{cohort}_window_lock.json", value["window_lock_sha256"])
        wanted = read(PROTOCOL)["policy"]["test_sites"][dataset]
        sites = {row["site_group"] for row in value["windows"]}
        if len(value["windows"]) != wanted or len(sites) != wanted:
            raise ValueError(f"Invalid sealed cohort cardinality for {dataset}")
        for row in value["windows"]:
            path = PREP / "model" / f'{row["slug"]}.npz'
            checked_file(path, row["input_file_sha256"])
            with np.load(path, allow_pickle=False) as saved:
                raster = list(saved["images"].shape[-2:])
            if raster != row["raster"] or row["dataset"] != dataset:
                raise ValueError(f"Held-out raster or cohort differs from the locked packet: {path}")
            rows.append(dict(row, packet=path.as_posix(), name="clean"))
    return rows


def jobs(panel):
    if panel == "noisecontrol":
        registration = PUBLIC / "noise" / "clean_repeat_protocol.json"
        committed(registration)
        record = read(registration)
        checked_file(PROTOCOL, record["protocol_sha256"])
        return [(dict(row, slug=row["id"], name="clean_repeat", room=row["recording"],
                      dataset="7scenes", frames=row["frame_ids"], raster=record["raster"],
                      packet=(ARCHIVE / "inputs" / "224x294" / row["model_path"]).as_posix()), "TCO40")
                for row in record["windows"]]
    if panel == "noise":
        roster = read(SCRATCH / "noise_jobs.json")
        checked_file(PROTOCOL, roster["protocol_sha256"])
        public = PUBLIC/"noise"/"perturbed_packet_hashes.json"
        committed(public)
        locked = read(public)
        portable = [dict((key, value) for key, value in row.items() if key != "packet")
                    for row in roster["windows"]]
        if locked != dict(protocol_sha256=roster["protocol_sha256"], windows=portable):
            raise ValueError("Staged perturbations differ from committed packet digests")
        return [(row, "TCO40") for row in sorted(roster["windows"], key=lambda row: NOISE_ORDER.index(row["name"]))]
    return [(row, method) for row in policy_windows() for method in ("FrozenVGGT", "TCO40")]


def make_job(panel, row, method):
    frozen = method == "FrozenVGGT"
    raster = row["raster"]
    worker = SMALL_WORKER if raster == [224, 294] else FROZEN_WORKER if frozen else FULL_WORKER
    tag = f'reliability_{panel}_{row["slug"]}_{row["name"]}_{method}'
    task = dict(id=tag, slug=row["slug"], method=method, arm="FrozenVGGT" if frozen else "Full40",
                profile="clean", steps=0 if frozen else 40, seed=read(PROTOCOL)["worker_seed"], room=row["room"],
                dataset=row["dataset"], frames=row["frames"], raster=raster,
                input_sha256=row["input_sha256"], input_file_sha256=row["input_file_sha256"],
                model_worker_sha256=sha(ROOT / worker))
    return task, worker


def monitor_extended_attempt(command, docker, name, log_path, attempt, timeout):
    milestones = []
    start = monotonic()
    expression = re.compile(r"^ *([0-9]+) \|", re.MULTILINE)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT) as process:
            while True:
                code = process.poll()
                elapsed = monotonic()-start
                logged = expression.findall(log_path.read_text(encoding="utf-8", errors="replace"))
                if logged and (not milestones or int(logged[-1]) != milestones[-1]["step_loss_logged"]):
                    milestone = dict(elapsed_seconds=elapsed, step_loss_logged=int(logged[-1]))
                    milestones.append(milestone)
                    seal(attempt/f"model_milestone_{len(milestones):02d}.json", milestone)
                    print(name, "step-loss log at", milestone, flush=True)
                if code is not None:
                    return code
                if elapsed >= timeout:
                    subprocess.run([*docker, "rm", "-f", name], capture_output=True, timeout=30, check=False)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    return 124
                try:
                    process.wait(timeout=min(20, timeout-elapsed))
                except subprocess.TimeoutExpired:
                    pass


def run_job(panel, row, method, timeout=1500):
    from run_tco_final_ln_local import docker_base, mount
    from run_tco_fixed_camera_local import WEIGHTS

    task, worker = make_job(panel, row, method)
    packet = Path(row["packet"])
    checked_file(packet, task["input_file_sha256"])
    home = SCRATCH / panel / task["id"]
    if completed(home, task):
        print("Already completed", task["id"], flush=True)
        return
    attempt = home / f"attempt_{len(list(home.glob('attempt_*'))) + 1:02d}"
    attempt.mkdir(parents=True, exist_ok=False)
    seal(attempt / "job.json", task)
    name = task["id"].lower().replace("_", "-")
    command = docker_base(name, gpu=True)
    docker = command[:command.index("create")]
    position = command.index("create")
    command[position:position + 1] = ["run", "--rm"]
    command += mount(WEIGHTS, "/data/checkpoints/VGGT-1B")
    command += mount(packet, "/inputs/room.npz") + mount(attempt, "/case", writable=True)
    command += [IMAGE, "python", "-B", "-u", worker, "--job", "/case/job.json", "--inputs", "/inputs/room.npz",
                "--out", "/case/model"]
    print("Start", task["id"], flush=True)
    start = monotonic()
    log_path = attempt / "docker.log"
    if timeout > 1500:
        code = monitor_extended_attempt(command, docker, name, log_path, attempt, timeout)
    else:
        try:
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, cwd=ROOT)
            code = result.returncode
        except subprocess.TimeoutExpired:
            subprocess.run([*docker, "rm", "-f", name], capture_output=True, timeout=30, check=False)
            code = 124
    receipt = attempt / "model" / "complete.json"
    complete = code == 0 and receipt.is_file()
    seal(attempt / "terminal.json", dict(status="completed" if complete else "failed", process_code=code,
                                        occupied_seconds=monotonic()-start, timeout_seconds=timeout,
                                        worker_log_sha256=sha(log_path),
                                        receipt_sha256=sha(receipt) if complete else None))
    print(task["id"], "complete" if complete else f"failed ({code})", flush=True)


def completed(home, task):
    for attempt in sorted(home.glob("attempt_*"), reverse=True):
        terminal = attempt / "terminal.json"
        if not terminal.exists() or read(terminal)["status"] != "completed":
            continue
        receipt = attempt / "model" / "complete.json"
        checked_file(receipt, read(terminal)["receipt_sha256"])
        data = read(receipt)
        if any(data.get(key) != value for key, value in task.items()) or data["completed_adam_updates"] != task["steps"]:
            raise ValueError(f"Invalid worker receipt: {receipt}")
        return attempt / "model"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "run", "status"))
    parser.add_argument("panel", choices=("noise", "noisecontrol", "policy"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--wall-limit-minutes", type=float)
    parser.add_argument("--extended-local-policy", action="store_true")
    args = parser.parse_args()
    committed(PROTOCOL)
    if args.action == "stage":
        stage_noise()
        return
    roster = jobs(args.panel)
    extended_timeout = None
    if args.extended_local_policy:
        if args.panel != "policy":
            raise ValueError("The local extension is scoped to Full40 held-out jobs")
        extension = PUBLIC / "policy" / "local_extended_attempt_protocol.json"
        committed(extension)
        record = read(extension)
        checked_file(PROTOCOL, record["protocol_sha256"])
        extended_timeout = record["new_occupied_timeout_seconds"]
    if args.action == "status":
        for row, method in roster:
            task, _ = make_job(args.panel, row, method)
            print(task["id"], bool(completed(SCRATCH / args.panel / task["id"], task)))
        return
    from run_tco_final_ln_local import host_lock

    with host_lock():
        pending = []
        for row, method in roster:
            task, _ = make_job(args.panel, row, method)
            if not completed(SCRATCH / args.panel / task["id"], task):
                pending.append((row, method))
        started = monotonic()
        for row, method in pending[:args.limit]:
            if args.wall_limit_minutes is not None and monotonic() - started >= args.wall_limit_minutes * 60:
                break
            timeout = extended_timeout if extended_timeout and method == "TCO40" else 1500
            run_job(args.panel, row, method, timeout)


if __name__ == "__main__":
    main()
