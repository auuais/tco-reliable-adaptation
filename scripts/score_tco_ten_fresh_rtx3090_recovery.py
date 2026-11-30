"""Import and score the five sealed Full10 timeout recoveries in a separate namespace."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from statistics import mean, median
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from run_tco_frontier_portability import ALLOCATOR, KERNEL, WEIGHTS, WRAPPERS
from run_tco_two_track_a_local import committed
from score_tco_frontier_3090_office import retained_members
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


STUDY = "tco_ten_fresh_fixed_v1"
SOURCE = ROOT / "manifests" / (STUDY + ".json")
PREDICTIONS = ROOT / "results" / STUDY / "sealed_model_predictions.json"
CAP_MIB = 20480
DEADLINE = 210
MIN_CUDA_BYTES = 24_000_000_000
ERRORS = ("accuracy_mm", "completeness_mm")
ARMS = ("Full10", "PackedStorage10")


@dataclass(frozen=True)
class RecoveryGPU:
    code: str
    label: str
    bound_device: str = ""
    bound_namespace: str = ""
    compute_capability: tuple = ()

    @property
    def slug(self):
        return "cuda_recovery" if self.code == "cuda" else f"rtx{self.code}_recovery"

    @property
    def device(self):
        return self.bound_device or f"NVIDIA GeForce {self.label}"

    @property
    def namespace(self):
        return self.bound_namespace or f"rtx{self.code}_timeout"

    @property
    def registry(self):
        return ROOT / "manifests" / f"tco_ten_fresh_{self.slug}_v1.json"

    @property
    def private(self):
        return ROOT / "reports" / STUDY / self.slug

    @property
    def public(self):
        return ROOT / "results" / STUDY / self.slug


RTX3090 = RecoveryGPU("3090", "RTX 3090")
RTX3090TI = RecoveryGPU("3090ti", "RTX 3090 Ti")
CUDA = RecoveryGPU("cuda", "CUDA recovery", bound_namespace="cuda_recovery_timeout")
RECOVERY_GPU = {g.code: g for g in (RTX3090, RTX3090TI, CUDA)}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def bind_gpu(profile, device, capability=None):
    if profile.code == CUDA.code:
        need(re.fullmatch(r"[A-Za-z0-9 ._-]{3,80}", device) and capability in ([8, 6], [8, 9]),
             "Invalid portable CUDA device identity or compute capability")
        return RecoveryGPU(CUDA.code, device, device, CUDA.namespace, tuple(capability))
    need(profile.device == device and not capability, "Recovery device identity differs")
    return profile


def timeout_jobs(reg, predictions):
    cases = {row["id"]: row for row in predictions["cases"]}
    jobs = {job["id"]: job for job in reg["jobs"]}
    need(len(cases) == len(predictions["cases"]) == len(jobs) == 72 and cases.keys() == jobs.keys(),
         "Original sealed roster differs")
    selected = {}
    for identifier, job in jobs.items():
        case = cases[identifier]
        if case["status"] != "timeout":
            continue
        attempts = case["attempts"]
        need(job["arm"] == "Full10" and job["steps"] == 10 and len(attempts) == 1
             and attempts[0]["status"] == "timeout" and case["occupied"]["delivered_within_600s"] is False,
             "Case is outside the five sealed Full10 timeouts")
        selected[identifier] = (job, [dict(attempt=1, deadline_seconds=600,
                    start_sha256=attempts[0]["start_sha256"], terminal_sha256=attempts[0]["terminal_sha256"])])
    need(len(selected) == 5, "Expected exactly five local timeouts")
    return selected


def transport(session, gpu=RTX3090):
    need(session["quoted_gpu"] == gpu.device and session["hard_case_deadline_seconds"] == DEADLINE,
         "Collector device or deadline differs from the recovery profile")
    matches = [(path, read(path)) for path in gpu.private.glob("*/transfer.json")]
    matches = [(p, t) for p, t in matches if t["archive_sha256"] == session["transfer_sha256"]]
    need(len(matches) == 1, "Expected one immutable local transport")
    path, transfer = matches[0]
    archive = path.parent / "model_only.tar.gz"
    need(archive.stat().st_size == transfer["bytes"] and sha(archive) == transfer["archive_sha256"]
         and transfer["exact_model_sha256"] == WEIGHTS
         and transfer["renderer"] == KERNEL, "Transport archive, checkpoint or renderer changed")
    with tarfile.open(archive) as tar:
        records = {}
        for key in ("cases", "files"):
            raw = tar.extractfile(key + ".json").read()
            need(hashlib.sha256(raw).hexdigest() == transfer[key + "_sha256"], "Transport manifest hash differs")
            records[key] = json.loads(raw)
    source_hash, seal_hash, policy_hash = sha(SOURCE), sha(PREDICTIONS), sha(gpu.registry)
    policy = read(gpu.registry)
    design = records["cases"]
    predictions = read(PREDICTIONS)
    need(source_hash == predictions["roster_sha256"] == predictions["nominee_sha256"], "Original model seal unbound")
    requested = timeout_jobs(read(SOURCE), predictions)
    cases = records["cases"]["cases"]
    identifiers = [row["job"]["id"] for row in cases]
    need(identifiers == transfer["cases"] == session["requested_case_ids"] == policy["case_ids"]
         and len(identifiers) == len(requested)
         and set(identifiers) == requested.keys(), "Changed or duplicate recovery request")
    device_authorized = policy.get("gpu") == gpu.device
    if gpu.code == CUDA.code:
        sm = list(gpu.compute_capability)
        device_authorized = (policy["gpu_profiles"].get(gpu.device) == session["quoted_compute_capability"]
                             == transfer["gpu_sm"] == design["gpu_sm"] == sm
                             and transfer["cloud_gpu"] == design["cloud_gpu"] == gpu.device
                             and policy["min_device_total_bytes"] == MIN_CUDA_BYTES)
    need(source_hash == policy["primary_registration_sha256"]
         and seal_hash == policy["primary_prediction_seal_sha256"] == design["primary_prediction_seal_sha256"]
         == transfer["primary_prediction_seal_sha256"]
         and policy_hash == design["recovery_policy_sha256"] == transfer["recovery_policy_sha256"]
         and device_authorized and design["cloud_gpu"] == gpu.device
         and policy["cap_mib"] == design["primary_cap_mib"] == CAP_MIB
         and policy["deadline_seconds"] == design["default_model_watchdog_seconds"] == DEADLINE,
         "Recovery policy, transport and case configuration differ")
    for record in cases:
        identifier = record["job"]["id"]
        job, attempts = requested[identifier]
        need(record["job"] == job and record["original_timeout_attempts"] == attempts
             and record["original_registry_sha256"] == source_hash and record["primary_prediction_seal_sha256"] == seal_hash,
             "Transport case does not bind the original timeout")
    return transfer, sha(path), cases


def validate_model(model, job, transfer, gpu=RTX3090):
    runtime = model["runtime"]
    cap = CAP_MIB * 2**20
    total = model["cuda_device_total"]
    need(runtime["gpu"] == gpu.device and model["hardware_namespace"] == gpu.namespace,
         "Model receipt does not match its device-specific recovery profile")
    if gpu in (RTX3090, RTX3090TI):
        need(23 * 2**30 < total <= 25 * 2**30, "Unexpected rated-24-GB GeForce device memory")
    else:
        need(total >= MIN_CUDA_BYTES, "Fallback GPU has less than 24 GB of visible device memory")
        need(runtime["compute_capability"] == list(gpu.compute_capability), "Fallback CUDA capability differs")
        need(total == transfer.get("cuda_device_total", total), "Visible GPU memory changed after renderer smoke")
    need(job["steps"] == 10 and job["arm"] == "Full10" and all(model.get(k) == v for k, v in job.items())
         and model["local_timeout_registration"] == transfer["cases_sha256"]
         and model["cap_mib"] == CAP_MIB and model["cap_bytes"] == cap
         and abs(runtime["fraction"] * total - cap) <= 2048 and model["rental_compute_usd"] is None
         and runtime["torch"] == "2.7.1+cu128" and runtime["cuda"] == "12.8"
         and runtime["allocator"] == ALLOCATOR and runtime["gsplat_sha256"] == model["compiled_renderer_sha256"] == KERNEL
         and model["gsplat_python_sha256"] == WRAPPERS and model["checkpoint_sha256"] == WEIGHTS,
         "Returned model settings, allocator cap, checkpoint or pinned renderer differ")
    order, losses = model["view_permutations"], model["losses"]
    need(model["completed_adam_updates"] == 10 and model["active_counts"] == [384] * 10
         and model["adam_state_counts"] == {"prefix_10": 192, "suffix_10": 192}
         and model["camera_head_calls"] == 12 and model["provided_renderer_calls"] == model["diagnostic_camera_calls"] == 0
         and model["rank"] == 4 and model["alpha"] == 16 and model["lora_lr"] == .0003
         and len(losses) == 10 and all(math.isfinite(value) for value in losses)
         and len(order) == 10 and all(sorted(permutation) == list(range(5)) for permutation in order),
         "Full-scope ten-update adaptation was not completed")
    for field in ("initial_scale", "final_predicted_scale"):
        scale = model[field]["scale"]
        need(math.isfinite(scale) and scale > 0, "Missing or invalid camera-baseline depth multiplier")


def receive(archive, collected, job, transfer, destination, gpu=RTX3090):
    identifier = job["id"]
    need(collected["case"] == identifier and archive.stat().st_size == collected["bytes"]
         and sha(archive) == collected["archive_sha256"], "Returned archive hash or size differs")
    with tarfile.open(archive) as tar:
        entries = retained_members(tar)

        def metadata(name):
            raw = tar.extractfile(entries[name]).read()
            return json.loads(raw), hashlib.sha256(raw).hexdigest()

        start, start_hash = metadata("start.json")
        end, end_hash = metadata("terminal.json")
        occupied = end["occupied_seconds"]
        elapsed = end["elapsed_wall_seconds"]
        need(end == collected["terminal"] and end["id"] == start["id"] == identifier
             and end["cap_mib"] == start["cap_mib"] == CAP_MIB
             and end["hard_deadline_seconds"] == start["hard_deadline_seconds"] == DEADLINE
             and start["hardware_namespace"] == gpu.namespace and start["local_timeout_only"] is True
             and start["cases_sha256"] == transfer["cases_sha256"] and start["files_sha256"] == transfer["files_sha256"]
             and 0 < end["timeout_seconds"] == start["timeout_seconds"] <= DEADLINE - 5
             and math.isfinite(occupied) and math.isfinite(elapsed) and 0 < elapsed <= occupied
             and end["overrun_seconds"] == max(0, occupied - DEADLINE),
             "Returned start, terminal or occupied time differs")
        status = end["status"]
        remote = dict(status=status, archive_sha256=collected["archive_sha256"], start_sha256=start_hash,
                      terminal_sha256=end_hash, occupied_seconds=occupied, cap_mib=CAP_MIB,
                      hard_deadline_seconds=DEADLINE)
        if status != "completed":
            need(status in ("failed", "timeout") and end["complete_sha256"] is None
                 and (occupied <= DEADLINE or status == "timeout"), "Invalid failure or overrun receipt")
            return remote
        model, model_hash = metadata("complete.json")
        need(occupied <= DEADLINE and end["returncode"] == 0 and model_hash == end["complete_sha256"],
             "Completed artifact is unbound or exceeded the deadline")
        validate_model(model, job, transfer, gpu)
        files = {"complete.json": model_hash, "prediction.npz": model["predictions_sha256"],
                 "readouts.npz": model["readouts_sha256"]}
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temporary:
            folder = Path(temporary) / "verified"
            folder.mkdir()
            for name, digest in files.items():
                with (folder / name).open("xb") as output:
                    shutil.copyfileobj(tar.extractfile(entries[name]), output)
                need(sha(folder / name) == digest, "Returned artifact checksum differs")
            if destination.exists():
                need(all(sha(destination / name) == digest for name, digest in files.items()),
                     "Previously imported artifact changed")
            else:
                folder.rename(destination)
        return dict(remote, files_sha256=files)


def import_session(tag, destination, gpu=RTX3090):
    here = gpu.private / "sessions" / tag
    session_file = here / "session.json"
    (here / "imported").mkdir(exist_ok=True)
    session = read(session_file)
    transfer, transfer_hash, cases = transport(session, gpu)
    preflight = None
    device_total = None
    if gpu.code == CUDA.code and (session["collected"] or session.get("gpu_preflight_sha256")):
        path = here / "gpu_preflight.json"
        preflight = sha(path)
        need(preflight == session["gpu_preflight_sha256"], "Hardware smoke result is missing or changed")
        smoke = read(path)
        device_total = smoke["cuda_device_total"]
        gradients = smoke["gradients"]
        need(smoke["status"] == "passed" and smoke["gpu"] == gpu.device
             and smoke["compute_capability"] == list(gpu.compute_capability) and device_total >= MIN_CUDA_BYTES
             and smoke["renderer_sha256"] == KERNEL and smoke["gsplat_python_sha256"] == WRAPPERS
             and smoke["torch"] == "2.7.1+cu128" and smoke["cuda"] == "12.8"
             and math.isfinite(smoke["loss"]) and set(gradients) == {"means", "quats", "scales", "opacities", "colors"}
             and all(value["finite"] is True and math.isfinite(value["norm"]) for value in gradients.values())
             and min(gradients["means"]["norm"], gradients["colors"]["norm"]) > 0,
             "Synchronized renderer smoke does not match the signed runtime")
        transfer = dict(transfer, cuda_device_total=device_total)
    collected = {row["case"]: row for row in session["collected"]}
    need(len(collected) == len(session["collected"]) and collected.keys() <= set(session["requested_case_ids"]),
         "Unexpected or duplicate collector receipt")
    rows = []
    for record in cases:
        job = record["job"]
        identifier = job["id"]
        remote = dict(status="no_collected_terminal")
        if identifier in collected:
            row = collected[identifier]
            need(read(here / (identifier + ".json")) == row, "Conflicting collector receipt")
            remote = receive(here / (identifier + ".tar"), row, job, transfer, here / "imported" / identifier, gpu)
        rows.append(dict(record, remote=remote))
    seal(destination / "returned.json", dict(cases=rows, session_sha256=sha(session_file),
         transfer_receipt_sha256=transfer_hash, transport_sha256=transfer["archive_sha256"],
         cases_sha256=transfer["cases_sha256"], files_sha256=transfer["files_sha256"],
         recovery_registry_sha256=sha(gpu.registry), gpu=gpu.device, hardware_namespace=gpu.namespace,
         compute_capability=list(gpu.compute_capability), gpu_preflight_sha256=preflight, cuda_device_total=device_total,
         primary_registry_sha256=sha(SOURCE), primary_prediction_seal_sha256=sha(PREDICTIONS)))


def score_returns(manifest, imported, prepared, output, gpu=RTX3090):
    import numpy as np
    import torch
    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric

    need(not torch.cuda.is_available(), "Cloud recovery surfaces must be scored on isolated local CPU")
    returned = read(manifest)
    need(returned["gpu"] == gpu.device and returned["hardware_namespace"] == gpu.namespace
         and returned["compute_capability"] == list(gpu.compute_capability),
         "Imported recovery belongs to another hardware profile")
    rows = []
    for case in returned["cases"]:
        job, remote = case["job"], case["remote"]
        row = {k: job[k] for k in ("id", "arm", "dataset", "room", "seed", "steps", "frames",
                                  "input_sha256", "reference_sha256")}
        row.update(status=remote["status"], original_status="timeout", readouts={},
                   remote_occupied_seconds=remote.get("occupied_seconds"), remote_resources={})
        rows.append(row)
        if remote["status"] != "completed":
            continue
        folder = imported / job["id"]
        need(all(sha(folder / name) == digest for name, digest in remote["files_sha256"].items()),
             "Previously imported recovery bytes changed")
        model = read(folder / "complete.json")
        validate_model(model, job, returned, gpu)
        packet = prepared / "model" / (job["slug"] + ".npz")
        reference = prepared / "reference" / packet.name
        need(sha(packet) == job["input_file_sha256"] and sha(reference) == job["reference_file_sha256"],
             "Registered fresh packet hashes changed")
        with np.load(packet, allow_pickle=False) as source, np.load(reference, allow_pickle=False) as truth:
            images, surface, mask = source["images"], truth["pointclouds"], truth["valid_mask"]
            need(signature(dict(rgb=images, poses=source["extrs"], intrinsics=source["intrs"])) == job["input_sha256"]
                 and signature(dict(surface=surface, mask=mask)) == job["reference_sha256"]
                 and mask.dtype == np.bool_ and mask.shape == surface.shape[:-1]
                 and mask.reshape(5, -1).any(axis=1).all() and np.isfinite(surface[mask]).all()
                 and images.shape == (5, 3, *job["raster"]), "Decoded fresh support differs")
        with np.load(folder / "prediction.npz", allow_pickle=False) as p, np.load(folder / "readouts.npz", allow_pickle=False) as q:
            need(signature(dict(p)) == model["output_sha256"] and signature(dict(q)) == model["readouts_array_sha256"]
                 and np.array_equal(p["canonical"], q["canonical_native"]), "Returned point maps differ")
            for endpoint in ("native", "supplied"):
                result = metric(q["canonical_" + endpoint], images, surface, mask, job["seed"])
                del result["scoring_seconds"]
                row["readouts"][endpoint] = result
                prefix = "supplied_" if endpoint == "supplied" else ""
                scene, live, reserved = (model[prefix + k] for k in ("scene_seconds", "peak_allocated", "peak_reserved"))
                cold = model["cold_seconds"] + (scene - model["scene_seconds"])
                need(math.isfinite(scene) and math.isfinite(cold) and 0 < scene <= cold
                     and 0 < live <= CAP_MIB * 2**20 and live <= reserved, "Invalid recovery resource receipt")
                row["remote_resources"][endpoint] = dict(warm_seconds=scene, cold_seconds=cold,
                     peak_allocated_bytes=live, peak_reserved_bytes=reserved)
        row.update(model_receipt_sha256=remote["files_sha256"]["complete.json"],
                   view_permutations=model["view_permutations"], raster=job["raster"],
                   start_depth_multiplier=model["initial_scale"]["scale"],
                   final_depth_multiplier=model["final_predicted_scale"]["scale"])
    seal(output, dict(study=STUDY + f"/{gpu.slug}", rows=rows,
         returned_sha256=sha(manifest), scorer_sha256=sha(Path(__file__)),
         upstream_metric_sha256=sha(ROOT / "scripts/score_tco_fixed_camera.py"),
         primary_prediction_seal_sha256=returned["primary_prediction_seal_sha256"],
         cap_mib=CAP_MIB, hard_deadline_seconds=DEADLINE, gpu=gpu.device, hardware_namespace=gpu.namespace,
         compute_capability=list(gpu.compute_capability),
         scope=f"{gpu.label} Full10 recovery. Geometry supports a separate mixed-device sensitivity. "
               "resource measurements apply only to this device and allowance. The original RTX 3080 timeout outcomes stand."))


def launch(tag, destination, gpu=RTX3090):
    import run_tco_ten_fresh_fixed as fresh
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import docker_base, mount
    from tco_frontier_depth_storage_clean import quiescent

    name = f"tco-ten-fresh-{gpu.code}-score-" + uuid4().hex[:12]
    command = docker_base(name)
    command[command.index("create")] = "run"
    command.insert(command.index("run") + 1, "--rm")
    command[command.index("--label") + 1] = f"tco.study=ten_fresh_{gpu.code}_recovery_cpu"
    command += mount(gpu.private / "sessions" / tag / "imported", "/imported")
    command += mount(fresh.PREP / "model", "/fresh/model")
    command += mount(fresh.PREP / "reference", "/fresh/reference")
    command += mount(destination, "/scores", True)
    with host_lock():
        quiescent()
        try:
            subprocess.run(command + [IMAGE, "python", "-B", "scripts/" + Path(__file__).name,
                                       "inside", "--gpu", gpu.code],
                           check=True, timeout=1800)
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)


def occupied_delivery(jobs, cases):
    return {
        cohort: {
            arm: {
                str(deadline): sum(cases[j["id"]]["status"] == "completed"
                                   and cases[j["id"]]["occupied"]["occupied_seconds"] <= deadline
                                   for j in jobs if j["cohort"] == cohort and j["arm"] == arm)
                for deadline in (210, 600)
            }
            for arm in ARMS
        }
        for cohort in ("arkit", "hypersim")
    }


def summarize(pairs):
    if not pairs:
        return dict(paired_blocks=0, sites=0, errors={})
    rooms = {}
    for job, full, packed in pairs:
        rooms.setdefault(job["site_group"], []).append((full, packed))
    errors = {}
    for field in ERRORS:
        medians = [
            (median(a[field] for a, _ in pairs), median(b[field] for _, b in pairs)) for pairs in rooms.values()
        ]
        errors[field] = dict(full_mm=mean(a for a, _ in medians), packed_mm=mean(b for _, b in medians),
                             ratio=mean(b/a for a, b in medians))
    return dict(paired_blocks=len(pairs), sites=len(rooms), errors=errors)


def compare(destination, gpu=RTX3090):
    fresh_file = PREDICTIONS.with_name("fresh_rows.json")
    returned_file, cloud_file = (destination / name for name in ("returned.json", "surface.json"))
    primary, returned, cloud = map(read, (fresh_file, returned_file, cloud_file))
    need(primary["predictions_sha256"] == returned["primary_prediction_seal_sha256"]
         == cloud["primary_prediction_seal_sha256"] == sha(PREDICTIONS)
         and cloud["returned_sha256"] == sha(returned_file), "Primary and recovery artifact hashes differ")
    need(returned["gpu"] == cloud["gpu"] == gpu.device
         and returned["hardware_namespace"] == cloud["hardware_namespace"] == gpu.namespace
         and returned["compute_capability"] == cloud["compute_capability"] == list(gpu.compute_capability),
         "Recovery artifacts mix hardware profiles")
    jobs = read(SOURCE)["jobs"]
    sealed = {r["id"]: r for r in read(PREDICTIONS)["cases"]}
    cloud_by_id = {r["id"]: r for r in cloud["rows"]}
    primary_by_id = {(r["id"], r["readout"]): r for r in primary["rows"] if r["status"] == "completed"}
    need(len(cloud_by_id) == len(cloud["rows"]) == 5
         and cloud_by_id.keys() == timeout_jobs(read(SOURCE), read(PREDICTIONS)).keys(),
         "Cloud score rows differ from the five sealed timeouts")
    arms = {(j["dataset"], j["room"], j["seed"], j["arm"]): j for j in jobs}
    delivery = occupied_delivery(jobs, sealed)
    outcomes = {key: {ep: {"original": [], "augmented": []} for ep in ("supplied", "native")}
                for key in ("arkit", "hypersim")}
    blocks = []
    for job in jobs:
        if job["arm"] != "Full10":
            continue
        identifier = job["id"]
        packed_job = arms[job["dataset"], job["room"], job["seed"], "PackedStorage10"]
        recovered = cloud_by_id.get(identifier)
        if recovered:
            need(sealed[identifier]["status"] == "timeout", "Recovery substituted a delivered Full10 case")
            block = dict(id=identifier, room=job["room"], cohort=job["cohort"], seed=job["seed"],
                         remote_state=recovered["status"], readouts={},
                         remote_occupied_seconds=recovered["remote_occupied_seconds"],
                         remote_resources=recovered["remote_resources"])
            blocks.append(block)
        for endpoint in ("supplied", "native"):
            full = primary_by_id.get((identifier, endpoint))
            packed = primary_by_id.get((packed_job["id"], endpoint))
            comparison = outcomes[job["cohort"]][endpoint]
            if full and packed:
                for scope in ("original", "augmented"):
                    comparison[scope].append((job, full, packed))
            if not recovered:
                continue
            score = recovered["readouts"].get(endpoint)
            eligible = False
            if score and packed:
                eligible = all(recovered[field] == packed[field] for field in
                    ("dataset", "room", "frames", "seed", "steps", "input_sha256", "reference_sha256", "view_permutations"))
                eligible &= all(score[field] == packed[field] for field in ("valid_points", "emitted_points", "protocol"))
                eligible &= recovered["raster"] == packed_job["raster"]
            if eligible:
                comparison["augmented"].append((job, score, packed))
            block["readouts"][endpoint] = dict(eligible_pair=bool(eligible),
                full3090={field: score[field] for field in ERRORS} if score else None,
                packed3080={field: packed[field] for field in ERRORS} if packed else None)
    aggregates = {key: {ep: {scope: summarize(group) for scope, group in values.items()}
                        for ep, values in endpoints.items()} for key, endpoints in outcomes.items()}
    result = dict(original_occupied_deadlines=delivery, cohorts=aggregates, recovery_blocks=blocks,
                  gpu=gpu.device, hardware_namespace=gpu.namespace, compute_capability=list(gpu.compute_capability),
                  roster_sha256=sha(SOURCE), prediction_seal_sha256=sha(PREDICTIONS),
                  local_score_ledger_sha256=sha(fresh_file), cloud_geometry_sha256=sha(cloud_file))
    seal(destination / "sensitivity.json", result)
    (destination / "README.md").write_text(markdown(result, gpu), encoding="utf-8")


def markdown(result, gpu=RTX3090):
    names = {"arkit": "ARKitScenes Validation", "hypersim": "Hypersim test"}
    lines = [f"# Full10 {gpu.label} recovery sensitivity", "",
        "The five original RTX 3080 Full10 timeouts remained timeouts in the frozen primary study. "
        f"The supplemental runs used an {gpu.label}, a 20 GiB allocator cap and one prospective "
        "210 s occupied opportunity per case. The mixed-device analysis measures surface geometry only.",
        "", "## Original RTX 3080 delivery at two thresholds", "",
        "The 210 s threshold is retrospective. All original jobs had registered 600 s opportunities.", "",
        "| Dataset | Method | Within 210 s | Within 600 s |", "|---|---|---:|---:|"]
    for key, methods in result["original_occupied_deadlines"].items():
        for method, counts in methods.items():
            lines.append(f'| {names[key]} | {method} | {counts["210"]}/18 | {counts["600"]}/18 |')
    lines.extend(["", "## Recovered cases", "",
        "Error cells give accuracy / completeness in mm. Eligible pairs share the registered inputs, "
        "renderer view order and scoring support.", "",
        f"| Dataset | Site | Seed | Recovery state | Readout | Full10 {gpu.label} | PackedStorage10 RTX 3080 | Matched |",
        "|---|---|---:|---|---|---:|---:|---|"])

    def cell(score):
        return "—" if score is None else " / ".join(f"{score[k]:.2f}" for k in ERRORS)

    for b in result["recovery_blocks"]:
        for ep, r in b["readouts"].items():
            lines.append(f'| {names[b["cohort"]]} | {b["room"]} | {b["seed"]} | {b["remote_state"]} | {ep} | '
                         f'{cell(r["full3090"])} | {cell(r["packed3080"])} | {"yes" if r["eligible_pair"] else "no"} |')
    lines.extend(["", f"## {gpu.label} resources for the recovery runs", "",
        "Warm and cold scene time use the study boundaries. Occupied time covers each case opportunity "
        f"on the {gpu.label}. Peak memory values use GiB.", "",
        "| Site | Seed | Recovery state | Supplied warm (s) | Supplied cold (s) | Peak live (GiB) | Peak reserved (GiB) | Occupied (s) |",
        "|---|---:|---|---:|---:|---:|---:|---:|"])
    for b in result["recovery_blocks"]:
        supplied = b["remote_resources"].get("supplied")
        values = ["—"] * 4
        if supplied:
            values = [f'{supplied["warm_seconds"]:.2f}', f'{supplied["cold_seconds"]:.2f}',
                      f'{supplied["peak_allocated_bytes"]/2**30:.2f}', f'{supplied["peak_reserved_bytes"]/2**30:.2f}']
        occupied = b["remote_occupied_seconds"]
        cols = [b["room"], str(b["seed"]), b["remote_state"], *values, f"{occupied:.2f}" if occupied is not None else "—"]
        lines.append("| " + " | ".join(cols) + " |")
    lines.extend(["", "## Descriptive geometry effects", "",
        "| Dataset | Readout | Cohort | Pairs | Sites | Accuracy, Full → Packed (mm) | Change | Completeness, Full → Packed (mm) | Change |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"])
    for key, endpoints in result["cohorts"].items():
        for ep, groups in endpoints.items():
            for scope, r in groups.items():
                label = "Original RTX 3080" if scope == "original" else f"Include matched {gpu.label} recoveries"
                cells = [names[key], ep, label, f'{r["paired_blocks"]}/18', f'{r["sites"]}/6']
                for field in ERRORS:
                    value = r["errors"].get(field)
                    cells.extend([f'{value["full_mm"]:.2f} → {value["packed_mm"]:.2f}',
                                  f'{100*(value["ratio"]-1):+.2f}%'] if value else ["—", "—"])
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "Paired seed medians are computed within each site before taking equal-site means. "
                  "Relative changes average site ratios. Recovery targets were selected by prior Full10 timeout, "
                  "so these results are descriptive sensitivity points. [Original fresh verdict](../../fresh_verdict.md) · "
                  "[Recovery ledger](surface.json) · [Sensitivity data](sensitivity.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("import", "score", "compare", "inside"))
    parser.add_argument("--session")
    parser.add_argument("--gpu", choices=RECOVERY_GPU, default=RTX3090.code)
    args = parser.parse_args()
    gpu = RECOVERY_GPU[args.gpu]
    if args.action == "inside":
        manifest = Path("/scores/returned.json")
        returned = read(manifest)
        gpu = bind_gpu(gpu, returned["gpu"], returned["compute_capability"])
        score_returns(manifest, Path("/imported"), Path("/fresh"), Path("/scores/surface.json"), gpu)
        return
    need(re.fullmatch(r"[0-9a-f]{32}", args.session or ""), "Specify the collector session ID")
    committed(Path(__file__), SOURCE, PREDICTIONS, gpu.registry, ROOT / "scripts/score_tco_fixed_camera.py",
              ROOT / "scripts/score_tco_frontier_3090_office.py")
    destination = gpu.public / args.session
    if args.action == "import":
        session = read(gpu.private / "sessions" / args.session / "session.json")
        gpu = bind_gpu(gpu, session["quoted_gpu"], session.get("quoted_compute_capability"))
        import_session(args.session, destination, gpu)
        return
    committed(destination / "returned.json")
    returned = read(destination / "returned.json")
    need(returned["recovery_registry_sha256"] == sha(gpu.registry), "Imported recovery registry differs")
    gpu = bind_gpu(gpu, returned["gpu"], returned["compute_capability"])
    if args.action == "score":
        launch(args.session, destination, gpu)
    else:
        committed(PREDICTIONS.with_name("fresh_rows.json"), destination / "returned.json", destination / "surface.json")
        compare(destination, gpu)


if __name__ == "__main__":
    main()
