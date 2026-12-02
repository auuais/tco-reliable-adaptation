"""Register, run, and seal the prospective local adaptive stopping panel."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_tco_fixed_camera_local as gpu
import run_tco_frontier_confirmation as confirmation
import run_tco_ten_transfer_210 as transfer
from run_tco_step8_holdout import owned_stop, require, verify_packets
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_step8_depth_agreement import evaluate_step8

STUDY = "tco_step8_adaptive_v1"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = ROOT / "reports" / STUDY
REGISTER = ROOT / "manifests" / (STUDY + ".json")
INTAKE = PUBLIC / "input_roster.json"
RELEASE = PUBLIC / "launch_rows.json"
PRIOR = ROOT / "manifests/tco_step8_holdout_v2.json"
ARM = "PackedStorage10"
SPECIAL = "scripts/run_tco_step8_adaptive_model.py"
WORKERS = {"adaptive": SPECIAL, "shared": SPECIAL, "final10": confirmation.WORKERS[ARM]}
POLICY = dict(watchdog_seconds=210, max_attempts=1, retry_statuses=[])

RECEIPT_FIELDS = (
    "cold_seconds", "scene_seconds", "supplied_scene_seconds", "peak_allocated", "peak_reserved",
    "supplied_peak_allocated", "supplied_peak_reserved", "allocation_retries", "oom_count", "view_permutations",
    "completed_adam_updates", "predictions_sha256", "readouts_sha256", "host_peak_bytes",
    "final_predicted_scale", "output_sha256", "readouts_array_sha256", "lora_lr"
)


def make_jobs(intake):
    fresh, office = intake["fresh"], intake["office"]
    require(len(fresh) == len({str(r["site_group"]) for r in fresh}) == 4
            and len({r["slug"] for r in [*fresh, office]}) == 5, "Expected four fresh sites plus exact Office")
    jobs = []
    for index, seed in enumerate((7, 77)):
        for site, room in enumerate([*fresh, office]):
            order = ("adaptive", "final10") if (index + site) % 2 == 0 else ("final10", "adaptive")
            for position, method in enumerate((*order, "shared"), 1):
                jobs.append(dict(
                    room, id=f'ad8_{room["slug"]}_{seed}_{method}', cohort="fresh" if site < 4 else "office_stress",
                    batch="fresh", profile="clean", seed=seed, arm=ARM, steps=10, method=method,
                    phase="quality" if method == "shared" else "resource",
                    readout_update=None if method == "adaptive" else 10, within_block_position=position,
                ))
    return jobs


def register():
    require(not (REGISTER.exists() or RELEASE.exists() or (PRIVATE / "cases").exists()),
            "Registration must precede panel launches")
    intake = read(INTAKE)
    packets = verify_packets(intake)
    files = [Path(__file__), INTAKE, PRIOR, PUBLIC / "protocol.md", PUBLIC / "fresh_exposure.json",
             PUBLIC / "office_packet.json", ROOT / SPECIAL, ROOT / "scripts/report_tco_step8_adaptive.py",
             ROOT / "scripts/tco_step8_depth_agreement.py", ROOT / "scripts/prepare_tco_step8_adaptive.py",
             PUBLIC / "input_verification.json", PUBLIC / "worker_qualification.json",
             PUBLIC / "site_scan_audit.json", PUBLIC / "cpu_historical_fixture.json",
             ROOT / "third_party/TCO/tco_vggt_lora.py"]
    for path in sorted(PUBLIC.glob("*calibration*")):
        files.append(path)
    require(any("calibration" in path.name for path in files), "Frozen calibration receipt required")
    files += sorted(PUBLIC.glob("fresh_arkit*.json"))
    prior = read(PRIOR)
    pins = {**prior["pins"], **read(PUBLIC / "rule_calibration.json")["source_sha256"]}
    for path in files:
        name = path.resolve().relative_to(ROOT).as_posix()
        digest = sha(path)
        require(name not in pins or digest == pins[name], f"Conflicting unmodified source pin: {name}")
        pins[name] = digest
    qualification = read(PUBLIC / "worker_qualification.json")
    require([r["completed_adam_updates"] for r in qualification["rows"]] == [10, 8, 10],
            "Development branch qualification missing")
    for path, expected in pins.items():
        require(sha(ROOT / path) == expected, f"Registered source differs: {path}")
    record = dict(study=STUDY, registered_utc=datetime.now(timezone.utc).isoformat(),
                  packets=packets.as_posix(), jobs=make_jobs(intake), runtime=prior["runtime"], pins=pins,
                  workers=WORKERS, evaluation=POLICY, seeds=[7, 77], rental_compute_usd=0,
                  standalone_attempts=20, shared_attempts=10, watchdog_cleanup_reserve_seconds=15,
                  timings="Independent process pairs, AB/BA by site and reversed by seed. Shared runs are separate.")
    seal(REGISTER, record)
    print("Registered 30 RTX 3080 launches", sha(REGISTER), flush=True)


def verify(record):
    intake = read(INTAKE)
    require(record["jobs"] == make_jobs(intake) and record["workers"] == WORKERS
            and record["evaluation"] == POLICY and Path(record["packets"]) == verify_packets(intake),
            "Registration diverges from frozen packets or paired launch order")
    return gpu.verify_runtime(record)


def launch_jobs(record, destination, runtime):
    for job in record["jobs"]:
        if (destination / "PAUSE").exists():
            break
        if gpu.terminal_rows(job):
            continue
        selected = WORKERS[job["method"]]
        state = confirmation.observe_quiet()
        seal(destination / "quiet" / (job["id"] + ".json"),
             dict(state=state, registration_sha256=sha(gpu.MANIFEST),
                  checkpoint_sha256=runtime["checkpoint_sha256"], worker_sha256=sha(ROOT / selected)))
        with patch.dict(confirmation.WORKERS, {ARM: selected}), \
                patch.object(transfer, "TEARDOWN_RESERVE", record["watchdog_cleanup_reserve_seconds"]), \
                patch.object(gpu, "ensure_stopped", owned_stop):
            status = transfer.bounded_launch(job, record)
        if status not in ("completed", "timeout", "oom"):
            raise RuntimeError(f"Inspect {job['id']} after unexpected status {status}")


def validate(job, model, receipt_sha, *, branch=False):
    receipt_path = model / "complete.json"
    receipt = read(receipt_path)
    require(sha(receipt_path) == receipt_sha and all(receipt.get(k) == v for k, v in job.items()),
            f"Receipt differs from registration: {job['id']}")
    updates = receipt["completed_adam_updates"]
    decision = receipt.get("decision")
    expected = 8 if branch or job["method"] == "adaptive" and decision["stop_at_8"] else 10
    require(updates == expected == len(receipt["view_permutations"])
            and receipt["active_counts"] == [384]*updates
            and receipt["adam_state_counts"] == {f"prefix_{updates}": 192, f"suffix_{updates}": 192}
            and receipt["cap_mib"] == 8960 and receipt["rental_compute_usd"] == 0
            and receipt["runtime"] == read(PRIOR)["runtime"]["worker_runtime"]
            and 0 < receipt["peak_allocated"] <= receipt["cap_bytes"],
            f"Incorrect update counts or local runtime: {job['id']}")
    tapes = receipt["depth_storage_tapes"]
    require(len(tapes) == updates and receipt["packed_projections"]["fp32_factors_reinitialized"] == 384
            and all(t["native_views"] == 5 and t["path"] in ("compressed", "zero", "dense_fallback")
                    and (t["path"] != "compressed" or
                         (t["actual"] == [t["forecast"]] and t.get("native_unpacks", 0) > 0)) for t in tapes),
            f"Incorrect PackedStorage path: {job['id']}")
    for key, name in (("predictions_sha256", "prediction.npz"), ("readouts_sha256", "readouts.npz")):
        require(sha(model / name) == receipt[key], f"Prediction bytes differ: {job['id']}")
    if not branch:
        if job["method"] == "final10":
            require(decision is None and receipt["camera_head_calls"] == 12, "Control was instrumented")
        else:
            require(receipt["gate_before_update"] == 9 and type(decision["stop_at_8"]) is bool
                    and receipt["reused_gate_exports"] == (3 if updates == 8 else 0)
                    and receipt["camera_head_calls"] == (10 if updates == 8 else 13)
                    and min(receipt["gate_timings"].values()) >= 0,
                    f"Incorrect gate costs or branching: {job['id']}")
    return receipt


def validate_gate_archive(model, receipt):
    gate_path = model / "gate_prediction.npz"
    require(sha(gate_path) == receipt["gate_prediction_sha256"], "Archived live gate input changed")
    with np.load(gate_path, allow_pickle=False) as arrays:
        require(set(arrays.files) == {"depth", "extrinsics", "intrinsics"}, "Unexpected gate inputs")
        replay = evaluate_step8(arrays["depth"], arrays["extrinsics"], arrays["intrinsics"])
        original = receipt["decision"]
        require(all(replay[key] == original[key] for key in ("stop_at_8", "reason", "supported_pairs"))
                and (replay["score"] == original["score"] or
                     replay["score"] is not None and original["score"] is not None and
                     abs(replay["score"] - original["score"]) < 1e-8), "Archived live gate decision diverges")
        if replay["stop_at_8"]:
            with np.load(model / "prediction.npz", allow_pickle=False) as deployed:
                require(all(np.array_equal(arrays[key], deployed[key]) for key in arrays.files),
                        "Early deployment changed the gate's selected prediction")


def collect(record, destination, require_finished=False):
    rows, tasks, blocks = [], [], {}
    for job in record["jobs"]:
        attempts = gpu.attempts(job)
        if not attempts or not (attempts[-1] / "occupied.json").is_file():
            require(not require_finished, f"Incomplete prospective schedule: {job['id']}")
            rows.append(dict(job, status="active" if attempts else "pending"))
            continue
        (attempt, terminal), = gpu.terminal_rows(job)
        occupied = read(attempt / "occupied.json")
        status = terminal["status"] if terminal["status"] != "completed" or occupied["delivered"] else "late"
        relative = attempt.relative_to(destination / "cases").as_posix()
        start_path = attempt / "start.json"
        quiet = destination / "quiet" / (job["id"] + ".json")
        start = read(start_path)
        require(start["registration_sha256"] == sha(gpu.MANIFEST)
                and start["worker_sha256"] == sha(ROOT / WORKERS[job["method"]]), "Different worker launch")
        row = dict(job, status=status, attempt_path=relative, occupied_seconds=occupied["occupied_seconds"],
                   terminal_sha256=sha(attempt / "terminal.json"), occupied_sha256=sha(attempt / "occupied.json"),
                   start_sha256=sha(start_path), quiet_sha256=sha(quiet))
        rows.append(row)
        if status != "completed":
            continue
        receipt_sha = terminal["complete_sha256"]
        model = attempt / "model"
        receipt = validate(job, model, receipt_sha)
        if job["method"] == "adaptive" and destination == PRIVATE:
            validate_gate_archive(model, receipt)
        row.update({key: receipt[key] for key in RECEIPT_FIELDS})
        row.update(receipt_sha256=receipt_sha, complete_sha256=receipt_sha, process_seconds=terminal["wall_seconds"])
        for key in ("decision", "gate_timings", "shared_trajectory", "step8_receipt_sha256", "reused_gate_exports",
                    "gate_prediction_sha256", "gate_archive_seconds"):
            if key in receipt:
                row[key] = receipt[key]
        tasks.append(dict(job=job, path=relative, receipt_sha256=receipt_sha))
        if job["method"] == "shared":
            branch_job = dict(job, id=job["id"] + "_step8", method="step8", steps=8, readout_update=8)
            branch_sha = receipt["step8_receipt_sha256"]
            early = validate(branch_job, model / "step8/model", branch_sha, branch=True)
            require(early["view_permutations"] == receipt["view_permutations"][:8]
                    and early["decision"] == receipt["decision"]
                    and receipt["shared_trajectory"]["rng_restored"]
                    and receipt["shared_trajectory"]["parameter_buffer_adam_token_versions_unchanged"],
                    "Shared branch differs from its original optimizer trajectory")
            row["step8_output_sha256"] = early["output_sha256"]
            tasks.append(dict(job=branch_job, path=relative + "/model/step8", receipt_sha256=branch_sha))
        blocks.setdefault((job["slug"], job["seed"]), []).append(row)
    prefix_checks = []
    for (slug, seed), block in blocks.items():
        require(len({tuple(tuple(v) for v in row["view_permutations"][:8]) for row in block}) == 1
                and len({tuple(tuple(v) for v in row["view_permutations"]) for row in block
                         if row["completed_adam_updates"] == 10}) <= 1
                and all(row["lora_lr"] == .0003 for row in block), f"Optimizer schedules diverge: {slug}/{seed}")
        unique = {row["method"]: row for row in block}
        check = dict(slug=slug, seed=seed, verified_methods=list(unique))
        if "adaptive" in unique and "shared" in unique:
            a, s = unique["adaptive"], unique["shared"]
            check["standalone_shared_decision_agreement"] = a["decision"]["stop_at_8"] == s["decision"]["stop_at_8"]
            check["standalone_shared_geometry_bitwise_equal_at_same_update"] = a["output_sha256"] == (
                s["step8_output_sha256"] if a["completed_adam_updates"] == 8 else s["output_sha256"])
        if "final10" in unique and "shared" in unique:
            check["standalone_shared_final10_bitwise_equal"] = unique["final10"]["output_sha256"] == unique["shared"]["output_sha256"]
        prefix_checks.append(check)
    return dict(registration_sha256=sha(gpu.MANIFEST), rows=rows, tasks=tasks, prefix_and_output_checks=prefix_checks)


def qualify():
    """Exercise both live branches and their shared comparator on development inputs."""
    qualification = PUBLIC / "worker_qualification.json"
    require(not (qualification.exists() or REGISTER.exists()), "Qualification must precede panel registration")
    archived = ROOT / "results/tco_step8_holdout_v1/input_roster.json"
    intake = read(archived)
    packets = verify_packets(intake)
    settings = read(PRIOR)
    jobs = []
    for index, method in ((0, "adaptive"), (2, "adaptive"), (2, "shared")):
        room = intake["fresh"][index]
        jobs.append(dict(room, id=f'qualification_{room["slug"]}_7_{method}', batch="fresh",
                         cohort="development", profile="clean", seed=7, arm=ARM, steps=10, method=method,
                         phase="quality" if method == "shared" else "resource",
                         readout_update=10 if method == "shared" else None))
    output = PRIVATE / "qualification"
    manifest = output / "manifest.json"
    pins = {**settings["pins"], SPECIAL: sha(ROOT / SPECIAL),
            "scripts/tco_step8_depth_agreement.py": sha(ROOT / "scripts/tco_step8_depth_agreement.py"),
            "third_party/TCO/tco_vggt_lora.py": sha(ROOT / "third_party/TCO/tco_vggt_lora.py")}
    record = dict(jobs=jobs, evaluation=POLICY, runtime=settings["runtime"], pins=pins,
                  watchdog_cleanup_reserve_seconds=15, archived_roster_sha256=sha(archived))
    if manifest.exists():
        require(read(manifest) == record, "Qualification inputs changed")
    else:
        seal(manifest, record)
    with patch.multiple(gpu, STUDY=STUDY + "_qualification", MANIFEST=manifest, PRIVATE=output, FRESH_PREP=packets):
        with confirmation.host_lock():
            launch_jobs(record, output, gpu.verify_runtime(record))
        results = collect(record, output, require_finished=True)
    rows = results["rows"]
    require(all(row["status"] == "completed" for row in rows)
            and [row["completed_adam_updates"] for row in rows] == [10, 8, 10]
            and [row["decision"]["stop_at_8"] for row in rows] == [False, True, True],
            "Live stop, fallback or shared qualification failed")
    seal(qualification, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualify", "register", "run", "status", "release"))
    stage = parser.parse_args().stage
    if stage == "qualify":
        qualify()
        return
    if stage == "register":
        register()
        return
    record = read(REGISTER)
    with patch.multiple(gpu, STUDY=STUDY, MANIFEST=REGISTER, PRIVATE=PRIVATE, FRESH_PREP=Path(record["packets"])):
        if stage == "run":
            require(not RELEASE.exists(), "Prediction release already sealed")
            with confirmation.host_lock():
                launch_jobs(record, PRIVATE, verify(record))
        else:
            data = collect(record, PRIVATE, require_finished=stage == "release")
            if stage == "release":
                verify(record)
                if RELEASE.exists():
                    require(read(RELEASE) == data, "Prediction release changed")
                else:
                    require(not (PRIVATE / "scores").exists(), "Scoring cannot precede sealing")
                    seal(RELEASE, data)
                print("Sealed", len(data["rows"]), "terminal attempts and", len(data["tasks"]), "scoring tasks")
            else:
                print(dict(Counter(row["status"] for row in data["rows"])))


if __name__ == "__main__":
    main()
