"""Register, run, and seal the local RTX 3080 step-eight holdout."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

import run_tco_fixed_camera_local as gpu
import run_tco_frontier_confirmation as confirmation
import run_tco_ten_transfer_210 as transfer
from tco_final_ln_protocol import ROOT, read, seal, sha

STUDY = "tco_step8_holdout_v2"
PUBLIC = ROOT / "results/tco_step8_holdout_v1"
PRIVATE = ROOT / "reports" / STUDY
REGISTER = ROOT / "manifests" / (STUDY + ".json")
INTAKE = PUBLIC / "input_roster.json"
RELEASE = PUBLIC / "launch_rows.json"
ARM = "PackedStorage10"
SPECIAL = "scripts/run_tco_step8_holdout_model.py"
WORKERS = {
    "step8": SPECIAL,
    "effective_mean": "scripts/run_tco_packed_effective_average_model.py",
    "final10": confirmation.WORKERS[ARM],
}
METHODS = tuple(WORKERS)
ORDERS = (
    ("step8", "effective_mean", "final10"),
    ("effective_mean", "final10", "step8"),
    ("final10", "step8", "effective_mean"),
    ("final10", "effective_mean", "step8"),
    ("step8", "final10", "effective_mean"),
    ("effective_mean", "step8", "final10"),
)
ORDER_BY_SEED = ((0, 1, 2, 3, 4), (5, 2, 4, 1, 0))
POLICY = dict(watchdog_seconds=210, max_attempts=1, retry_statuses=[])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_jobs(intake):
    fresh, office = intake["fresh"], intake["office"]
    require(len(fresh) == 4 and len({r["slug"] for r in [*fresh, office]}) == 5,
            "Expected four fresh sites and the historical Office stress test")
    require(len({r["site_group"] for r in fresh}) == 4, "Fresh sites must be independent")
    jobs = []
    for seed_index, seed in enumerate((7, 77)):
        for site_index, room in enumerate([*fresh, office]):
            base = dict(room, cohort="fresh" if site_index < 4 else "office_stress",
                        batch="fresh", profile="clean", seed=seed, arm=ARM)
            prefix = f's8_{room["slug"]}_{seed}'
            for position, method in enumerate(ORDERS[ORDER_BY_SEED[seed_index][site_index]], 1):
                steps = 8 if method == "step8" else 10
                job = dict(base, id=f"{prefix}_resource_{method}", phase="resource", method=method,
                           steps=steps, readout_update=steps, within_block_position=position)
                if method == "effective_mean":
                    job["effective_lora_average"] = True
                jobs.append(job)
            jobs.append(dict(base, id=f"{prefix}_quality", phase="quality", method="final10",
                             steps=10, readout_update=10))
    return jobs


def branch_job(job, method):
    if method == "final10":
        return job
    return dict(job, id=job["id"] + "_" + method, method=method,
                readout_update=8 if method == "step8" else 10)


def verify_packets(intake):
    prepared = Path(intake["packet_root"])
    for room in [*intake["fresh"], intake["office"]]:
        path = prepared / "model" / (room["slug"] + ".npz")
        require(sha(path) == room["input_file_sha256"], f"Model packet changed for {room['slug']}")
        require(sha(prepared / "reference" / path.name) == room["reference_file_sha256"],
                f"Reference packet changed for {room['slug']}")
        with np.load(path, allow_pickle=False) as model:
            require(set(model.files) == {"images", "extrs", "intrs"}
                    and model["images"].shape == (5, 3, *room["raster"]),
                    f"Invalid isolated model packet for {room['slug']}")
    return prepared


def register():
    require(not (REGISTER.exists() or RELEASE.exists() or (PRIVATE / "cases").exists()),
            "Registration must precede all launches")
    intake = read(INTAKE)
    packets = verify_packets(intake)
    old = ROOT / "manifests/tco_five_view_avg_lora_v1.json"
    diagnostic = ROOT / "manifests/tco_five_view_avg_lora_shared_trajectory_v1.json"
    runtime = read(old)["runtime"]
    prior = {**read(old)["pins"], **read(diagnostic)["pins"]}
    files = [Path(__file__), INTAKE, old, diagnostic, PUBLIC / "protocol.md",
             ROOT / "scripts/test_tco_step8_holdout.py", ROOT / SPECIAL]
    for optional in (ROOT / "scripts/report_tco_step8_holdout.py",):
        if optional.exists():
            files.append(optional)
    incident_registration = ROOT / "manifests/tco_step8_holdout_v1.json"
    incident = ROOT / "reports/tco_step8_holdout_v1/cases/s8_arkit__382857__41254246_7_resource_step8/attempt01"
    incident_terminal = incident / "terminal.json"
    require(read(incident_terminal)["status"] == "error", "Missing original receipt failure")
    files.extend((incident_registration, incident_terminal, incident / "start.json", incident / "occupied.json"))
    pins = {**prior, **{p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in files}}
    record = dict(study=STUDY, registered_utc=datetime.now(timezone.utc).isoformat(),
                  packets=packets.as_posix(), jobs=make_jobs(intake),
                  workers=WORKERS, quality_worker=SPECIAL, evaluation=POLICY, runtime=runtime, pins=pins,
                  seeds=[7, 77], rental_compute_usd=0, standalone_attempts=30, shared_attempts=10,
                  timings="Fresh isolated processes in within-scene/seed blocks. Rotate and reverse method order.",
                  standalone_asset_reuse=False, watchdog_cleanup_reserve_seconds=15,
                  superseded_study=dict(registration_sha256=sha(incident_registration),
                                        terminal_sha256=sha(incident_terminal),
                                        reason="Corrected delayed mutation of the packing diagnostics receipt",
                                        v1_launches=1, v1_completed_receipts=0, v1_geometry_scores=0))
    for path, expected in pins.items():
        require(sha(ROOT / path) == expected, f"Registered dependency differs: {path}")
    seal(REGISTER, record)
    print("Registered 40 RTX 3080 launches", sha(REGISTER), flush=True)


def verify(record):
    intake = read(INTAKE)
    require(record["jobs"] == make_jobs(intake) and record["workers"] == WORKERS
            and record["quality_worker"] == SPECIAL and record["evaluation"] == POLICY
            and Path(record["packets"]) == verify_packets(intake),
            "Registration differs from the frozen inputs and timing blocks")
    return gpu.verify_runtime(record)


def worker(job):
    return SPECIAL if job["phase"] == "quality" else WORKERS[job["method"]]


def owned_stop(container_id):
    """Kill the owned Docker PID namespace before recording a censored attempt."""
    errors = []

    def inspect():
        stopped, = json.loads(subprocess.check_output(gpu.DOCKER + ["inspect", container_id], timeout=3))
        return stopped

    try:
        stopped = inspect()
        if not stopped["State"]["Running"]:
            return stopped, errors
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        errors.append(str(exc))
    try:
        result = subprocess.run(gpu.DOCKER + ["kill", container_id], timeout=6, capture_output=True)
        if result.returncode:
            errors.append(result.stderr.decode(errors="replace"))
        return inspect(), errors
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        errors.append(str(exc))
        return None, errors


def run(record):
    require(not RELEASE.exists(), "Prediction release already sealed")
    with confirmation.host_lock():
        runtime = verify(record)
        for job in record["jobs"]:
            if (PRIVATE / "PAUSE").exists():
                break
            if gpu.terminal_rows(job):
                continue
            selected = worker(job)
            state = confirmation.observe_quiet()
            seal(PRIVATE / "quiet" / (job["id"] + ".json"),
                 dict(state=state, registration_sha256=sha(REGISTER),
                      checkpoint_sha256=runtime["checkpoint_sha256"], worker_sha256=sha(ROOT / selected)))
            with patch.dict(confirmation.WORKERS, {ARM: selected}),                     patch.object(transfer, "TEARDOWN_RESERVE", record["watchdog_cleanup_reserve_seconds"]),                     patch.object(gpu, "ensure_stopped", owned_stop):
                status = transfer.bounded_launch(job, record)
            if status not in ("completed", "timeout", "oom"):
                raise RuntimeError(f"Inspect {job['id']} after unexpected status {status}")


def validate_branch(path, receipt_hash, job, root_receipt):
    model = path / "model"
    receipt = read(model / "complete.json")
    require(sha(model / "complete.json") == receipt_hash and
            all(receipt.get(key) == value for key, value in job.items()) and
            all(receipt[key] == root_receipt[key] for key in
                ("completed_adam_updates", "view_permutations", "losses", "initial_scale", "shared_trajectory")),
            f"Shared readout receipt differs from trajectory for {job['id']}")
    for file, key in (("prediction.npz", "predictions_sha256"), ("readouts.npz", "readouts_sha256")):
        require(sha(model / file) == receipt[key], f"Modified branch arrays for {job['id']}")
    return receipt


def release(record):
    rows = transfer.model_rows(record, require_finished=True)
    tasks, blocks = [], {}
    for row, job in zip(rows, record["jobs"]):
        attempt = PRIVATE / "cases" / row["attempt_path"]
        start, quiet = read(attempt / "start.json"), PRIVATE / "quiet" / (job["id"] + ".json")
        require(start["registration_sha256"] == sha(REGISTER) and start["worker_sha256"] == sha(ROOT / worker(job)),
                f"Launch provenance differs for {job['id']}")
        row.update(start_sha256=sha(attempt / "start.json"), quiet_sha256=sha(quiet))
        if row["status"] != "completed":
            continue
        receipt = read(attempt / "model/complete.json")
        row.update(final_predicted_scale=receipt["final_predicted_scale"],
                   output_sha256=receipt["output_sha256"], host_peak_bytes=receipt["host_peak_bytes"],
                   readouts_array_sha256=receipt["readouts_array_sha256"], lora_lr=receipt["lora_lr"])
        key = job["phase"], job["method"]
        block = blocks.setdefault((job["slug"], job["seed"]), {})
        require(key not in block, "Duplicate completed scene/seed/method")
        block[key] = row
        average = receipt.get("effective_lora_average_receipt")
        row["average_receipt"] = average
        if job["phase"] == "resource":
            require(receipt["camera_head_calls"] == job["steps"] + 2
                    and receipt["adam_state_counts"] == {f"prefix_{job['steps']}": 192, f"suffix_{job['steps']}": 192}
                    and bool(average) == (job["method"] == "effective_mean"),
                    f"Unexpected standalone deployment behavior for {job['id']}")
            continue
        evidence = receipt["shared_trajectory"]
        require(evidence["training_trajectories"] == 1 and evidence["completed_adam_updates"] == 10
                and evidence["step8_factors"] == evidence["final_factors"] == 384
                and evidence["final_factor_versions_unchanged"] and evidence["readout_rng_forked"]
                and evidence["step8_rng_at_adam_update"] == 8 and evidence["final_rng_matches_post_update_10"]
                and all(evidence["stock_final_parity"].values())
                and evidence["average"]["post_adam_steps"] == [6, 7, 8, 9, 10],
                f"Unexpected saved-state provenance for {job['id']}")
        row["shared_trajectory"] = evidence
        row["branch_digests"] = {"final10": {k: receipt[k] for k in
                                ("output_sha256", "readouts_array_sha256", "final_predicted_scale")}}
        for method in METHODS:
            task_job = branch_job(job, method)
            relative_path = row["attempt_path"]
            receipt_sha = row["receipt_sha256"]
            if method != "final10":
                relative_path += "/model/" + method
                receipt_sha = receipt["branch_receipt_sha256"][method]
                branch = validate_branch(PRIVATE / "cases" / relative_path, receipt_sha, task_job, receipt)
                row["branch_digests"][method] = {k: branch[k] for k in
                                                ("output_sha256", "readouts_array_sha256", "final_predicted_scale")}
            tasks.append(dict(job=task_job, path=relative_path, receipt_sha256=receipt_sha))

    prefix_checks = []
    for (slug, seed), block in blocks.items():
        standalone = [r for (phase, _), r in block.items() if phase == "resource"]
        quality = block.get(("quality", "final10"))
        if len(block) > 1:
            schedules = [r["view_permutations"][:8] for r in block.values()]
            require(all(s == schedules[0] for s in schedules) and all(r["lora_lr"] == .0003 for r in block.values()),
                    f"Different eight-update source order or constant LR for {slug} seed {seed}")
            full = [r["view_permutations"] for r in block.values() if r["steps"] == 10]
            require(not full or all(s == full[0] for s in full), f"Different ten-update order for {slug} seed {seed}")
        for item in standalone:
            if quality:
                branch = quality["branch_digests"][item["method"]]
                prefix_checks.append(dict(slug=slug, seed=seed, method=item["method"],
                                          schedule_prefix_equal=True, constant_lora_lr=item["lora_lr"],
                                          prediction_bitwise_equal=item["output_sha256"] == branch["output_sha256"],
                                          readouts_bitwise_equal=item["readouts_array_sha256"] == branch["readouts_array_sha256"],
                                          final_gauge_equal=item["final_predicted_scale"] == branch["final_predicted_scale"]))
    data = dict(registration_sha256=sha(REGISTER), rows=rows, tasks=tasks, prefix_and_output_checks=prefix_checks)
    if RELEASE.exists():
        require(read(RELEASE) == data, "Prediction release changed")
    else:
        require(not (PRIVATE / "scores").exists(), "Scores must follow sealed model evidence")
        seal(RELEASE, data)
    print("Sealed", len(rows), "terminal attempts and", len(tasks), "scoring tasks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "verify", "run", "status", "release"))
    stage = parser.parse_args().stage
    if stage == "register":
        register()
        return
    record = read(REGISTER)
    with patch.multiple(gpu, STUDY=STUDY, MANIFEST=REGISTER, PRIVATE=PRIVATE,
                        FRESH_PREP=Path(record["packets"])):
        if stage == "run":
            run(record)
        elif stage == "verify":
            verify(record)
        elif stage == "release":
            verify(record)
            release(record)
        else:
            rows = transfer.model_rows(record)
            for phase in ("quality", "resource"):
                print(phase, dict(Counter(row["status"] for row in rows if row["phase"] == phase)))


if __name__ == "__main__":
    main()


