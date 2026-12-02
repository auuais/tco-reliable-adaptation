"""Freeze, run and score four paired readouts from four single PackedStorage10 trajectories."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import run_tco_five_view_avg_lora as primary
import run_tco_fixed_camera_local as gpu
import run_tco_frontier_confirmation as confirmation
import run_tco_ten_transfer_210 as transfer
import score_tco_fixed_camera as scoring
from run_tco_packed_shared_trajectory_model import average_score_job
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_five_view_avg_lora_shared_trajectory_v1"
PRIVATE = ROOT / "reports" / STUDY
PUBLIC = ROOT / "results" / STUDY
MANIFEST = ROOT / "manifests" / (STUDY + ".json")
WORKER = ROOT / "scripts/run_tco_packed_shared_trajectory_model.py"
ESCROW = PUBLIC / "model_predictions.json"


def jobs_for(primary_record):
    source = [job for job in primary_record["jobs"]
              if job["seed"] == 7 and job["repeat"] == 1 and job["method"] == "control"]
    if len(source) != 4 or len({job["slug"] for job in source}) != 4:
        raise ValueError("Expected one seed-7 diagnostic per frozen primary site")
    jobs = []
    for control in source:
        job = {key: value for key, value in control.items() if key not in ("method", "repeat")}
        job.update(id=f'shared_{job["slug"]}_7', phase="shared_trajectory", diagnostic_readout="last_update")
        jobs.append(job)
    return jobs


def register():
    if MANIFEST.exists() or (PRIVATE / "cases").exists() or ESCROW.exists():
        raise ValueError("Diagnostic roster must be sealed before launching or scoring")
    record = read(primary.REGISTER)
    files = [WORKER, Path(__file__).resolve(), primary.REGISTER,
             ROOT / "scripts/test_tco_shared_trajectory_diagnostic.py"]
    pins = {**record["pins"], **{file.relative_to(ROOT).as_posix(): sha(file) for file in files}}
    seal(MANIFEST, dict(study=STUDY, runtime=record["runtime"], pins=pins, packets=record["packets"],
                        jobs=jobs_for(record), evaluation=record["evaluation"],
                        primary_manifest_sha256=sha(primary.REGISTER), rental_compute_usd=0,
                        primary_resources=False, protocol={
                            "training": "one PackedStorage10 trajectory per registered site at seed 7",
                            "last_update": "stock final decoder readout at Adam update 10",
                            "candidate": "exact uniform mean effective paired factors from post-Adam updates 6–10",
                            "readout": "identical model inputs, supplied rays and scoring mask; own pose gauge",
                            "analysis": "four paired descriptive per-site outcomes and site-equal mean change",
                            "launch_order": "only after all primary timed launches are terminal",
                        }))
    print("Registered four separate diagnostic runs", sha(MANIFEST), flush=True)


def verify(record):
    primary_record = read(primary.REGISTER)
    if (record["primary_manifest_sha256"] != sha(primary.REGISTER) or record["jobs"] != jobs_for(primary_record)
            or record["evaluation"] != primary_record["evaluation"] or record["primary_resources"] is not False):
        raise ValueError("Diagnostic registration differs from the frozen four-site design")
    return gpu.verify_runtime(record)


def require_finished_primary():
    record = read(primary.REGISTER)
    with patch.multiple(gpu, STUDY=primary.STUDY, PRIVATE=primary.PRIVATE, MANIFEST=primary.REGISTER):
        if len(transfer.model_rows(record, require_finished=True)) != 32:
            raise ValueError("All 32 primary timed attempts must be terminal first")


def run(record):
    if ESCROW.exists():
        raise ValueError("Diagnostic prediction escrow is already sealed")
    with confirmation.host_lock():
        require_finished_primary()
        runtime = verify(record)
        for job in record["jobs"]:
            if gpu.terminal_rows(job):
                continue
            state = confirmation.observe_quiet()
            seal(PRIVATE / "quiet" / (job["id"] + ".json"),
                 dict(state=state, worker_sha256=sha(WORKER), registration_sha256=sha(MANIFEST),
                      checkpoint_sha256=runtime["checkpoint_sha256"]))
            with patch.dict(confirmation.WORKERS, {"PackedStorage10": WORKER.relative_to(ROOT).as_posix()}):
                transfer.bounded_launch(job, record)


def escrow(record):
    rows = transfer.model_rows(record, require_finished=True)
    tasks = []
    for row, job in zip(rows, record["jobs"]):
        attempt = PRIVATE / "cases" / row["attempt_path"]
        start = read(attempt / "start.json")
        if start["worker_sha256"] != sha(WORKER) or start["registration_sha256"] != sha(MANIFEST):
            raise ValueError("Unexpected diagnostic worker or registration at launch")
        if row["status"] != "completed":
            continue
        baseline = read(attempt / "model/complete.json")
        evidence = baseline["diagnostic_shared_trajectory"]
        averaged_path = attempt / "model/average/model/complete.json"
        averaged = read(averaged_path)
        if (sha(averaged_path) != baseline["average_receipt_sha256"]
                or averaged["diagnostic_shared_trajectory"] != evidence
                or any(averaged.get(key) != value for key, value in average_score_job(job).items())
                or baseline["view_permutations"] != averaged["view_permutations"]
                or baseline["losses"] != averaged["losses"]
                or baseline["initial_scale"] != averaged["initial_scale"]
                or evidence["training_trajectories"] != 1 or evidence["completed_adam_updates"] != 10
                or evidence["final_factor_tensors_equal_to_step_10"] != 384
                or not evidence["final_factor_versions_unchanged"]
                or not evidence["rng_restored_before_each_replay"]
                or not all(evidence["stock_last_readout_replay_parity"].values())
                or evidence["average"]["post_adam_steps"] != [6, 7, 8, 9, 10]
                or evidence["average"]["final_decoder_calls_per_layer"] != 1):
            raise ValueError("Missing shared-trajectory or final decoder parity evidence")
        row["diagnostic_shared_trajectory"] = evidence
        row["last_gauge"] = baseline["final_predicted_scale"]
        row["average_gauge"] = averaged["final_predicted_scale"]
        row["average_receipt_sha256"] = baseline["average_receipt_sha256"]
        tasks.extend((
            dict(job=job, path=row["attempt_path"], receipt_sha256=row["receipt_sha256"]),
            dict(job=average_score_job(job), path=row["attempt_path"] + "/model/average",
                 receipt_sha256=baseline["average_receipt_sha256"]),
        ))
    if tasks and not ESCROW.exists() and (PRIVATE / "scores").exists():
        raise ValueError("Geometry scoring cannot precede sealed diagnostic predictions")
    seal(ESCROW, dict(registration_sha256=sha(MANIFEST), rows=rows, tasks=tasks))
    return rows, tasks


def score(record):
    rows, tasks = escrow(record)
    if tasks:
        with patch.multiple(scoring, PRIVATE=PRIVATE, PUBLIC=PUBLIC, STUDY=STUDY,
                            PREP=Path(record["packets"]), FRESH_PREP=Path(record["packets"])):
            scoring.launch(tasks, False)
    endpoints = ("accuracy_mm", "completeness_mm")
    paired = []
    for row in rows:
        if row["status"] != "completed":
            paired.append({key: row[key] for key in ("id", "dataset", "room", "status")})
            continue
        result = {key: row[key] for key in ("id", "dataset", "room", "status", "last_gauge", "average_gauge")}
        scores = {}
        for branch, identifier, receipt in (
            ("last_update", row["id"], row["receipt_sha256"]),
            ("effective_mean", average_score_job(row)["id"], row["average_receipt_sha256"]),
        ):
            value = read(PRIVATE / "scores/first" / (identifier + ".json"))
            if value["receipt_sha256"] != receipt:
                raise ValueError("Diagnostic score belongs to a different inference receipt")
            scores[branch] = {part["readout"]: part for part in value["rows"]}
        for readout in ("native", "supplied"):
            last, avg = [scores[branch][readout] for branch in ("last_update", "effective_mean")]
            if any(last[key] != avg[key] for key in ("valid_points", "emitted_points", "protocol")):
                raise ValueError("Paired readouts disagree on scoring support")
            result[readout] = dict(valid_points=last["valid_points"], **{
                key: dict(last_update=last[key], effective_mean=avg[key], delta_mm=avg[key] - last[key],
                          delta_percent=100 * (avg[key] / last[key] - 1)) for key in endpoints})
        paired.append(result)
    completed = [row for row in paired if row["status"] == "completed"]
    means = {readout: {endpoint: {
        delta: sum(row[readout][endpoint][delta] for row in completed) / len(completed)
        for delta in ("delta_mm", "delta_percent")} for endpoint in endpoints}
        for readout in ("native", "supplied")} if completed else None
    seal(PUBLIC / "paired_geometry.json", dict(predictions_sha256=sha(ESCROW), site_count=len(completed),
                                               scheduled_site_count=4, site_equal_mean=means, rows=paired))
    report(paired, means)
    print("Compared shared-trajectory readouts for", len(completed), "of 4 sites", flush=True)


def report(rows, means):
    lines = [
        "# Shared-trajectory LoRA averaging diagnostic",
        "",
        "Each site ran one ten-update PackedStorage10 trajectory at seed 7. The two readouts used that",
        "trajectory's final adapter and the mean effective adapter from post-update states 6–10.",
        "The stock readout replay matched bit-for-bit. Both branches used the same scoring mask.",
        "Each used its own predicted camera gauge for the supplied-camera readout.",
        "",
        "Changes are effective mean minus final adapter. Negative values indicate a smaller surface distance.",
        "",
        "| Site | Native accuracy | Native completeness | Supplied accuracy | Supplied completeness |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    keys = [(readout, endpoint) for readout in ("native", "supplied")
            for endpoint in ("accuracy_mm", "completeness_mm")]

    def cells(values):
        return [f'{values[readout][endpoint]["delta_mm"]:+.3f} mm ({values[readout][endpoint]["delta_percent"]:+.2f}%)'
                for readout, endpoint in keys]

    for row in rows:
        values = cells(row) if row["status"] == "completed" else [row["status"], "—", "—", "—"]
        lines.append("| " + " | ".join([row["room"], *values]) + " |")
    if means is not None:
        count = sum(row["status"] == "completed" for row in rows)
        lines.append("| " + " | ".join([f"Site-equal mean ({count}/4)", *cells(means)]) + " |")
    lines.extend([
        "",
        "Four sites and one trajectory per site are descriptive. This comparison is separate from the",
        "primary delivery, quality and resource endpoints.",
        "",
    ])
    path = PUBLIC / "report.md"
    markdown = "\n".join(lines)
    if path.is_file():
        if path.read_text(encoding="utf-8") != markdown:
            raise ValueError("Sealed diagnostic report differs")
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(markdown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "run", "status", "score"))
    stage = parser.parse_args().stage
    if stage == "register":
        register()
        return
    record = read(MANIFEST)
    with patch.multiple(gpu, STUDY=STUDY, MANIFEST=MANIFEST, PRIVATE=PRIVATE,
                        FRESH_PREP=Path(record["packets"])):
        if stage == "run":
            run(record)
        elif stage == "score":
            verify(record)
            score(record)
        else:
            print(dict(Counter(row["status"] for row in transfer.model_rows(record))), flush=True)


if __name__ == "__main__":
    main()
