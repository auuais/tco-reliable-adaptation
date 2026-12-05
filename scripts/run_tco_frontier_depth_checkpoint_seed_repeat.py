"""Run the frozen six-seed Office and Courtyard comparison on the local RTX 3080."""

import argparse
import subprocess
from pathlib import Path
from unittest.mock import patch

import run_tco_frontier_depth_checkpoint_pair as pair
from run_tco_frontier_depth_checkpoint_pair import CHECKPOINT, STORAGE, WORKERS, local, original
from run_tco_kitti_update_profile import update_public
from score_tco_frontier_low_cpu import launch_low_cpu
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_six120_protocol import require


STUDY = "tco_frontier_depth_checkpoint_seed_repeat_v1"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = Path("E:/ResearchData/TCO/runs") / STUDY
SEEDS = (17, 117, 1017, 2017, 3017, 4017)
COMMIT = "e21e5aabf1d57ab4069bcbf9f4f1991f739b0e02"


def registration():
    upstream = pair.registration()
    pins = upstream["pins"]
    pinned_code = sorted(set(pins) | {"scripts/run_tco_kitti_update_profile.py"})
    subprocess.run(["git", "diff", "--exit-code", COMMIT, "--", *pinned_code], cwd=ROOT, check=True)
    inputs = {key: dict(path=Path(upstream[key]["path"]).relative_to(ROOT).as_posix(),
                        sha256=upstream[key]["sha256"])
              for key in ("original_registration", "storage_registration", "gate", "qualification", "checkpoint_fixture")}
    rooms = ("courtyard", "office/seq-02")
    source = {(j["room"], j["arm"]): j for j in upstream["jobs"]}
    jobs = []
    for seed_block, seed in enumerate(SEEDS, 1):
        room_order = rooms if seed_block % 2 else rooms[::-1]
        for room_position, room in enumerate(room_order, 1):
            arm_order = (CHECKPOINT, STORAGE)
            if (seed_block - 1 + rooms.index(room)) % 2:
                arm_order = arm_order[::-1]
            for arm_position, arm in enumerate(arm_order, 1):
                job = source[room, arm]
                jobs.append(dict(job, id=f'dckrep_{job["slug"]}_{seed}_{arm}', seed=seed,
                                 seed_block=seed_block, room_position=room_position, arm_position=arm_position,
                                 launch_ordinal=len(jobs) + 1))
    require(len({job["id"] for job in jobs}) == 24, "Expected twenty-four distinct fresh jobs")
    launcher = Path(__file__).relative_to(ROOT).as_posix()
    pins = pins | {key: sha(ROOT / key) for key in (launcher, "scripts/run_tco_kitti_update_profile.py")}
    protocol = PUBLIC / "protocol.md"
    return dict(study=STUDY, baseline_commit=COMMIT, seeds=list(SEEDS), rooms=list(rooms), jobs=jobs,
                **inputs, runtime=upstream["runtime"], pins=pins,
                protocol=dict(path=protocol.relative_to(ROOT).as_posix(), sha256=sha(protocol)),
                packets=Path(upstream["packets"]).relative_to(ROOT).as_posix(),
                operational_limit_seconds=local.BUDGET_SECONDS, teardown_reserve_seconds=local.CLEANUP_SECONDS,
                cap_mib=8960, rank=4, alpha=16, lora_lr=.0003, active_fp32_tensors=384, steps=10,
                rental_compute_usd=0,
                order="Reverse room order each seed. Reverse arm order each seed within either room "
                      "and use the opposite arm order in its matched room. A new process for every job.",
                recovery="Keep every failure. Stop for owned container cleanup if needed, resume unstarted jobs. "
                         "Never retry a model timeout, OOM, error or completed result; no replacements. "
                         "Interrupted launches keep their failure receipts.",
                evaluation=dict(primary_readout="supplied", separate_readout="native", max_ratio=1.05,
                                endpoints=["accuracy_mm", "completeness_mm"],
                                pair_ratio="PackedStorage10 divided by PackedDepthCheckpoint10",
                                seed_block="Mean log-ratio across the two fixed rooms at a seed",
                                interval="Conditional on these rooms and seeds; one-sided 95% upper Student-t "
                                         "bound over the six paired seed-block means (5 degrees of freedom).",
                                pass_gate="Require all six complete blocks and upper bound <=1.05 for both "
                                          "endpoints. Also report per-pair thresholds and matched point estimates. "
                                          "Score native separately and report unresolved failures without imputation.",
                                memory="Strictly lower peak allocated in every pair; reserved secondary.",
                                warm="Report paired synchronized native scene and supplied alternate readout time.",
                                scoring="Run pinned CPU scorer only after all serial GPU attempts."))


def collect_rows(record):
    with patch.multiple(pair, PRIVATE=PRIVATE, REGISTER=REGISTER):
        return [pair.collect(job, record) for job in record["jobs"]]


def publish(rows, complete=False, name="rows.json"):
    update_public(PUBLIC / name, dict(study_sha256=sha(REGISTER), complete=complete, rows=rows))


def validate_pairs(rows):
    for seed in SEEDS:
        for room in ("courtyard", "office/seq-02"):
            a, b = [r for r in rows if r["seed"] == seed and r["room"] == room]
            require(not (a["status"] == b["status"] == "completed") or a["view_permutations"] == b["view_permutations"],
                    f"Matched renderer orders differ: {room}/{seed}")


def run(record):
    local_record = dict(record, packets=(ROOT / record["packets"]).as_posix())
    original_path = ROOT / record["original_registration"]["path"]
    with patch.multiple(local, REGISTER=REGISTER, STUDY=STUDY, PRIVATE=PRIVATE, WORKERS=WORKERS,
                        shard_path=lambda _: original_path):
        runtime = local.runtime_check(record)
        rows = collect_rows(record)
        publish(rows)
        for index, job in enumerate(record["jobs"]):
            if (PRIVATE / "PAUSE").exists():
                return
            _, status = local.terminal_for(job)
            if status in ("active", "cleanup_required"):
                local.recover(job)
                _, status = local.terminal_for(job)
            if status == "pending":
                local.frontier.observe_quiet()
                _, cleanup_error = local.run_attempt(job, local_record, runtime)
                require(not cleanup_error, f"Inspect owned Docker cleanup: {job['id']}")
            with patch.multiple(pair, PRIVATE=PRIVATE, REGISTER=REGISTER):
                rows[index] = pair.collect(job, record)
            publish(rows)
        validate_pairs(rows)
        seal(PUBLIC / "gpu_complete.json", dict(study_sha256=sha(REGISTER),
                                                statuses={row["id"]: row["status"] for row in rows}))
        print(local.utc(), "GPU QUEUE FINISHED", flush=True)
    tasks = [dict(job=job, path=row["attempt_path"], receipt_sha256=row["receipt_sha256"])
             for job, row in zip(record["jobs"], rows, strict=True) if row["status"] == "completed"]
    if tasks:
        launch_low_cpu(tasks, False, private=PRIVATE, prepared=ROOT / record["packets"])
    for row in rows:
        if row["status"] == "completed":
            path = PRIVATE / "scores" / "first" / (row["id"] + ".json")
            metric = read(path)
            require(metric["receipt_sha256"] == row["receipt_sha256"], "Wrong score binding")
            row.update(scores=metric["rows"], score_sha256=sha(path))
    publish(rows, complete=True)
    seal(PUBLIC / "queue_complete.json", dict(study_sha256=sha(REGISTER), rows_sha256=sha(PUBLIC / "rows.json")))
    print(local.utc(), "SCORES SEALED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    args = parser.parse_args()
    stamp = PUBLIC / "registration_receipt.json"
    with local.frontier.host_lock():
        record = registration()
        if args.action == "register":
            require(not (PRIVATE / "cases").exists(), "Cannot register after model launches")
            seal(REGISTER, record)
            if not stamp.exists():
                seal(stamp, dict(study_sha256=sha(REGISTER), registered_utc=local.utc(), scheduled_jobs=24))
            print("REGISTERED", sha(REGISTER), flush=True)
        else:
            require(read(REGISTER) == record and read(stamp)["study_sha256"] == sha(REGISTER),
                    "Prospective session changed")
            if not (PUBLIC / "queue_complete.json").exists():
                run(record)


if __name__ == "__main__":
    main()
