"""Drain available frozen dataset shards, one GPU or CPU scoring job at a time."""

import subprocess
import sys
import time

from run_profiled_d1_local import host_lock
from run_tco_final_ln_local import utc
from run_tco_six120 import dataset_selectors, read_shard, read_study, terminal_for
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_six120_protocol import METHODS, NUMBER_OF_DATASETS, PRIVATE, PUBLIC, REGISTER, STATUS, WINDOWS_PER_DATASET, jobs_for


ORDER = ("kitti", "argoverse2", "sun3d", "arkitscenes", "scenenn", "tum_rgbd")


def free_host():
    try:
        with host_lock():
            return True
    except OSError:
        return False


def call(script, *args):
    subprocess.run([sys.executable, "-B", "-u", str(ROOT / "scripts" / script), *args], cwd=ROOT, check=True)


def freeze_recovery_eligibility(dataset):
    prediction_file = PUBLIC / dataset / "predictions.json"
    prediction = read(prediction_file)
    failures = {}
    for row in prediction["rows"]:
        if row["status"] != "completed":
            failures.setdefault(row["slug"], {}).update({row["deployment"]: row["status"]})
    protocol = REGISTER.with_suffix("") / "supplemental_recovery_protocol.json"
    seal(PUBLIC / dataset / "recovery_eligibility.json", dict(dataset=dataset, prediction_sha256=sha(prediction_file),
         optional_recovery_protocol_sha256=sha(protocol), eligible_first_pass_failures=failures))


def main():
    pause = PRIVATE / "PAUSE"
    while not pause.is_file():
        if not free_host():
            time.sleep(15)
            continue
        study = read_study()
        selectors = dataset_selectors(study)
        finished = {dataset for dataset in selectors if (PUBLIC / dataset / "rows.json").is_file()}
        if len(finished) == NUMBER_OF_DATASETS:
            call("report_tco_six120.py")
            return
        for dataset in ORDER:
            if dataset not in selectors or dataset in finished:
                continue
            shard = read_shard(dataset, required=False)
            if shard is None:
                continue
            print(utc(), "Queue", dataset, flush=True)
            jobs = list(jobs_for(dataset, shard["schedule"]))
            assert len(jobs) == WINDOWS_PER_DATASET * len(METHODS)
            if any(terminal_for(job)[1] not in STATUS for job in jobs):
                call("run_tco_six120.py", "run", "--dataset", dataset)
            if pause.is_file():
                return
            call("run_tco_six120.py", "seal", "--dataset", dataset)
            freeze_recovery_eligibility(dataset)
            call("score_tco_six120.py", "--dataset", dataset)
            break
        else:
            time.sleep(45)
    print(utc(), "Queue paused", flush=True)


if __name__ == "__main__":
    main()
