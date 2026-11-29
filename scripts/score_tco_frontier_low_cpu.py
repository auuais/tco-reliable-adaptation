"""Score sealed TCO rows on at most two CPU cores alongside untimed GPU qualification."""
import argparse
from pathlib import Path
import subprocess
from uuid import uuid4

from run_profiled_d0_local import DOCKER
from run_tco_final_ln_local import docker_base, mount
from tco_final_ln_protocol import IMAGE, read, seal


def launch_low_cpu(tasks, independent, *, private, prepared):
    mode = "independent" if independent else "first"
    destination = private / "scores"
    destination.mkdir(parents=True, exist_ok=True)
    pending = [t for t in tasks if not (destination/mode/(t["job"]["id"] + ".json")).is_file()]
    if not pending:
        return
    name = "tco-frontier-cpu-" + uuid4().hex[:10]
    logs = private/"scoring"/name
    plan = logs/"plan.json"
    seal(plan, dict(mode=mode, tasks=pending))
    cmd = docker_base(name)
    cmd[cmd.index("--label")+1] = "tco.study=tco_frontier_v1"
    cmd[cmd.index("--cpus")+1] = "2"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        cmd[cmd.index(key + "=3")] = key + "=2"
    cmd[cmd.index("create")] = "run"
    cmd.insert(cmd.index("run")+1, "--rm")
    cmd += ["--cpu-shares", "128"]
    cmd += mount(plan,"/scoring_plan.json") + mount(prepared,"/prepared")
    cmd += mount(private/"cases","/cases") + mount(destination,"/scores",True)
    cmd += [IMAGE, "python","-B","-u","scripts/score_tco_frontier_low_cpu.py","--inside"]
    with (logs/"stdout.log").open("wb") as log:
        try:
            subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=180+600*len(pending))
        finally:
            subprocess.run(DOCKER+["rm","-f",name],timeout=30,capture_output=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside", required=True, action="store_true")
    parser.parse_args()
    from score_tco_fixed_camera import score_and_seal
    batch = read(Path("/scoring_plan.json"))
    for task in batch["tasks"]:
        score_and_seal(task,batch["mode"])
