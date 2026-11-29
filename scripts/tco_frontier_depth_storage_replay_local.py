"""Permit CPU scoring during numerical-only replay with an otherwise idle RTX 3080."""
import subprocess
from pathlib import Path
from unittest.mock import patch
from run_profiled_d0_local import DOCKER,docker_json
from tco_frontier_depth_storage_stage import PUBLIC,REGISTER,committed,read,replay,seal,sha,verify
import tco_frontier_depth_storage_stage as stage


def idle_gpu():
    live=subprocess.check_output(DOCKER+["ps","--filter","status=running","-q"],text=True,timeout=24).splitlines()
    states=docker_json(["inspect",*live]) if live else []
    if any(s["HostConfig"].get("DeviceRequests") for s in states):
        raise RuntimeError("Another process owns the GPU")
    seal(PUBLIC/"gpu_replay_host.json",dict(registration_sha256=sha(REGISTER),wrapper_sha256=sha(Path(__file__)),
         active_cpu_services=sorted(s["Name"].lstrip("/") for s in states),gpu_workers=0,
         conditions="Signed numerical endpoints on a quiescent GPU. Concurrent CPU services are descriptive; timing is not a clean benchmark."))


if __name__=="__main__":
    committed(Path(__file__))
    with patch.object(stage,"quiet",idle_gpu):
        replay(verify())
