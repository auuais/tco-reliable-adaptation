"""Run the registered full-scope Office depth-adjoint capture and replay on the local 3080."""
import argparse
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
import tco_frontier_stage1_gpu as stage
from run_profiled_d1_local import host_lock
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha


POLICY = ROOT / "manifests/tco_frontier_depth_vjp_v1.json"
LEDGER = ROOT / "manifests/tco_frontier_depth_vjp_probe_v1.json"
WORKER = ROOT / "scripts/run_tco_frontier_depth_vjp_probe.py"
CORE = ROOT / "scripts/tco_frontier_depth_vjp.py"
PUBLIC = stage.PUBLIC / "depth_vjp"
PRIVATE = stage.PRIVATE.parent / "depth_vjp"


def register():
    master = read(stage.LEDGER)
    office = next(j for j in master["jobs"] if (j["room"],j["seed"],j["arm"]) == ("office/seq-02",17,"Full10"))
    cpu = PUBLIC / "fixture.json"
    if not read(cpu)["passed"] or read(cpu)["worker_sha256"] != sha(CORE):
        raise ValueError("Qualify CPU signed derivatives before the GPU probe")
    pins = [CORE, WORKER, ROOT / "scripts/run_tco_fixed_camera.py", ROOT / "scripts/tco_full40_recompute.py"]
    seal(LEDGER, dict(study="tco_frontier_depth_vjp_v1", policy_sha256=sha(POLICY), cpu_fixture_sha256=sha(cpu),
                      jobs=[dict(office,id="dpt_support_office_17",steps=2,arm="Full2")], runtime=master["runtime"],
                      evaluation=master["evaluation"], pins={p.relative_to(ROOT).as_posix():sha(p) for p in pins},
                      prespecified="Use real RGB/camera loss from 2 ordinary full-scope Office updates. Record the 4 signed native DPT tap VJPs per update and a mixed-view fallback, require identical native forward including the capture and reported per-tap tolerances. No fresh scores or scored quality claims.", rental_usd=0))


def run():
    reg = read(LEDGER)
    committed(POLICY,LEDGER,CORE,WORKER)
    if reg["policy_sha256"] != sha(POLICY) or reg["cpu_fixture_sha256"] != sha(PUBLIC/"fixture.json"):
        raise ValueError("Changed study or CPU qualification")
    job = reg["jobs"][0]
    with host_lock(), patch.multiple(gpu, PRIVATE=PRIVATE, PREP=stage.PACKETS, STUDY=reg["study"],
                                      WORKER=WORKER, MANIFEST=LEDGER):
        gpu.verify_runtime(reg)
        status = gpu.launch(job,reg)
        if status in reg["evaluation"]["retry_statuses"]:
            status = gpu.launch(job,reg)
        attempt, terminal = gpu.terminal_rows(job)[-1]
        if status != "completed":
            raise RuntimeError("Inspect native depth observer attempt: " + str(attempt))
        evidence = read(attempt/"model/complete.json")
        seal(PUBLIC/"native_gpu_support.json", dict(**evidence, terminal_sha256=sha(attempt/"terminal.json"),
                                                   registration_sha256=sha(LEDGER)))
        print("Full-scope GPU depth VJP qualified:", evidence["passed"])
        for row in evidence["rows"]:
            print(row["step"],row["kind"],row["active"],row["forward_equal"],row["replay_matches_capture"],
                  [(round(t["relative_l2"],6),round(t["cosine"],7)) for t in row["taps"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register","run"))
    a = p.parse_args()
    (register if a.action=="register" else run)()
