"""Register and launch the qualified native-batch DPT storage study on the local RTX 3080."""
import argparse
from pathlib import Path
import subprocess
from unittest.mock import patch
from uuid import uuid4

import run_tco_fixed_camera_local as gpu
import tco_frontier_stage1_gpu as first
from run_profiled_d0_local import DOCKER
from run_profiled_d1_local import host_lock
from run_tco_final_ln_local import docker_base,mount,utc
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT,IMAGE,read,seal,sha


STUDY="tco_frontier_depth_storage_v1"
REGISTER=ROOT/"manifests"/(STUDY+".json")
POLICY=ROOT/"manifests/tco_frontier_depth_native_storage_v1.json"
PUBLIC=first.PUBLIC/"depth_storage"
PRIVATE=first.PRIVATE.parent/"depth_storage"
NATIVE=first.PUBLIC/"depth_vjp/native_gpu_support.json"
CAPTURES=first.PRIVATE.parent/"depth_vjp/cases/dpt_support_office_17/attempt01/model"
WORKER=ROOT/"scripts/run_tco_frontier_depth_storage_model.py"
CORE=ROOT/"scripts/tco_frontier_depth_storage.py"
REPLAY=ROOT/"scripts/tco_frontier_depth_storage_replay.py"
QUAL=PUBLIC/"gpu_qualification.json"
PINS=(CORE,REPLAY,WORKER,Path(__file__),ROOT/"scripts/tco_frontier_depth_storage_fixture.py",
      ROOT/"scripts/run_tco_fixed_camera.py",ROOT/"scripts/run_tco_frontier_depth_vjp_probe.py",
      ROOT/"scripts/tco_frontier_depth_vjp.py",ROOT/"scripts/tco_frontier_projection.py",
      ROOT/"scripts/run_tco_fixed_camera_local.py",ROOT/"scripts/score_tco_fixed_camera.py")
ARMS=("Storage10","PackedStorage10")


def register():
    base=read(first.LEDGER)
    prior=read(NATIVE)
    cpu=read(PUBLIC/"cpu_qualification.json")
    if not cpu["passed"] or cpu["worker_sha256"]!=sha(CORE):
        raise ValueError("Current DPT storage module has not qualified on CPU")
    jobs=[]
    for full in base["jobs"]:
        if full["arm"]!="Full10":
            continue
        for arm in ARMS:
            # Interleave arm order across room and seed blocks.
            row=dict(full,id=f'ds_{full["slug"]}_{full["seed"]}_{arm}',arm=arm)
            label=("pilot" if full["seed"]==17 and full["room"] in ("office/seq-02","courtyard") else
                   "extension" if full["seed"]==17 else "replication")
            row["batch"]=label
            jobs.append(row)
    import random
    random.Random(2026113009).shuffle(jobs)
    seal(REGISTER,dict(study=STUDY,policy_sha256=sha(POLICY),cpu_sha256=sha(PUBLIC/"cpu_qualification.json"),
         capture_evidence_sha256=sha(NATIVE),capture_sha256=prior["capture_sha256"],renderer_sources=[r[0] for r in prior["native_orders"]],
         control_registration_sha256=sha(first.LEDGER),projection_registration_sha256=sha(ROOT/"manifests/tco_frontier_projection_v1.json"),
         replay="Per step use native dense original twice and the layout-preserving saved-source DPT at native batch five. Verify original recorded primal bitwise. For update one include a wrong forecast, doubled two-view cotangent and zero. Every tap relative L2 <= 0.02 and cosine >= 0.999, for repeat controls as well. The recorded source supplies the replay forecast; actual production forecasts a cloned CUDA RNG and checks observed support. No reference data enters the process.",
         packing="Only nonaliased floating dense-permutation saved activations of at least 65536 bytes whose axis is exactly five. Preserve full strides and native five-view kernels; protect parameter, buffer, input-tap and image storage. Record observed storage separate from total process memory. Wrong or multiple support triggers full recomputation.",
         pilot="All four true ten-update model runs in Office and Courtyard, seed 17, after passing signed GPU replay. Compare Storage10 to Full10 and PackedStorage10 to Full10 and PackedDirect10. Continue per arm with an exposed accuracy/completeness point-mean <=5% vs matched Full10 AND at least one strict measured time or peak improvement. A memory-only win remains descriptive. Expand remaining first seeds, then all three seeds if this five-room criterion holds. Only a complete five-room three-seed result with both resource reductions can nominate under the common policy.",
         runtime=base["runtime"],evaluation=base["evaluation"],jobs=jobs,pins={p.relative_to(ROOT).as_posix():sha(p) for p in PINS},rental_compute_usd=0))


def quiet():
    running=subprocess.check_output(DOCKER+["ps","--filter","status=running","--format","{{.Names}}"],text=True,timeout=25).splitlines()
    if running:
        raise RuntimeError("GPU or research CPU workload still active: "+", ".join(running))


def verify():
    reg=read(REGISTER)
    committed(REGISTER,POLICY,PUBLIC/"cpu_qualification.json",NATIVE,*PINS)
    if (reg["cpu_sha256"]!=sha(PUBLIC/"cpu_qualification.json") or reg["capture_evidence_sha256"]!=sha(NATIVE)
            or reg["control_registration_sha256"]!=sha(first.LEDGER) or any(sha(ROOT/p)!=h for p,h in reg["pins"].items())):
        raise ValueError("Native DPT evidence or preregistered code changed")
    return reg


def replay(reg):
    if QUAL.exists():
        if read(QUAL)["registration_sha256"]!=sha(REGISTER):
            raise ValueError("Previous GPU qualification differs")
        print("Existing qualification",read(QUAL)["passed"])
        return
    name="tco-frontier-storage-replay-"+uuid4().hex[:8]
    work=PRIVATE/"qualification"/name
    work.mkdir(parents=True)
    with host_lock(),patch.object(gpu,"MANIFEST",REGISTER):
        quiet()
        env=gpu.verify_runtime(reg)
        cmd=docker_base(name,True)
        cmd[cmd.index("--label")+1]="tco.study="+STUDY
        cmd[cmd.index("create")]="run"
        cmd.insert(cmd.index("run")+1,"--rm")
        cmd+=mount(REGISTER,"/registration.json")+mount(gpu.WEIGHTS,"/data/checkpoints/VGGT-1B")+mount(work,"/result",True)
        for i,h in enumerate(reg["capture_sha256"],1):
            file=CAPTURES/f"dpt_input_{i}.pt"
            if sha(file)!=h:
                raise ValueError("Local signed capture changed")
            cmd+=mount(file,"/captures/"+file.name)
        cmd+=[IMAGE,"python","-B","-u","scripts/"+REPLAY.name]
        begin=utc()
        with (work/"output.log").open("xb") as stream:
            try:
                rc=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,timeout=720).returncode
            finally:
                subprocess.run(DOCKER+["rm","-f",name],timeout=40,capture_output=True)
        seal(work/"terminal.json",dict(id=name,started=begin,ended=utc(),exit_code=rc,registration_sha256=sha(REGISTER),
             checkpoint_sha256=env["checkpoint_sha256"],image=IMAGE,worker_sha256=sha(REPLAY),rental_compute_usd=0))
    if rc:
        print((work/"output.log").read_text(encoding="utf8",errors="replace")[-2500:])
        raise RuntimeError(f"Inspect GPU replay {work}")
    evidence=read(work/"qualification.json")
    if evidence["registration_sha256"]!=sha(REGISTER):
        raise ValueError("Wrong worker replay")
    seal(QUAL,dict(**evidence,terminal_sha256=sha(work/"terminal.json"),output_sha256=sha(work/"output.log")))
    print("Released GPU signed qualification",evidence["passed"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","replay"))
    args=p.parse_args()
    if args.action=="register":
        register()
    else:
        replay(verify())
