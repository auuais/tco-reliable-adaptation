"""Run a controlled local full-scope TCO timing block and a camera-memory ablation."""
import argparse
import json
import random
import subprocess
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
from run_profiled_d0_local import DOCKER
from run_profiled_d1_local import host_lock
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT,read,seal,sha
import tco_frontier_projection_stage as base


STUDY = "tco_frontier_projection_factorial_v1"
REGISTER=ROOT/"manifests"/(STUDY+".json")
PUBLIC=ROOT/"results/tco_frontier_v1/projection_factorial"
PRIVATE=ROOT/"reports/tco_frontier_v1/projection_factorial"
WORKER=ROOT/"scripts/run_tco_frontier_projection_factorial.py"
ARMS=("Full10","Direct10","Packed10","PackedDirect10","PackedCamera10")
PINS=("scripts/run_tco_frontier_projection_factorial.py","scripts/tco_frontier_projection_factorial_stage.py",
      "scripts/run_tco_frontier_projection_model.py","scripts/tco_frontier_projection.py","scripts/tco_courtyard_camera.py",
      "scripts/run_tco_fixed_camera.py","scripts/run_tco_two_track_a.py","scripts/tco_two_track_hybrid.py")


def register():
    parent=read(base.REGISTER)
    office=next(j for j in parent["jobs"] if j["batch"]=="engineering" and j["arm"]=="Full10")
    jobs=[]
    for arm in ("Full10","Direct10","PackedCamera10"):
        jobs.append(dict(office,id="eng_office17_"+arm,arm=arm))
    # A randomized cyclic ordering counterbalances ordered block positions over five
    # replications with distinct seeds. First block is the predeclared local screen.
    scene=next(j for j in parent["jobs"] if j["batch"]=="pilot" and j["room"]=="courtyard")
    order=list(ARMS)
    random.Random(2026113018).shuffle(order)
    for i,seed in enumerate((61,62,63,64,65)):
        for arm in order[i:]+order[:i]:
            jobs.append(dict(scene,arm=arm,batch="timing",seed=seed,id=f"time_courtyard_{seed}_{arm}"))
    for c in read(base.screen.LEDGER)["jobs"]:
        if c["arm"]=="Full10":
            jobs.append(dict(c,id="camera_"+c["id"],arm="PackedCamera10"))
    seal(REGISTER,dict(study=STUDY,registration_sha256=sha(base.REGISTER),jobs=jobs,runtime=parent["runtime"],
        evaluation=parent["evaluation"],pins={k:sha(ROOT/k) for k in PINS},rental_compute_usd=0,
        arithmetic="Full10, Direct10 and PackedCamera10 at identical deterministic two-update Office states must match all 384 gradients each update, all final factors and full prediction arrays. Check real reactivation of the camera closure twice. Registered Packed10/PackedDirect10 parity already passed.",
        timing="Five-view ETH3D Courtyard showed zero native allocator retries in prior checks. Run five treatments with five paired seeds in a rotated randomized order. Start with the complete first block. Require no other active research container during each fresh process. Two existing RustDesk desktop services are persistent workstation infrastructure; check their identities and absence of GPU devices and log their CPU use before each trial. Record driver, visible memory, allocation retries, placement/conversion, scene time, GPU peaks, host timing and missing endpoints. Report complete-pair and zero-retry-pair estimates separately. This is an exposed engineering time/peak study.",
        contrasts=["Direct10 / Full10 isolates the direct parameter-flag restore with FP32 masters.",
                   "Packed10 / Full10 isolates BF16 base storage with ordinary restoration.",
                   "PackedDirect10 / Direct10 isolates storage after removing the unnecessary Python traversal.",
                   "PackedCamera10 / PackedDirect10 isolates camera checkpointing at full scope."],
        screen="After qualification, compare real geometry at five shared exposed rooms, one baseline seed then remaining two. Use identical supplied cameras in primary output and report native endpoints. Aim to improve both errors or remain within +5% of full10 each while reducing scene time and allocated peak. For claiming that packing speeds the optimized full method, require a measured gain relative to Direct10. Intermediate outcomes do not open fresh rooms.",
        sequencing="The first timing block can measure the engineering risk independently of surface-scoring throughput. Lock the remaining four timing seeds in advance. Complete them if one candidate reduces both time and allocated peak against Full10 in the first block. The camera branch first screens all five pilot rooms if the first timing block shows a lower peak than PackedDirect10 and a lower time than Full10. Publish early stops and measured tradeoffs." ))


def quiet():
    # Other containers with State.Running=True but paused have no scheduled CPU/GPU work.
    running=subprocess.check_output(DOCKER+["ps","--filter","status=running","--format","{{.Names}}"],
                                    text=True,timeout=20).splitlines()
    infrastructure=[]
    for name in running:
        if name in ("hbbs","hbbr"):
            info=json.loads(subprocess.check_output(DOCKER+["inspect",name],text=True,timeout=15))[0]
            if (info["Config"]["Image"]=="rustdesk/rustdesk-server:latest" and
                    not info["HostConfig"].get("DeviceRequests")):
                infrastructure.append(name)
    competing=sorted(set(running)-set(infrastructure))
    if competing:
        raise RuntimeError("Quiescent timing block deferred while other containers are running: "+", ".join(competing))
    if not infrastructure:
        return []
    return subprocess.check_output(DOCKER+["stats","--no-stream","--format","{{.Name}} {{.CPUPerc}} {{.MemUsage}}",
                                  *infrastructure],text=True,timeout=30).splitlines()


def run(args,reg):
    jobs=[j for j in reg["jobs"] if j["batch"]==args.batch and (not args.seed or j["seed"]==args.seed)
          and (not args.room or j["room"]==args.room)]
    if not jobs:
        raise ValueError("Requested selection has no registered cases")
    if args.batch!="engineering" and not read(PUBLIC/"gpu_qualification.json")["passed"]:
        raise ValueError("Qualify the combined camera/restore arithmetic first")
    if args.batch=="timing" and (args.seed is None or args.seed!=61):
        if args.seed is None or not read(PUBLIC/"timing_61.json")["continue_timing"]:
            raise ValueError("Register the first complete timing block and select one seed at a time")
    if args.batch in ("pilot","replicate") and not read(PUBLIC/"timing_61.json")["camera_pilot"]:
        raise ValueError("The initial camera timing and memory tradeoff did not qualify")
    if args.batch=="replicate" and not read(PUBLIC/"pilot_decision.json")["advance"]:
        raise ValueError("Complete and qualify the matched pilot before broader camera replication")
    with host_lock():
        gpu.verify_runtime(reg)
        for j in jobs:
            if (PRIVATE/"PAUSE").exists():
                break
            if args.batch=="timing":
                if gpu.terminal_rows(j) and gpu.terminal_rows(j)[-1][1]["status"]=="completed":
                    continue
                snapshot=quiet()
                attempt=len(gpu.terminal_rows(j))+1
                seal(PRIVATE/"timing_host"/f"{j['id']}_{attempt}.json",dict(background=snapshot,
                     no_active_research_container=True,registration_sha256=sha(REGISTER)))
            status=gpu.launch(j,reg)
            if status in reg["evaluation"]["retry_statuses"]:
                if args.batch=="timing":
                    retry_state=quiet()
                    seal(PRIVATE/"timing_host"/f"{j['id']}_{attempt+1}.json",dict(background=retry_state,
                         no_active_research_container=True,registration_sha256=sha(REGISTER)))
                status=gpu.launch(j,reg)
            if status!="completed":
                raise RuntimeError(j["id"]+" failed: "+status)


def timing(reg,seed):
    result={}
    for j in reg["jobs"]:
        if j["batch"]!="timing" or j["seed"]!=seed:
            continue
        folder,term=gpu.terminal_rows(j)[-1]
        if term["status"]!="completed":
            raise ValueError("Incomplete timing block")
        r=read(folder/"model/complete.json")
        result[j["arm"]] = {k:r[k] for k in ("supplied_scene_seconds","supplied_peak_allocated",
            "supplied_peak_reserved","allocation_retries","placement_seconds","view_permutations","factorial",
            "input_sha256","reference_sha256","runtime")}
        result[j["arm"]]["receipt_sha256"]=term["complete_sha256"]
    if set(result)!=set(ARMS):
        raise ValueError("Missing timing arm")
    base_row=result["Full10"]
    for r in result.values():
        if any(r[k]!=base_row[k] for k in ("input_sha256","reference_sha256","view_permutations","runtime")):
            raise ValueError("Workload differed")
    t="supplied_scene_seconds"; m="supplied_peak_allocated"
    save=lambda arm,k,reference: result[arm][k]<result[reference][k]
    seal(PUBLIC/f"timing_{seed}.json",dict(seed=seed,rows=result,registration_sha256=sha(REGISTER),
        continue_timing=any(save(a,t,"Full10") and save(a,m,"Full10") for a in ARMS),
        camera_pilot=save("PackedCamera10",m,"PackedDirect10") and save("PackedCamera10",t,"Full10"),
        all_retry_free=all(r["allocation_retries"]==0 for r in result.values()),rental_compute_usd=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("register","qualify","run","timing"))
    parser.add_argument("--batch",choices=("engineering","timing","pilot","replicate"))
    parser.add_argument("--seed",type=int)
    parser.add_argument("--room",choices=base.screen.ROOMS)
    args=parser.parse_args()
    if args.command=="register":
        return register()
    reg=read(REGISTER)
    committed(REGISTER,*[ROOT/p for p in PINS])
    if any(sha(ROOT/p)!=h for p,h in reg["pins"].items()):
        raise ValueError("Registered source changed")
    with patch.multiple(gpu,MANIFEST=REGISTER,PRIVATE=PRIVATE,STUDY=STUDY,PREP=base.screen.PACKETS,WORKER=WORKER):
        if args.command=="qualify":
            with patch.multiple(base,PUBLIC=PUBLIC,REGISTER=REGISTER):
                if not base.qualify(reg):
                    raise RuntimeError("Camera + packing/Direct10 failed matched-state qualification")
        elif args.command=="timing":
            timing(reg,args.seed)
        elif args.command=="run":
            if not args.batch:
                parser.error("Specify a batch")
            run(args,reg)


if __name__=="__main__":
    main()
