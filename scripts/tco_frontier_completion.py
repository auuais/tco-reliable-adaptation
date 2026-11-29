"""Freeze and execute the separately registered long-deadline triplets on the local GPU."""
import argparse
from functools import partial
import hashlib
import inspect
from pathlib import Path
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
import score_tco_fixed_camera as scoring
import tco_frontier_stage1_gpu as first
import tco_frontier_projection_stage as packed
import tco_frontier_depth_storage_stage as storage
from report_tco_frontier_attempt_cost import collect
from run_profiled_d1_local import host_lock
from run_tco_frontier_projection_pinned import pinned_comparator
from run_tco_two_track_a_local import committed
from score_tco_frontier_low_cpu import launch_low_cpu
from tco_final_ln_protocol import ROOT,read,seal,sha
from tco_frontier_depth_storage_clean import quiescent


STUDY="tco_frontier_completion_sensitivity_v1"
POLICY=ROOT/"manifests"/(STUDY+".json")
REGISTER=ROOT/"manifests/tco_frontier_completion_template_v1.json"
ROSTER=ROOT/"manifests/tco_frontier_completion_triggered_v1.json"
FRESH_PROTOCOL=ROOT/"manifests/tco_frontier_completion_fresh_policy_v1.json"
PUBLIC=first.PUBLIC/"completion_sensitivity"
PRIVATE=first.PRIVATE.parent/"completion_sensitivity"
ARMS=("Full10","PackedDirect10","PackedStorage10")
SOURCES={"Full10":(first.LEDGER,first.PRIVATE,first.PUBLIC/"stage1_gpu",first.WORKER),
         "PackedDirect10":(packed.REGISTER,packed.PRIVATE,packed.PUBLIC,packed.WORKER),
         "PackedStorage10":(storage.REGISTER,storage.PRIVATE,storage.PUBLIC,storage.WORKER)}
IDENTITY=("dataset","room","slug","seed","steps","frames","raster","input_sha256","input_file_sha256","reference_sha256","reference_file_sha256")


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def key(j):
    return j["dataset"],j["room"],j["seed"]


def verified_sources():
    records={}
    live_pins={}
    runtime=None
    _,old_sha=pinned_comparator()
    for arm,(ledger,private,public,worker) in SOURCES.items():
        reg=read(ledger)
        need(reg["evaluation"]["watchdog_seconds"]==1200 and reg["evaluation"]["max_attempts"]==2,"Original attempt contract changed")
        need(runtime is None or runtime==reg["runtime"],"Original workers have different runtime contracts")
        runtime=reg["runtime"]
        need(reg["pins"].get(worker.relative_to(ROOT).as_posix())==sha(worker),"Original deployment worker changed")
        for path,digest in reg["pins"].items():
            historical=arm=="PackedDirect10" and path=="scripts/tco_frontier_stage1_gpu.py"
            need((old_sha if historical else sha)(ROOT/path)==digest,"Changed source dependency: "+arm+"/"+path)
            if not historical:
                need(path not in live_pins or live_pins[path]==digest,"Incompatible live dependency: "+path)
                live_pins[path]=digest
        jobs=[j for j in reg["jobs"] if j["arm"]==arm and j["phase"]=="clean" and j["profile"]=="clean" and j["steps"]==10]
        by_key={key(j):j for j in jobs}
        need(len(by_key)==len(jobs)==15,"Expected fifteen original cases per method")
        records[arm]=by_key
    keys=set(records[ARMS[0]])
    need(all(set(g)==keys for g in records.values()),"Original case blocks differ")
    for k in keys:
        ordinary=records[ARMS[0]][k]
        need(all(all(g[k][p]==ordinary[p] for p in IDENTITY) for g in records.values()),"Unmatched original block")
    return records,live_pins,runtime


def template():
    originals,pins,runtime=verified_sources()
    paths=(Path(__file__),ROOT/"scripts/report_tco_frontier_completion.py",ROOT/"scripts/tco_frontier_completion_fresh.py",
           ROOT/"scripts/run_tco_frontier_projection_pinned.py",ROOT/"scripts/score_tco_frontier_low_cpu.py",
           ROOT/"scripts/tco_frontier_depth_storage_clean.py",ROOT/"scripts/report_tco_fixed_camera_cache.py")
    pins.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(study=STUDY,policy_sha256=sha(POLICY),fresh_policy_sha256=sha(FRESH_PROTOCOL),
                attempt_collection_source_sha256=hashlib.sha256(inspect.getsource(collect).encode()).hexdigest(),
                original_registrations={a:sha(SOURCES[a][0]) for a in ARMS},runtime=runtime,pins=pins,
                original_cases=[dict(dataset=k[0],room=k[1],seed=k[2],jobs={a:originals[a][k] for a in ARMS})
                                for k in sorted(originals[ARMS[0]])],
                evaluation=dict(watchdog_seconds=3600,max_attempts=1,retry_statuses=[]),rental_compute_usd=0)


def exact_timeout(attempts):
    return len(attempts)==2 and all(a["status"]=="timeout" for a in attempts)


def original_receipt(job):
    ledger,private,_,worker=SOURCES[job["arm"]]
    evaluation=read(ledger)["evaluation"]
    observed=collect(job,private,evaluation)
    if observed is None:
        return None
    need(len(observed["attempts"])<=2,"Unexpected extra attempt in original ledger")
    evidence=[]
    for a in observed["attempts"]:
        d=private/"cases"/job["id"]/f'attempt{a["attempt"]:02d}'
        start=read(d/"start.json")
        need(start["registration_sha256"]==sha(ledger) and start["worker_sha256"]==sha(worker) and start["timeout_seconds"]==1200
             and "NVIDIA GeForce RTX 3080" in start["device"] and start["rental_compute_usd"]==0,"Original attempt runtime mismatch")
        evidence.append(dict(a,start_sha256=sha(d/"start.json")))
    return dict(id=job["id"],arm=job["arm"],terminal=observed["terminal"],attempts=evidence,
                occupied_seconds=observed["occupied_seconds"],double_timeout=exact_timeout(evidence))


def classify_blocks(reg,*,require_complete):
    blocks=[]
    pending=[]
    for b in reg["original_cases"]:
        attempts={arm:original_receipt(b["jobs"][arm]) for arm in ARMS}
        pending.extend(b["jobs"][a]["id"] for a,v in attempts.items() if v is None)
        blocks.append(dict(dataset=b["dataset"],room=b["room"],seed=b["seed"],original=attempts,
                           timeout_trigger=any(v and v["double_timeout"] for v in attempts.values())))
    if require_complete:
        need(not pending,f"Wait for {len(pending)} unsealed original full-scope jobs before locking triplets")
    return blocks,pending


def supplemental_jobs(reg,inventory):
    originals={key(b):b["jobs"] for b in reg["original_cases"]}
    jobs=[]
    for i,b in enumerate(sorted((b for b in inventory if b["timeout_trigger"]),key=key)):
        order=ARMS[i%3:]+ARMS[:i%3]
        for arm in order:
            j=originals[key(b)][arm]
            jobs.append(dict(j,id=f'long_{j["slug"]}_{j["seed"]}_{arm}',batch="completion",phase="clean",cohort="exposed"))
    return jobs


def roster(reg):
    inventory,_=classify_blocks(reg,require_complete=True)
    return dict(study=STUDY,template_sha256=sha(REGISTER),original_slots=inventory,
                runtime=reg["runtime"],pins=reg["pins"],evaluation=reg["evaluation"],jobs=supplemental_jobs(reg,inventory),rental_compute_usd=0)


def current_template():
    committed(REGISTER,POLICY,FRESH_PROTOCOL)
    reg=read(REGISTER)
    need(reg==template(),"Supplement template or source worker changed")
    return reg


def locked():
    reg=current_template()
    committed(ROSTER)
    registered=read(ROSTER)
    need(registered==roster(reg),"Trigger roster or original attempt provenance changed")
    return registered


def run(plan,limit):
    done=0
    with host_lock(),patch.multiple(gpu,PRIVATE=PRIVATE,MANIFEST=ROSTER,STUDY=STUDY,PREP=first.PACKETS):
        gpu.verify_runtime(plan)
        for job in plan["jobs"]:
            if (PRIVATE/"PAUSE").exists() or limit is not None and done>=limit:
                break
            prev=gpu.terminal_rows(job)
            if prev:
                need(len(prev)==1,"Supplement permits exactly one attempt per method")
                continue
            quiet=quiescent()
            seal(PRIVATE/"quiet"/(job["id"]+".json"),dict(quiet,roster_sha256=sha(ROSTER),worker_sha256=sha(SOURCES[job["arm"]][3])))
            with patch.object(gpu,"WORKER",SOURCES[job["arm"]][3]):
                status=gpu.launch(job,plan)
            if status=="completed":
                folder,terminal=gpu.terminal_rows(job)[-1]
                model=read(folder/"model/complete.json")
                need(all(model.get(k)==v for k,v in job.items()) and model["completed_adam_updates"]==10 and
                     model["active_counts"]==[384]*10 and model["cap_mib"]==8960 and model["camera_head_calls"]==12,
                     "Long-run optimizer, readout, view set or memory contract changed")
                if job["arm"]=="PackedStorage10":
                    need(len(model["depth_storage_tapes"])==10 and model["packed_projections"]["fp32_factors_reinitialized"]==384,
                         "Long-run compact storage receipts missing")
                if job["arm"]=="PackedDirect10":
                    need(model["projection_policy"]["fp32_factors_reinitialized"]==384,"Lost packed direct optimizer scope")
            elif status not in ("oom","timeout"):
                raise RuntimeError("Preserved terminal infrastructure/validation failure; inspect "+job["id"])
            done+=1


def score(plan):
    with patch.object(gpu,"PRIVATE",PRIVATE):
        need(all(len(gpu.terminal_rows(j))==1 for j in plan["jobs"]),"Finish all triggered triplets before scoring")
        with patch.multiple(scoring,MANIFEST=ROSTER,PRIVATE=PRIVATE,PUBLIC=PUBLIC,STUDY=STUDY,PREP=first.PACKETS,
                            launch=partial(launch_low_cpu,private=PRIVATE,prepared=first.PACKETS)):
            scoring.release()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","status","lock","verify","run","score"))
    p.add_argument("--limit",type=int)
    opt=p.parse_args()
    if opt.action=="register":
        seal(REGISTER,template())
    elif opt.action=="status":
        blocks,pending=classify_blocks(current_template(),require_complete=False)
        print("Original terminal",45-len(pending),"/45; pending",pending,"; double-timeout blocks so far",[key(b) for b in blocks if b["timeout_trigger"]])
    elif opt.action=="lock":
        plan=roster(current_template())
        seal(ROSTER,plan)
        print("Locked triggered-only triplet jobs",len(plan["jobs"]))
    else:
        plan=locked()
        if opt.action=="run":
            run(plan,opt.limit)
        elif opt.action=="score":
            score(plan)
