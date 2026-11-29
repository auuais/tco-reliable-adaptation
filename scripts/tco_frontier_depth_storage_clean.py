"""Run and score registered native-source-storage deployment arms on exposed rooms."""
import argparse
from functools import partial
from pathlib import Path
import subprocess
from unittest.mock import patch

import score_tco_fixed_camera as scoring
from report_tco_fixed_camera_cache import add,comparison,room_key
from run_profiled_d0_local import DOCKER,docker_json
from run_profiled_d1_local import host_lock
from score_tco_frontier_low_cpu import launch_low_cpu
from tco_frontier_depth_storage_stage import (ARMS,PRIVATE,PUBLIC,QUAL,REGISTER,ROOT,STUDY,WORKER,committed,
                                            first,gpu,read,seal,sha,verify)
from tco_frontier_projection_stage import PUBLIC as PACKED_PUBLIC, REGISTER as PACKED_REGISTER


METRICS=("accuracy_mm","completeness_mm","scene_seconds","peak_allocated_bytes")


def quiescent():
    live=subprocess.check_output(DOCKER+["ps","-q"],text=True,timeout=25).splitlines()
    states=docker_json(["inspect",*live]) if live else []
    paused=[s for s in states if s["State"].get("Paused")]
    active=[s for s in states if not s["State"].get("Paused")]
    research=[s["Name"] for s in active if s["HostConfig"].get("DeviceRequests") or "tco.study" in (s["Config"].get("Labels") or {})
              or s["Name"].startswith(("/tco-","/frontier-"))]
    research += [s["Name"] for s in paused if s["HostConfig"].get("DeviceRequests")]
    if research:
        raise RuntimeError("Research CPU or GPU workload remains active: "+", ".join(research))
    return dict(active_services=sorted(s["Name"].lstrip("/") for s in active),
                paused_cpu_services=sorted(s["Name"].lstrip("/") for s in paused))


def run(reg,batch,arm,room,seed):
    if read(QUAL)["registration_sha256"]!=sha(REGISTER) or not read(QUAL)["passed"]:
        raise ValueError("Native GPU signed qualification required")
    jobs=[j for j in reg["jobs"] if j["batch"]==batch and (not arm or j["arm"]==arm)
          and (not room or j["room"]==room) and (not seed or j["seed"]==seed)]
    if not jobs:
        raise ValueError("No registered jobs match the supplied filters")
    with host_lock(),patch.multiple(gpu,MANIFEST=REGISTER,PRIVATE=PRIVATE,STUDY=STUDY,PREP=first.PACKETS,WORKER=WORKER):
        gpu.verify_runtime(reg)
        for j in jobs:
            if (PRIVATE/"PAUSE").exists():
                break
            if batch in ("extension","replication"):
                prior="pilot" if batch=="extension" else "extension"
                decision=read(PUBLIC/(prior+"_decision.json"))
                if decision["registration_sha256"]!=sha(REGISTER):
                    raise ValueError("Previous gate used a different registration")
                if not decision["methods"][j["arm"]]["advance"]:
                    if arm:
                        raise ValueError("Registered prior gate has not promoted "+arm)
                    continue
            previous=gpu.terminal_rows(j)
            if previous and previous[-1][1]["status"]=="completed":
                continue
            if previous:
                previous_status=previous[-1][1]["status"]
                if previous_status=="oom" or (previous_status=="timeout" and len(previous)>=reg["evaluation"]["max_attempts"]):
                    print("Preserved terminal deployment failure",j["id"],previous_status,flush=True)
                    continue
                if previous_status not in reg["evaluation"]["retry_statuses"]:
                    raise RuntimeError("Inspect existing failed case: "+j["id"])
            for a in range(len(previous),reg["evaluation"]["max_attempts"]):
                services=quiescent()
                seal(PRIVATE/"quiet"/(j["id"]+f"_{a+1}.json"),dict(other_services=services,registration_sha256=sha(REGISTER)))
                status=gpu.launch(j,reg)
                if status not in reg["evaluation"]["retry_statuses"]:
                    break
            attempts=gpu.terminal_rows(j)
            if not attempts:
                raise RuntimeError("Registered job has no terminal receipt: "+j["id"])
            record=attempts[-1]
            if record[1]["status"] in ("oom","timeout"):
                print("Preserved terminal deployment failure",j["id"],record[1]["status"],flush=True)
                continue
            if record[1]["status"]!="completed":
                raise RuntimeError("Inspect the failed native DPT clean case: "+j["id"])
            v=read(record[0]/"model/complete.json")
            if (v["active_counts"]!=[384]*10 or v["completed_adam_updates"]!=10 or len(v["depth_storage_tapes"])!=10
                    or any(t["path"] not in ("compressed","dense_fallback","zero") for t in v["depth_storage_tapes"])):
                raise ValueError("Native clean receipt has changed scope")
            print("Native source forecasts / actual renderer matches",v["forecasts_matching_renderer"],v["actual_single_source_renderer_matches"])


def decision(reg,batch,snapshot):
    controls=first.PUBLIC/"stage1_gpu/gpu_rows.json"
    preds=PUBLIC/"gpu_rows.json"
    packed=PACKED_PUBLIC/"gpu_rows.json"
    if batch=="pilot":
        targets={"office/seq-02","courtyard"}
    else:
        targets=set(first.ROOMS)
    expected_seeds=list(first.SEEDS) if batch=="replication" else [17]
    promoted=set(ARMS)
    if batch!="pilot":
        previous=read(PUBLIC/(("pilot" if batch=="extension" else "extension")+"_decision.json"))
        if previous["registration_sha256"]!=sha(REGISTER):
            raise ValueError("Previous decision is for a different registry")
        promoted={a for a in ARMS if previous["methods"][a]["advance"]}
    room_seeds={room_key(j):expected_seeds for j in reg["jobs"] if j["room"] in targets}
    index={}
    failed={}
    sources=[(controls,first.LEDGER,{"Full10"}),(packed,PACKED_REGISTER,{"PackedDirect10"}),(preds,REGISTER,set(ARMS))]
    for source,ledger,arms in sources:
        payload=read(source)
        plan=read(ledger)
        records={j["id"]:j for j in plan["jobs"]}
        if payload["registration_sha256"]!=sha(ledger):
            raise ValueError("Changed model registration")
        for r in payload["rows"]:
            if r["arm"] in arms and r.get("terminal_sha256") and (r["status"]=="oom" or (
                    r["status"]=="timeout" and r.get("attempt",0)>=plan["evaluation"]["max_attempts"])):
                failed[(room_key(r),r["arm"],r["seed"])]=dict(status=r["status"],id=r["id"],terminal_sha256=r["terminal_sha256"])
            if r["status"]!="completed" or r["arm"] not in arms or r["readout"] not in ("supplied","native"):
                continue
            j=records[r["id"]]
            if any(r.get(k)!=j[k] for k in ("arm","room","steps","dataset","frames","seed","input_sha256","reference_sha256")):
                raise ValueError("Wrong signed case")
            add(index,r,r["readout"])
    methods={}
    for arm in ARMS:
        pairs={}
        for baseline in ("Full10","PackedDirect10"):
            for endpoint in ("supplied","native"):
                c=comparison(index,room_seeds,arm+"/"+endpoint,baseline+"/"+endpoint,METRICS)
                for room,seeds in room_seeds.items():
                    for s in seeds:
                        a=index.get((room,arm+"/"+endpoint,s))
                        b=index.get((room,baseline+"/"+endpoint,s))
                        if a and b and a["view_permutations"]!=b["view_permutations"]:
                            raise ValueError("Source schedule mismatch")
                pairs[baseline+"/"+endpoint]=c
        pairs["deployed_supplied_vs_Full10_native"]=comparison(
            index,room_seeds,arm+"/supplied","Full10/native",METRICS)
        main=pairs["Full10/supplied"]
        ok=main["complete_coverage"] and all(main["metrics"][k]["ratio"]<=1.05 for k in METRICS[:2]) and any(
             main["metrics"][k]["ratio"]<1 for k in METRICS[2:])
        missing={(room,endpoint.split("/")[0],seed) for c in pairs.values() for room,endpoint,seed in c["missing"]}
        censored=[failed[k] for k in sorted(missing) if k in failed]
        pending=[list(k) for k in sorted(missing) if k not in failed]
        methods[arm]=dict(advance=ok and arm in promoted,entered_gate=arm in promoted,comparisons=pairs,
                          paired_terminal_failures=censored,open_cases=pending)
    result=dict(batch=batch,methods=methods,registration_sha256=sha(REGISTER),evidence={str(src.relative_to(ROOT)):sha(src) for src,_,_ in sources},rental_compute_usd=0)
    if snapshot:
        result["status"]="interim snapshot; missing matched ordinary or packed scores cannot count as an advance or a rejection"
    if not snapshot and any(methods[arm]["open_cases"] for arm in promoted):
        raise ValueError("Use an intermediate snapshot until promoted arms have paired ordinary and packed controls")
    dest=PUBLIC/(snapshot or batch+"_decision.json")
    if dest.parent!=PUBLIC or dest.suffix!=".json":
        raise ValueError("Expected a local result filename")
    seal(dest,result)
    print(batch,[(a,data["advance"]) for a,data in methods.items()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","score","decide","archive"))
    p.add_argument("--batch",choices=("pilot","extension","replication"),default="pilot")
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--room",choices=first.ROOMS)
    p.add_argument("--seed",type=int,choices=first.SEEDS)
    p.add_argument("--snapshot")
    args=p.parse_args()
    reg=verify()
    committed(ROOT/"scripts/tco_frontier_depth_storage_clean.py", QUAL)
    if args.action=="run":
        run(reg,args.batch,args.arm,args.room,args.seed)
    elif args.action=="score":
        dispatch=partial(launch_low_cpu,private=PRIVATE,prepared=first.PACKETS)
        with patch.object(gpu,"PRIVATE",PRIVATE),patch.multiple(scoring,MANIFEST=REGISTER,PRIVATE=PRIVATE,
                   PUBLIC=PUBLIC,STUDY=STUDY,PREP=first.PACKETS,launch=dispatch):
            scoring.release()
    elif args.action=="archive":
        import archive_tco_fixed_camera as archive
        for attempt in (PRIVATE/"cases").glob("*/attempt*"):
            if not (attempt/"terminal.json").is_file():
                raise ValueError("Unsealed case: "+str(attempt))
        mirror=Path("E:/ResearchData/TCO/research_results/tco_frontier_v1/depth_storage")
        with patch.multiple(archive,PRIVATE=PRIVATE,PUBLIC=PUBLIC,MANIFEST=REGISTER,MIRROR=mirror,
                            STAGES=("cases","scores","scoring","quiet","qualification")):
            archive.archive()
    else:
        decision(reg,args.batch,args.snapshot)
