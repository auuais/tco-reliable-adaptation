"""Separate the fixed cutoff, triggered triplets, full conditional result and omitted-block sensitivity."""
import argparse
from collections import Counter,defaultdict
import json
import subprocess

from report_tco_fixed_camera_cache import add,comparison,room_key
from report_tco_frontier_attempt_cost import collect
from tco_frontier_completion import (ARMS,PRIVATE,PUBLIC,REGISTER,ROOT,ROSTER,SOURCES,
                                     committed,key,locked,need,read,seal,sha)
from lock_tco_frontier_confirmation import git_snapshot


METRICS=("accuracy_mm","completeness_mm","scene_seconds","peak_allocated_bytes")
REPORT=PUBLIC/"completion_analysis.json"


def case(job,location,scores,evaluation,ledger,worker,quiet=None):
    result=collect(job,location,evaluation)
    need(result is not None,"An original or supplemental case lacks a final status: "+job["id"])
    found=[r for r in scores if r["id"]==job["id"] and r["readout"] in ("native","supplied")]
    need(found and all(r["status"]==result["terminal"] and all(r[k]==job[k] for k in
          ("arm","dataset","room","seed","steps","frames","input_sha256","reference_sha256")) for r in found),
         "Released scores for case are missing, stale, or unmatched: "+job["id"])
    for i,a in enumerate(result["attempts"],1):
        d=location/"cases"/job["id"]/f"attempt{i:02d}"
        start=read(d/"start.json")
        need(start["registration_sha256"]==sha(ledger) and start["worker_sha256"]==sha(worker) and
             start["timeout_seconds"]==evaluation["watchdog_seconds"] and "NVIDIA GeForce RTX 3080" in start["device"],
             "Original/supplement deadline, worker or hardware mismatch")
        a["start_sha256"]=sha(d/"start.json")
    if quiet is not None:
        q=read(quiet)
        need(q["roster_sha256"]==sha(ledger) and q["worker_sha256"]==sha(worker),"Wrong quiet-host confirmation")
        result["quiet_host_sha256"]=sha(quiet)
    result["readouts"]={}
    if result["terminal"]=="completed":
        complete=d/"model/complete.json"
        v=read(complete)
        need(v["active_counts"]==[384]*10 and v["completed_adam_updates"]==10 and v["cap_mib"]==8960,
             "Incorrect full-scope model receipt")
        need(len(found)==2 and {r["readout"] for r in found}=={"native","supplied"},"Missing or duplicate scored endpoint")
        for r in found:
            need(r["model_receipt_sha256"]==sha(complete) and r["view_permutations"]==v["view_permutations"] and
                 r["predictions_sha256"]==v["predictions_sha256"] and r["readouts_sha256"]==v["readouts_sha256"],
                 "Wrong scored model products")
            need(r["score_sha256"]==sha(location/"scores/first"/(job["id"]+".json")),"Changed score record")
            result["readouts"][r["readout"]]={k:r[k] for k in ("id","arm","dataset","room","seed","frames","input_sha256",
                "reference_sha256","valid_points","emitted_points","view_permutations","score_sha256","model_receipt_sha256",
                "allocation_retries","oom_count",*METRICS)}
    else:
        need(all(r.get("terminal_sha256")==result["attempts"][-1]["receipt_sha256"] for r in found),"Unscored original receipt differs")
    return result


def paired_table(blocks,rooms,draws=10000):
    index={}
    for k,arms in blocks.items():
        schedules=[]
        supports=[]
        for item in arms.values():
            for endpoint,r in item["readouts"].items():
                add(index,r,endpoint)
                schedules.append(r["view_permutations"])
                supports.append((r["input_sha256"],r["reference_sha256"],r["frames"],r["valid_points"],r["emitted_points"]))
        need(all(x==schedules[0] for x in schedules) and all(x==supports[0] for x in supports),
             "Unmatched view schedule or surface support in "+str(k))
    comparisons={}
    for method in ARMS[1:]:
        group={}
        for left,right in (("supplied","supplied"),("native","native"),("supplied","native")):
            c=comparison(index,rooms,method+"/"+left,"Full10/"+right,METRICS,draws=draws)
            need(not c["complete_coverage"] or all(c["per_room"][r][m]["ratio"]>0 for r in rooms for m in METRICS),"Invalid ratio")
            group[left+"/"+right]=c
        same=group["supplied/supplied"]
        other=group["supplied/native"]
        group["qualifies_point_limits"]=bool(same["complete_coverage"] and other["complete_coverage"] and
            all(q["metrics"][m]["ratio"]<=1.05 for q in (same,other) for m in METRICS[:2]) and
            all(same["metrics"][m]["ratio"]<1 for m in METRICS[2:]))
        comparisons[method]=group
    return dict(blocks=len(blocks),rooms=rooms,comparisons=comparisons)


def room_seeds(keys):
    out=defaultdict(list)
    for dataset,room,seed in sorted(keys):
        out[dataset+"/"+room].append(seed)
    return dict(out)


def combine(fixed,longer,triggered):
    need(set(longer)==set(triggered) and set(triggered)<=set(fixed),"Incomplete triggered roster")
    for block in list(fixed.values())+list(longer.values()):
        need(set(block)==set(ARMS),"Each block must contain all three methods, including any terminal failures")
    return {k:(longer[k] if k in triggered else b) for k,b in fixed.items()}


def costs(fixed,longer):
    summary={}
    for arm in ARMS:
        group={}
        for name,sources in (("original",[fixed]),("longer",[longer]),("total_occupied",[fixed,longer])):
            items=[cases[arm] for f in sources for cases in f.values()]
            attempts=[a for item in items for a in item["attempts"]]
            group[name]=dict(registered_cases=len(items),delivered=sum(t["terminal"]=="completed" for t in items),
                    attempts=len(attempts),attempt_statuses=dict(Counter(t["status"] for t in attempts)),
                    occupied_wall_seconds=sum(a["wall_seconds"] for a in attempts),
                    nondelivering_attempt_seconds=sum(a["wall_seconds"] for a in attempts if a["status"]!="completed"))
        summary[arm]=group
    return summary


def report(plan):
    template=read(REGISTER)
    fixed={}
    longer={}
    files={}
    prior=read(REPORT)["input_score_files"] if REPORT.exists() else {}
    def load_rows(root,ledger):
        f=root/"gpu_rows.json"
        path=f.relative_to(ROOT).as_posix()
        if prior:
            old=prior[path]
            frozen=git_snapshot(path,old["sha256"],old["commit"])
            need(frozen==old,"Frozen long-run score source changed")
        else:
            committed(f)
            frozen=git_snapshot(path,sha(f))
        data=json.loads(subprocess.check_output(["git","cat-file","blob",frozen["blob"]],cwd=ROOT))
        need(sha(ledger)==data["registration_sha256"] and data["rental_compute_usd"]==0,"Detached score release")
        files[path]=frozen
        return data["rows"]
    for arm,(ledger,location,public,worker) in SOURCES.items():
        rows=load_rows(public,ledger)
        eq=read(ledger)["evaluation"]
        for orig in template["original_cases"]:
            j=orig["jobs"][arm]
            fixed.setdefault(key(j),{})[arm]=case(j,location,rows,eq,ledger,worker)
    if plan["jobs"]:
        rows=load_rows(PUBLIC,ROSTER)
        for j in plan["jobs"]:
            longer.setdefault(key(j),{})[j["arm"]]=case(j,PRIVATE,rows,plan["evaluation"],ROSTER,SOURCES[j["arm"]][3],PRIVATE/"quiet"/(j["id"]+".json"))
    trigger={key(b) for b in plan["original_slots"] if b["timeout_trigger"]}
    composite=combine(fixed,longer,trigger)
    remaining={k:v for k,v in fixed.items() if k not in trigger}
    complete_fixed={k:v for k,v in fixed.items() if all(r["terminal"]=="completed" for r in v.values())}
    need(len(fixed)==15,"Lost original room/seed")
    rows=[dict(dataset=k[0],room=k[1],seed=k[2],original=b,supplemental=longer.get(k),
               composite_source="longer_triplet" if k in trigger else "original_triplet") for k,b in sorted(fixed.items())]
    tables={name:paired_table(sub,room_seeds(sub)) for name,sub in (("fixed_deadline",fixed),("fixed_complete_blocks_only",complete_fixed),
             ("triggered_longer_only",longer),("composite",composite),("omit_triggered_blocks",remaining))}
    return dict(study=plan["study"],template_sha256=sha(REGISTER),roster_sha256=sha(ROSTER),input_score_files=files,
                fixed_blocks=15,triggered_blocks=len(trigger),cells=rows,tables=tables,costs=costs(fixed,longer),
                complete_secondary=all(x["terminal"]=="completed" for b in composite.values() for x in b.values()),rental_compute_usd=0)


def markdown(result):
    out=["# Local TCO completion analysis","",f'The original deadline was 1,200 seconds per attempt. {result["triggered_blocks"]} of 15 blocks triggered a single 3,600-second rerun of every method. Lower error ratios favor the candidate. Each room contributes equally after taking the median across its paired seeds.',"",
         "| Analysis | Method | Covered rooms | Accuracy change | Completeness change | Scene time ratio | Peak ratio |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for label,table in result["tables"].items():
        for arm,g in table["comparisons"].items():
            c=g["supplied/supplied"]
            vals=[f'{(c["metrics"][m]["ratio"]-1)*100:+.2f}%' if m in METRICS[:2] else f'{c["metrics"][m]["ratio"]:.3f}' for m in METRICS] if c["complete_coverage"] else ["Incomplete"]*4
            out.append("| "+" | ".join([label,arm,f'{c["complete"]}/{c["registered_rooms"]}',*vals])+" |")
    out.extend(["","| Method | Original attempts / occupied seconds | Supplemental attempts / occupied seconds | Combined occupied seconds |",
                "|---|---:|---:|---:|"])
    for arm,g in result["costs"].items():
        out.append(f'| {arm} | {g["original"]["attempts"]} / {g["original"]["occupied_wall_seconds"]:.1f} | {g["longer"]["attempts"]} / {g["longer"]["occupied_wall_seconds"]:.1f} | {g["total_occupied"]["occupied_wall_seconds"]:.1f} |')
    out.extend(["","The JSON preserves every original and supplemental terminal outcome, each selected observation, matched support, absolute room errors and uncertainty. The composite describes a policy that spends more time on blocks triggered by original timeouts. The fixed-deadline comparison retains its original missing errors. RunPod spending was $0.",""])
    return "\n".join(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    opt=p.parse_args()
    result=report(locked())
    doc=PUBLIC/"completion_analysis.md"
    if opt.verify:
        need(read(REPORT)==result and doc.read_text(encoding="utf8")==markdown(result),"Published sensitivity differs")
    else:
        seal(REPORT,result)
        if doc.exists():
            need(doc.read_text(encoding="utf8")==markdown(result),"Immutable Markdown differs")
        else:
            doc.write_bytes(markdown(result).encode())
    print("Primary rooms and separate long-deadline blocks",result["fixed_blocks"],result["triggered_blocks"],"secondary complete",result["complete_secondary"])
