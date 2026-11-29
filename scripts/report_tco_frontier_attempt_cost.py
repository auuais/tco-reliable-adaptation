"""Report the measured worker time consumed by all attempts per delivered five-view result."""
import argparse
import numpy as np

from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_stage1_gpu import LEDGER, PUBLIC, SEEDS
from tco_frontier_projection_stage import REGISTER as PROJECTION
from tco_frontier_depth_storage_stage import REGISTER as STORAGE


PRIVATE=ROOT/"reports/tco_frontier_v1"


def collect(job, directory, limit):
    path=directory/"cases"/job["id"]
    attempts=[]
    for n,folder in enumerate(sorted(path.glob("attempt[0-9][0-9]")),1):
        if not (folder/"terminal.json").is_file():
            return None
        if folder.name!=f"attempt{n:02d}" or read(folder/"job.json")!=job:
            raise ValueError("Nonconsecutive or mismatched attempt")
        terminal=read(folder/"terminal.json")
        if (not terminal["stopped"] or terminal["rental_compute_usd"]!=0 or terminal["id"]!=job["id"]
                or terminal["attempt"]!=n or terminal["wall_seconds"]<=0):
            raise ValueError("Incomplete worker accounting")
        attempts.append(dict(attempt=n,status=terminal["status"],wall_seconds=terminal["wall_seconds"],
                             receipt_sha256=sha(folder/"terminal.json")))
    if not attempts:
        return None
    last=attempts[-1]["status"]
    if last in limit["retry_statuses"] and len(attempts)<limit["max_attempts"]:
        return None
    obs=dict(id=job["id"],dataset=job["dataset"],room=job["room"],seed=job["seed"],arm=job["arm"],
             input_sha256=job["input_sha256"],frames=job["frames"],attempts=attempts,terminal=last,
             occupied_seconds=sum(r["wall_seconds"] for r in attempts))
    if last=="completed":
        native=folder/"model/complete.json"
        data=read(native)
        if sha(native)!=terminal["complete_sha256"] or data["completed_adam_updates"]!=job["steps"]:
            raise ValueError("Completed case has no verified model result")
        obs.update(supplied_scene_seconds=data["supplied_scene_seconds"],last_attempt_retries=data["allocation_retries"],
                   peak_mib=data["supplied_peak_allocated"]/2**20)
    return obs


def distribution(values):
    if not values:
        return None
    return dict(n=len(values),median=float(np.median(values)),p90=float(np.quantile(values,.9)),max=max(values))


def run(stage):
    if stage in ("fresh","fresh-completion"):
        if stage=="fresh-completion":
            from tco_frontier_completion_fresh import ROSTER, SEAL as GLOBAL_SEAL, locked
            folder="completion_fresh"
        else:
            from lock_tco_frontier_confirmation import ROSTER, locked
            from run_tco_frontier_confirmation import GLOBAL_SEAL
            folder="confirmation"
        locked()
        if not GLOBAL_SEAL.is_file() or read(GLOBAL_SEAL)["roster_sha256"]!=sha(ROSTER):
            raise ValueError("Wait for the global fresh prediction manifest")
        paths=[(folder,ROSTER,None)]
        output=PUBLIC/folder/"attempt_cost.json"
    else:
        paths=[("stage1_gpu",LEDGER,"Full10"),("projection",PROJECTION,"PackedDirect10"),
               ("depth_storage",STORAGE,"PackedStorage10")]
        output=PUBLIC/("attempt_cost_"+stage+".json")
    rows=[]
    plans={}
    for folder,plan,arm in paths:
        reg=read(plan)
        plans[folder]=sha(plan)
        jobs=[j for j in reg["jobs"] if (arm is None or (j["arm"]==arm and j["phase"]!="engineering" and j["steps"]==10
                      and j["seed"] in ([17] if stage=="pilot" else SEEDS)))]
        if not jobs or (arm and len(jobs)!=(5 if stage=="pilot" else 15)):
            raise ValueError("Missing registered sites/seeds in "+folder)
        for j in jobs:
            row=collect(j,PRIVATE/folder,reg["evaluation"])
            if row is None:
                raise RuntimeError("Terminal evidence still pending for "+j["id"])
            rows.append(row)
    summaries={}
    for dataset in ["all",*sorted({r["dataset"] for r in rows})]:
        rr=[r for r in rows if dataset=="all" or dataset==r["dataset"]]
        groups={}
        for arm in sorted({r["arm"] for r in rr}):
            chosen=[r for r in rr if r["arm"]==arm]
            ok=[r for r in chosen if r["terminal"]=="completed"]
            groups[arm]=dict(registered=len(chosen),delivered=len(ok),
                attempts=sum(len(r["attempts"]) for r in chosen),
                timed_out_attempts=sum(t["status"]=="timeout" for r in chosen for t in r["attempts"]),
                total_occupied_seconds=sum(r["occupied_seconds"] for r in chosen),
                failed_case_seconds=sum(r["occupied_seconds"] for r in chosen if r["terminal"]!="completed"),
                delivered_occupied_seconds=distribution([r["occupied_seconds"] for r in ok]),
                delivered_scene_seconds=distribution([r["supplied_scene_seconds"] for r in ok]),
                delivered_with_cuda_allocator_retry=sum(r["last_attempt_retries"]>0 for r in ok))
        summaries[dataset]=groups
    seal(output,dict(stage=stage,plans=plans,rows=rows,summaries=summaries,rental_compute_usd=0,
         definition="Occupied seconds sum the wall time recorded by the host for every attempt through a terminal status, including a preceding timeout and its cleanup. This includes startup, checkpoint loading and additional diagnostics. It excludes queueing between attempts, CPU reference scoring and intervals outside each recorded attempt. Time-to-delivery distributions use successful cases only; the table retains all failures and their cost. Quantiles are descriptive, especially for five pilot inputs. Original registered scene-time and peak measures retain their own definitions."))
    print(summaries["all"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("pilot","replication","fresh","fresh-completion"))
    run(p.parse_args().stage)
