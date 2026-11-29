"""Release deployment resource and depth-support diagnostics from signed case receipts."""
import argparse
from collections import Counter
from unittest.mock import patch

from tco_frontier_depth_storage_stage import ARMS,PRIVATE,PUBLIC,REGISTER,first,gpu,read,seal,sha
import tco_frontier_projection_stage as projection


FIELDS=("checkpoint_seconds","placement_seconds","shared_model_seconds","primary_readout_seconds","supplied_readout_seconds",
        "scene_seconds","supplied_scene_seconds","cold_seconds","peak_allocated","supplied_peak_allocated",
        "peak_reserved","supplied_peak_reserved","allocation_retries","oom_count","host_peak_bytes")


def receipt(root,job):
    with patch.object(gpu,"PRIVATE",root):
        att=gpu.terminal_rows(job)
    if not att or att[-1][1]["status"]!="completed":
        return None
    path,term=att[-1]
    f=path/"model/complete.json"
    r=read(f)
    if (any(job[k]!=r[k] for k in ("id","room","seed","arm","steps","frames","input_sha256")) or
            r["completed_adam_updates"]!=10 or r["active_counts"]!=[384]*10 or r["cap_mib"]!=8960):
        raise ValueError("Wrong ten-update model, packet, rank or memory allowance")
    row=dict(id=job["id"],terminal_sha256=sha(path/"terminal.json"),receipt_sha256=sha(f),
             **{k:r[k] for k in FIELDS},raster_shape=r["raster_shape"])
    if job["arm"] in ARMS:
        t=r["depth_storage_tapes"]
        paths=Counter(x["path"] for x in t)
        if len(t)!=10 or any(x["native_views"]!=5 or x["path"] not in ("compressed","dense_fallback","zero") for x in t):
            raise ValueError("Wrong per-update depth-head coverage")
        if any(x["path"]=="compressed" and (x["actual"]!=[x["forecast"]] or x["native_unpacks"]<=0) for x in t):
            raise ValueError("Unsafe compact backward on unsupported derivative")
        row.update(support_paths=dict(paths),forecast_matches_renderer=r["forecasts_matching_renderer"],
                   actual_matches_renderer=r["actual_single_source_renderer_matches"],
                   updates=[dict(forecast=x["forecast"],renderer=v[0],actual=x["actual"],path=x["path"],
                                 packed_saves=x["packed_saves"],full_eligible_bytes=x["distinct_candidate_storage_bytes"],
                                 compact_bytes=x["allocated_slice_bytes"]) for x,v in zip(t,r["view_permutations"])])
    return row,r["view_permutations"]


def report(batch,candidates_only=False):
    study=read(REGISTER)
    indexing={}
    for root,p,arms in ((first.PRIVATE,first.LEDGER,{"Full10"}),(projection.PRIVATE,projection.REGISTER,{"PackedDirect10"}),
                        (PRIVATE,REGISTER,set(ARMS))):
        for job in read(p)["jobs"]:
            if job["arm"] in arms and job["steps"]==10 and job["phase"]=="clean":
                indexing[(job["room"],job["seed"],job["arm"])]=(root,job)
    source=[j for j in study["jobs"] if j["batch"]==batch]
    results=[]
    for room,seed in sorted({(j["room"],j["seed"]) for j in source}):
        cases={}
        order=None
        for a in ARMS if candidates_only else ("Full10","PackedDirect10",*ARMS):
            root,job=indexing[(room,seed,a)]
            pair=receipt(root,job)
            if pair:
                metric,perms=pair
                if order is not None and perms!=order:
                    raise ValueError("Changed actual renderer schedule for paired comparisons")
                order=perms
                cases[a]=metric
        compare={}
        for candidate,control in (("Storage10","Full10"),("PackedStorage10","PackedDirect10"),("PackedStorage10","Full10")):
            if candidate not in cases or control not in cases:
                continue
            c,b=cases[candidate],cases[control]
            compare[candidate+"/"+control]=dict(supplied_seconds_saved=b["supplied_scene_seconds"]-c["supplied_scene_seconds"],
                supplied_speedup=b["supplied_scene_seconds"]/c["supplied_scene_seconds"],
                supplied_peak_mib_saved=(b["supplied_peak_allocated"]-c["supplied_peak_allocated"])/2**20,
                native_seconds_saved=b["scene_seconds"]-c["scene_seconds"],
                native_peak_mib_saved=(b["peak_allocated"]-c["peak_allocated"])/2**20,
                both_zero_allocator_retries=c["allocation_retries"]==b["allocation_retries"]==0)
        results.append(dict(room=room,seed=seed,methods=cases,paired=compare))
    out=dict(batch=batch,registration_sha256=sha(REGISTER),gpu_signed_qualification_sha256=sha(PUBLIC/"gpu_qualification.json"),
                controls={a:sha(p) for a,p in (("Full10",first.LEDGER),("PackedDirect10",projection.REGISTER))},rooms=results,rental_compute_usd=0)
    if candidates_only:
        out["scope"]="sealed storage arms while matched comparator generation continues"
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch",choices=("pilot","extension","replication"))
    p.add_argument("--output",help="Immutable local JSON snapshot basename")
    p.add_argument("--candidates-only",action="store_true",help="Emit completed storage cases without opening in-progress comparator attempts")
    args=p.parse_args()
    result=report(args.batch,args.candidates_only)
    if args.output:
        dest=PUBLIC/args.output
        if dest.parent!=PUBLIC or dest.suffix!=".json":
            raise ValueError("Result must be a local JSON filename")
        seal(dest,result)
    for row in result["rooms"]:
        print(row["room"],row["seed"],list(row["methods"]),row["paired"])
