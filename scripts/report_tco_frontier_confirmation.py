"""Publish paired, separately replicated fresh effects and verify bootstrap arithmetic."""
import argparse
import math
import random
from statistics import mean,median

import numpy as np

from lock_tco_frontier_confirmation import DESIGN, METRICS, NOMINEE, POLICY, PUBLIC, ROSTER, SEEDS, locked, need, read, seal, sha
from report_tco_fixed_camera_cache import DRAW_SEED, add, comparison, room_key
from run_tco_frontier_confirmation import GLOBAL_SEAL, ROWS


def independent_bounds(index, seeds, left, right, fields, draws):
    """Compute the same resamples directly from same-seed arrays using NumPy."""
    sites=sorted(seeds)
    counts={len(s) for s in seeds.values()}
    need(counts=={3},"Three matched seeds per site required")
    raw=[]
    for site in sites:
        pair=[]
        for seed in seeds[site]:
            rows=[index[site,ep,seeds[site][0] if ep.startswith("ZERO/") else seed] for ep in (left,right)]
            pair.append([[r[k] for k in fields] for r in rows])
        raw.append(pair)
    vals=np.asarray(raw,dtype=np.float64)
    mid=np.median(vals,axis=1)
    rooms=mid[:,0]/mid[:,1]
    rng=random.Random(DRAW_SEED)
    # The primary implementation enumerates the 3^3 ordered seed choices in
    # lexicographic order. Base-three digits reconstruct that draw explicitly.
    choices=np.asarray([[(rng.randrange(len(sites)),rng.randrange(27)) for _ in sites] for _ in range(draws)],dtype=int)
    code=choices[:,:,1]
    digits=np.stack([code//9,(code//3)%3,code%3],axis=-1)
    sampled=np.median(vals[choices[:,:,0,None],digits],axis=2)
    ratios=(sampled[:,:,0]/sampled[:,:,1]).mean(axis=1)
    return {k:dict(point=float(rooms[:,i].mean()),upper=float(np.quantile(ratios[:,i],.95)),
                   site={s:float(rooms[j,i]) for j,s in enumerate(sites)}) for i,k in enumerate(fields)}


def no_retries(index, rooms, left,right):
    results,complete={},0
    for room,seeds in rooms.items():
        pairs=[]
        for seed in seeds:
            a=index.get((room,left,seed))
            b=index.get((room,right,SEEDS[0] if right.startswith("ZERO/") else seed))
            if a and b and a.get("allocation_retries")==b.get("allocation_retries")==0:
                pairs.append([a["scene_seconds"],b["scene_seconds"]])
        if pairs:
            results[room]=dict(pairs=len(pairs),candidate_seconds=median(p[0] for p in pairs),
                               control_seconds=median(p[1] for p in pairs))
            complete+=len(pairs)
    return dict(registered_pairs=sum(map(len,rooms.values())),covered_pairs=complete,represented_sites=len(results),
                per_site=results,equal_site_ratio=mean(r["candidate_seconds"]/r["control_seconds"] for r in results.values()) if results else None)


def analyze(reg,scores,draws=10000):
    jobs={j["id"]:j for j in reg["jobs"]}
    obs=scores["rows"]
    need({r["id"] for r in obs}==set(jobs),"Incomplete registered terminal roster")
    candidate=reg["selected"]
    timed="Full"+str(reg["time_control"])
    statuses,index={},{}
    seen={}
    support={}
    orders={}
    for r in obs:
        j=jobs[r["id"]]
        need(all(r.get(k)==j[k] for k in ("id","dataset","room","cohort","arm","steps","seed","frames","input_sha256","reference_sha256")),
             "Changed fresh case identity")
        need(statuses.setdefault(j["id"],r["status"])==r["status"],"Inconsistent terminal endpoint state")
        if r["status"]!="completed":
            continue
        need(r["completed_adam_updates"]==j["steps"] and r["readout"] in ("supplied","native") and
             r["site_group"]==j["site_group"] and all(math.isfinite(r[k]) and r[k]>0 for k in METRICS),"Invalid scored case")
        ss=(r["dataset"],r["room"],r["seed"])
        shape=(r["input_sha256"],r["reference_sha256"],tuple(r["frames"]),r["valid_points"],r["emitted_points"])
        need(support.setdefault(ss,shape)==shape,"Fresh support differs across readouts")
        order=r["view_permutations"]
        need(len(order)==j["steps"] and all(sorted(v)==list(range(5)) for v in order),"Invalid source permutation")
        order_key=(ss,"balanced" if j["arm"].startswith("Balanced") else "original")
        previous=orders.get(order_key,[])
        count=min(len(previous),len(order))
        need(previous[:count]==order[:count],"Paired fresh renderer schedules differ")
        if len(order)>len(previous):
            orders[order_key]=order
        seen.setdefault(j["id"],set()).add(r["readout"])
        add(index,r,r["readout"])
    need(all(v=={"native","supplied"} for v in seen.values()),"Missing raw or calibrated fresh endpoint")
    releases={}
    for cohort,specs in reg["rooms"].items():
        need(len(specs)==len({x["site_group"] for x in specs})==len({x["room"] for x in specs})==6,"Site duplication")
        mapping={room_key(r):list(SEEDS) for r in specs}
        dataset_jobs=[j for j in jobs.values() if j["cohort"]==cohort]
        armset={j["arm"] for j in dataset_jobs}
        comp=["Full10/supplied","Full10/native","Cache10/supplied","ZERO/supplied",timed+"/supplied"]
        if candidate.startswith("Balanced"):
            comp+=["BalancedFull10/supplied"]
        by_control={}
        for ep in dict.fromkeys(comp):
            if candidate==ep:
                by_control[ep]=dict(identical_candidate=True)
                continue
            c=comparison(index,mapping,candidate,ep,METRICS,singleton=("ZERO/supplied",),draws=draws)
            if c["complete_coverage"]:
                independent=independent_bounds(index,mapping,candidate,ep,METRICS,draws)
                for metric,d in independent.items():
                    v=c["metrics"][metric]
                    need(math.isclose(d["point"],v["ratio"],rel_tol=1e-12) and math.isclose(d["upper"],v["upper_95"],rel_tol=1e-12)
                         and all(math.isclose(val,c["per_room"][s][metric]["ratio"],rel_tol=1e-12) for s,val in d["site"].items()),
                         "Independent paired arithmetic disagrees")
            c["retry_free_timing"]=no_retries(index,mapping,candidate,ep)
            by_control[ep]=c
        missed=[dict(id=j["id"],status=statuses[j["id"]]) for j in dataset_jobs if statuses[j["id"]]!="completed"]
        independent_coverage={}
        for a in armset:
            for output in ("supplied","native"):
                ep=a+"/"+output
                matches=[r for (s,endpoint,_),r in index.items() if s in mapping and endpoint==ep and
                         0<=r.get("independent_rescore_max_abs_mm",math.inf)<=.0001]
                independent_coverage[ep]=sorted(r["id"] for r in matches)
        complete=(not missed and all(independent_coverage.values()) and
                  all(v.get("identical_candidate") or v["complete_coverage"] for v in by_control.values()))
        gates={}
        for ep in dict.fromkeys(["Full10/supplied","Full10/native"]+(["BalancedFull10/supplied"] if candidate.startswith("Balanced") else [])):
            cp=by_control[ep]
            for key,threshold in zip(METRICS,(1.05,1.05,1.,1.)):
                if ep=="Full10/native" and key not in METRICS[:2]:
                    # These costs are reported. The comparable deployed baseline uses its matched output.
                    continue
                mode="unavailable"
                if cp["complete_coverage"]:
                    val=cp["metrics"][key]
                    compare=(lambda s:s<=threshold) if key in METRICS[:2] else (lambda s:s<threshold)
                    mode=("pass" if compare(val["ratio"]) and compare(val["upper_95"]) else
                          "point_miss" if not compare(val["ratio"]) else "inconclusive")
                gates[ep+" "+key]=mode
        verdict=("incomplete" if not complete else "pass" if all(v=="pass" for v in gates.values()) else
                 "point_miss" if "point_miss" in gates.values() else "inconclusive")
        releases[cohort]=dict(candidate=candidate,registered_sites=6,registered_jobs=len(dataset_jobs),terminal_failures=missed,
                              rescores=independent_coverage,method_comparisons=by_control,gates=gates,verdict=verdict)
    return dict(candidate=candidate,bootstrap_draws=draws,paired_seed=DRAW_SEED,datasets=releases,
                two_dataset_confirmation=all(r["verdict"]=="pass" for r in releases.values()))


def markdown(report):
    out=["# Fresh confirmation", "", "All methods use five views. Each independent site contributes one three-seed median per adapted arm. Lower values favor the candidate on both ground-truth surface errors, elapsed time and peak live memory.", ""]
    for cohort,tab in report["datasets"].items():
        out.extend([f'## {cohort} · {tab["verdict"]}',"",f'{tab["candidate"]} across {tab["registered_sites"]} sites and {tab["registered_jobs"]} registered model jobs.',"",
                    "| Comparator | Accuracy change, upper | Completeness change, upper | Time ratio, upper | Peak live ratio, upper |",
                    "|---|---:|---:|---:|---:|"])
        for label,c in tab["method_comparisons"].items():
            if c.get("identical_candidate"):
                continue
            if not c["complete_coverage"]:
                out.append(f"| {label} | Incomplete | Incomplete | Incomplete | Incomplete |")
                continue
            cells=[]
            for k in METRICS:
                val=c["metrics"][k]
                cells.append(f'{val["percent_change"]:+.2f}%, {(val["upper_95"]-1)*100:+.2f}%' if k in METRICS[:2]
                             else f'{val["ratio"]:.3f}, {val["upper_95"]:.3f}')
            out.append("| "+" | ".join([label]+cells)+" |")
        out.append("")
        main=tab["method_comparisons"]["Full10/supplied"]
        if main["complete_coverage"]:
            out.extend(["| Independent site | Candidate / Full10 accuracy, mm | Candidate / Full10 completeness, mm | Seconds | Peak live MiB |",
                        "|---|---:|---:|---:|---:|"])
            for name,room in sorted(main["per_room"].items()):
                entries=[]
                for metric in METRICS:
                    a,b=room[metric]["candidate"],room[metric]["control"]
                    if metric=="peak_allocated_bytes":
                        a,b=a/2**20,b/2**20
                    entries.append(f"{a:.3f} / {b:.3f}")
                out.append("| "+" | ".join([name]+entries)+" |")
            plain=main["retry_free_timing"]
            out.extend(["",f'Both methods recorded zero allocator retries in {plain["covered_pairs"]} of {plain["registered_pairs"]} paired timings across {plain["represented_sites"]} sites.'])
            if plain["equal_site_ratio"] is not None:
                out.append(f'The equal-site elapsed-time ratio across those retry-free pairs was {plain["equal_site_ratio"]:.3f}.')
            out.append("")
        if tab["terminal_failures"]:
            out.append(f'{len(tab["terminal_failures"])} registered jobs ended without a score. The JSON records each failed case and its terminal status.')
            out.append("")
    return "\n".join(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    opts=p.parse_args()
    reg=locked()
    rows=read(ROWS)
    need(rows["predictions_sha256"]==sha(GLOBAL_SEAL) and rows["roster_sha256"]==sha(ROSTER)
         and rows["nominee_sha256"]==sha(NOMINEE),"Raw fresh scores detached from locked predictions")
    design=read(DESIGN)
    need(design["paired_bootstrap_seed"]==DRAW_SEED,"Bootstrap seed changed")
    result=analyze(reg,rows,design["paired_bootstrap_draws"])
    result.update(row_sha256=sha(ROWS),nominee_sha256=sha(NOMINEE),roster_sha256=sha(ROSTER),policy_sha256=sha(POLICY))
    target=PUBLIC/"fresh_verdict.json"
    document=PUBLIC/"fresh_verdict.md"
    if opts.verify:
        need(read(target)==result and document.read_text(encoding="utf-8")==markdown(result),"Published verdict differs")
    else:
        seal(target,result)
        if document.is_file():
            need(document.read_text(encoding="utf-8")==markdown(result),"Published Markdown differs")
        else:
            document.write_text(markdown(result),encoding="utf-8")
    print([(k,v["verdict"]) for k,v in result["datasets"].items()])
