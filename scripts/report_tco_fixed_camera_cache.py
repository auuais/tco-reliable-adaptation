"""Replay fixed-camera surface comparisons from public, compact score receipts."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import math
import random
from statistics import mean, median

from replay_tco_final_ln import scalar_summary
from tco_two_track_protocol import ROOT, digest, read, seal


STUDY = "tco_fixed_camera_cache10_v1"
MASTER = ROOT / "manifests" / (STUDY + ".json")
PUBLIC = ROOT / "results" / STUDY
DRAW_SEED = 20261129
DRAWS = 10_000
ERRORS = ("accuracy_mm", "completeness_mm")
TIME = "scene_seconds"
PEAK = "peak_allocated_bytes"
RESOURCES = (TIME, PEAK, "peak_reserved_bytes", "cold_seconds")
CANDIDATES = ("Cache10", "Fixed10")
PRIOR_GROUP_COUNTS = dict(historical_development=(99,99), historical_transfer=(216,216),
                         recent_development=(45,42), recent_alternative=(9,9), recent_stress=(18,18))
SLOTS = ("dataset","room","seed","arm","steps","input_sha256","reference_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def room_key(row):
    return row["dataset"] + "/" + row["room"]


def label(arm, readout):
    return arm + "/" + readout


def usable(row, metrics):
    return row is not None and all(isinstance(row.get(k), (float,int)) and
                                   math.isfinite(row[k]) and row[k] > 0 for k in metrics)


def add(index, row, endpoint):
    key = (room_key(row), label(row["arm"],endpoint), row["seed"])
    require(key not in index,"Duplicate signed endpoint: "+str(key))
    index[key] = row


def subset_index(rows, readouts):
    index = {}
    for r in rows:
        for name in readouts:
            score = r.get("scores",{}).get(name)
            if score is not None and r["status"] == "completed":
                add(index,{**r,**score},name)
    return index


def signature(row):
    return (row["input_sha256"], row["reference_sha256"], tuple(row["frames"]), row["valid_points"])


def comparison(index, room_seeds, left, right, metrics=ERRORS, *, singleton=(), first_only=False, draws=DRAWS):
    """Compare paired room medians. A singleton control is held fixed within each room."""
    resident = {}
    rooms = {}
    missing = []
    for room,seeds in room_seeds.items():
        room_pairs = []
        selected = seeds[:1] if first_only else seeds
        for seed in selected:
            obs = []
            for endpoint in (left,right):
                actual = seeds[0] if endpoint in singleton else seed
                row = index.get((room,endpoint,actual))
                if not usable(row,metrics):
                    missing.append((room,endpoint,actual))
                else:
                    obs.append(row)
            if len(obs)==2:
                require(signature(obs[0])==signature(obs[1]),"Unmatched support, frame order or inputs: "+room)
                room_pairs.append(obs)
        if len(room_pairs)!=len(selected):
            continue
        support = {signature(r) for pair in room_pairs for r in pair}
        require(len(support)==1,"Multiple frame windows or evaluation supports within "+room)
        def medians(side):
            return {m:median(pair[side][m] for pair in room_pairs) for m in metrics}
        num, den = medians(0), medians(1)
        rooms[room] = {m:dict(candidate=num[m], control=den[m],delta=num[m]-den[m],ratio=num[m]/den[m]) for m in metrics}
        # Enumerate all 3^3 matched seed samples once. Frequencies represent ordered draws with replacement.
        n = len(room_pairs)
        resident[room] = [tuple(median(room_pairs[j][0][m] for j in ix) /
                                median(room_pairs[j][1][m] for j in ix) for m in metrics)
                          for ix in product(range(n),repeat=n)]
    out = dict(candidate=left, control=right, registered_rooms=len(room_seeds), complete=len(rooms),
               complete_coverage=len(rooms)==len(room_seeds) and bool(rooms), per_room=rooms,
               missing=[list(k) for k in sorted(set(missing))], metrics={})
    if not rooms:
        return out
    point = {m:{k:v[m]["ratio"] for k,v in rooms.items()} for m in metrics}
    sampled = {m:[] for m in metrics}
    keys = sorted(rooms)
    rng = random.Random(DRAW_SEED)
    for _ in range(draws):
        resample = [rng.choice(resident[rng.choice(keys)]) for _ in keys]
        for metric, values in zip(metrics,zip(*resample)):
            sampled[metric].append(math.fsum(values)/len(values))
    for m in metrics:
        values=point[m]
        summary=scalar_summary(values,sampled[m])
        summary.update(equal_room_candidate=mean(rooms[k][m]["candidate"] for k in keys),
                       equal_room_control=mean(rooms[k][m]["control"] for k in keys),
                       wins=sum(x<1 for x in values.values()),ties=sum(x==1 for x in values.values()),
                       losses=sum(x>1 for x in values.values()))
        out["metrics"][m]=summary
    if all(m in metrics for m in ERRORS):
        out["wins_both"]=sum(all(rooms[k][m]["ratio"]<1 for m in ERRORS) for k in keys)
    return out


def gates(cmp, limits, upper=False):
    verdict={}
    for field,limit in limits.items():
        v=cmp["metrics"].get(field)
        if not cmp["complete_coverage"] or v is None:
            verdict[field]="insufficient_coverage"
            continue
        def inside(x):
            return x<limit if field==TIME else x<=limit
        verdict[field]=("point_miss" if not inside(v["ratio"]) else
                        "inconclusive" if upper and not inside(v["upper_95"]) else "pass")
    return dict(checks=verdict,passed=all(x=="pass" for x in verdict.values()))


def group_name(row):
    if "development" in row["registry"] or row["registry"]=="recent_alternative":
        return "7scenes_development"
    return row["dataset"]+"_transfer"


def archive_analysis(inventory, scored, draws=DRAWS):
    registered={r["id"]:r for r in inventory["rows"]}
    require(len(registered)==len(inventory["rows"]) and len(scored["rows"])==len(registered)
            and {r["id"] for r in scored["rows"]}==set(registered),"Archive slot mismatch")
    for row in scored["rows"]:
        orig=registered[row["id"]]
        require(all(row[k]==orig[k] for k in SLOTS+("registry","frames")),"Archive slot binding changed")
    by_registry=defaultdict(list)
    for r in scored["rows"]:
        by_registry[r["registry"]].append(r)
    require(set(by_registry)==set(PRIOR_GROUP_COUNTS),"Unexpected archive register")
    counts={}
    for name,(n,pred) in PRIOR_GROUP_COUNTS.items():
        items=by_registry[name]
        require(len(items)==n,"Wrong registered count: "+name)
        counts[name]=dict(registered=n,original_predictions=pred,qualified=sum(r["status"]=="completed" for r in items),
                          status=dict(Counter(r["status"] for r in items)))
    windows={(room_key(r),tuple(r["frames"]),r["input_sha256"],r["reference_sha256"]) for r in registered.values()}
    require(len(windows)==15,"Archive should describe fifteen distinct signed windows")
    frozen={}
    for window in sorted({room_key(r) for r in scored["rows"] if r["arm"]=="ZERO"}):
        rr=[r for r in scored["rows"] if room_key(r)==window and r["arm"]=="ZERO" and r["status"]=="completed"]
        ident={(r["input_sha256"],r["scores"]["native"]["point_sha256"]) for r in rr}
        frozen[window]=dict(qualified_frozen_slots=len(rr),distinct_native_reconstructions=len(ident))
    out=dict(coverage=counts,frozen_geometry=frozen,unique_windows=len(windows),original_registered=sum(n for n,_ in PRIOR_GROUP_COUNTS.values()),
             original_saved_runs=sum(n for _,n in PRIOR_GROUP_COUNTS.values()),groups={})
    for era in ("historical","recent"):
        own=[r for r in scored["rows"] if r["registry"].startswith(era)]
        for group in sorted({group_name(r) for r in own}):
            cohort=[r for r in own if group_name(r)==group]
            rooms=sorted({room_key(r) for r in cohort})
            seeds=[42,43,44] if group=="7scenes_development" else [7,77,777]
            room_seeds=dict.fromkeys(rooms,seeds)
            index=subset_index(cohort,("native","supplied"))
            arms=sorted({r["arm"] for r in cohort})
            sources={a:era for a in arms}
            if era=="recent" and "ZERO" not in arms:
                # ZERO is deterministic for a given window; keep the original study named in this comparison.
                zero=[r for r in scored["rows"] if r["registry"].startswith("historical") and r["arm"]=="ZERO"
                      and room_key(r) in rooms]
                index.update(subset_index(zero,("native","supplied")))
                arms.append("ZERO")
                sources["ZERO"]="historical"
            tables={}
            for a in arms:
                tables[a+"_readout"]=comparison(index,room_seeds,label(a,"supplied"),label(a,"native"),draws=draws)
            for a in ("Cache10","Narrow"):
                if a not in arms:
                    continue
                for ref,endpoint in (("Full10","native"),("Full10","supplied"),("ZERO","supplied")):
                    tables[a+"_vs_"+ref+"_"+endpoint]=comparison(index,room_seeds,label(a,"supplied"),
                                                                  label(ref,endpoint),draws=draws)
            out["groups"][era+"_"+group]=dict(rooms=rooms,arm_sources=sources,comparisons=tables)
    return out


def locked_gpu_index(plan, rows):
    jobs={j["id"]:j for j in plan["jobs"] if j["phase"] in ("clean","mechanism")}
    require(len(jobs)==sum(j["phase"] in ("clean","mechanism") for j in plan["jobs"]),"Duplicate registered job ID")
    index={}
    states={}
    seen=set()
    for r in rows:
        if r.get("phase")=="engineering":
            continue
        j=jobs.get(r["id"])
        require(j and all(r[k]==j[k] for k in SLOTS+("cohort","phase","frames")),"Unregistered GPU case or changed input")
        endpoint=r["readout"]
        require((r["id"],endpoint) not in seen,"Repeated GPU readout")
        seen.add((r["id"],endpoint))
        states.setdefault(j["id"],[]).append(r["status"])
        if r["status"]!="completed":
            continue
        require(usable(r,ERRORS) and type(r["valid_points"]) is int and r["valid_points"]>0,"Invalid completed geometry")
        add(index,r,endpoint)
    return jobs,index,states


def time_matched(index, groups, candidate, draws=DRAWS):
    eligible={}
    for k in (4,5):
        # Ordinary timing controls use the first seed of each development room. Match this seed on both sides.
        table=comparison(index,groups["development"],candidate,f"Full{k}/native",(TIME,),first_only=True,draws=draws)
        if table["complete_coverage"]:
            m=table["metrics"][TIME]
            eligible[k]=dict(candidate_seconds=m["equal_room_candidate"],ordinary_seconds=m["equal_room_control"],
                             absolute_difference=abs(m["equal_room_candidate"]-m["equal_room_control"]))
    k=min(eligible,key=lambda x:(eligible[x]["absolute_difference"],x)) if len(eligible)==2 else None
    return dict(selected_steps=k,development_timing={str(step):v for step,v in eligible.items()},
                selection_seed="first registered seed of each room")


def resource_summary(cmp):
    if not cmp["complete_coverage"]:
        return dict(complete_coverage=False)
    t=cmp["metrics"][TIME]
    p=cmp["metrics"][PEAK]
    return dict(complete_coverage=True,speedup=1/t["ratio"],peak_live_saving_fraction=1-p["ratio"],
                speedup_at_least_1_25=1/t["ratio"]>=1.25,live_saving_at_least_20_percent=p["ratio"]<=.8,
                one_sided_bounds_support_speed_target=t["upper_95"]<=.8,
                one_sided_bounds_support_memory_target=p["upper_95"]<=.8)


def gpu_analysis(plan, scored, draws=DRAWS):
    jobs,index,states=locked_gpu_index(plan,scored["rows"])
    groups={}
    for cohort,seeds in plan["seeds"].items():
        rooms=sorted({room_key(j) for j in jobs.values() if j["cohort"]==cohort and j["phase"]=="clean"})
        groups[cohort]=dict.fromkeys(rooms,seeds)
    require(len(groups["development"])==3 and len(groups["stress"])==2 and
            all(len(s)==3 and len(set(s))==3 for s in plan["seeds"].values()),"Unexpected exposed cohorts")
    office=next(k for k in groups["stress"] if k=="7scenes/office/seq-02")
    cohorts={**groups,"office":{office:groups["stress"][office]}}
    limits={ERRORS[0]:plan["evaluation"]["accuracy_ratio_limit"],ERRORS[1]:plan["evaluation"]["completeness_ratio_limit"]}
    speed_limit={TIME:plan["evaluation"]["time_ratio_exclusive_limit"]}
    require(plan["evaluation"]["bootstrap"]==dict(draws=DRAWS,seed=DRAW_SEED,upper_quantile=.95),"Bootstrap spec changed")
    def required(j):
        return ("native","supplied") if j["arm"] in ("Full10","Cache10","ZERO") else (
            ("native",) if j["arm"] in ("Full4","Full5") else ("supplied",))
    gaps=[]
    for j in jobs.values():
        for endpoint in required(j):
            if (room_key(j),label(j["arm"],endpoint),j["seed"]) not in index:
                gaps.append(dict(id=j["id"],readout=endpoint,recorded=states.get(j["id"],["missing"])))
    out=dict(jobs_registered=len(jobs),jobs_with_any_completed_output=sum("completed" in ss for ss in states.values()),
             missing_required_endpoints=gaps, candidates={},selected=None,bootstrap_seed=DRAW_SEED,draws=draws)
    ranks=[]
    for arm in CANDIDATES:
        candidate=label(arm,"supplied")
        match=time_matched(index,groups,candidate,draws)
        detail=dict(comparisons={},gates={},resource_targets={},time_match=match,group_bounds={})
        for cohort,rooms in cohorts.items():
            native=comparison(index,rooms,candidate,"Full10/native",ERRORS,draws=draws)
            supplied=comparison(index,rooms,candidate,"Full10/supplied",ERRORS,draws=draws)
            speed=comparison(index,rooms,candidate,"Full10/native",(TIME,),draws=draws)
            hardware=comparison(index,rooms,candidate,"Full10/native",RESOURCES,draws=draws)
            tables={"native_quality":native,"same_rig_quality":supplied,"native_time":speed,"native_resources":hardware}
            checks={"quality_vs_native":gates(native,limits),"quality_vs_same_rig":gates(supplied,limits)}
            if cohort!="office":
                checks["faster_than_native"]=gates(speed,speed_limit)
                tables["frozen_same_rig"]=comparison(index,rooms,candidate,"ZERO/supplied",ERRORS,
                                                     singleton=("ZERO/supplied",),draws=draws)
                tables["frozen_resources"]=comparison(index,rooms,candidate,"ZERO/supplied",RESOURCES,singleton=("ZERO/supplied",),draws=draws)
                if match["selected_steps"]:
                    ctrl=f"Full{match['selected_steps']}/native"
                    tables["time_matched_first_seeds"]=comparison(index,rooms,candidate,ctrl,ERRORS,
                                                                 first_only=True,draws=draws)
                    tables["time_matched_resources"]=comparison(index,rooms,candidate,ctrl,RESOURCES,first_only=True,draws=draws)
                if arm=="Fixed10":
                    tables["cached_same_rig"]=comparison(index,rooms,candidate,"Cache10/supplied",ERRORS,draws=draws)
                    tables["cached_resources"]=comparison(index,rooms,candidate,"Cache10/supplied",RESOURCES,draws=draws)
            detail["comparisons"][cohort]=tables
            detail["gates"][cohort]=checks
            detail["resource_targets"][cohort]=resource_summary(hardware)
            detail["group_bounds"][cohort]=dict(native=gates(native,limits,True),same_rig=gates(supplied,limits,True),
                                                faster=gates(speed,speed_limit,True))
        checks=[g["passed"] for checks in detail["gates"].values() for g in checks.values()]
        speed=detail["comparisons"]["development"]["native_time"]
        peak=comparison(index,groups["development"],candidate,"Full10/native",(PEAK,),draws=draws)
        primary=all(checks)
        rankable=primary and speed["complete_coverage"] and peak["complete_coverage"]
        detail.update(exposed_point_pass=primary,ranking_inputs_complete=rankable)
        if rankable:
            ranks.append((speed["metrics"][TIME]["equal_room_candidate"],peak["metrics"][PEAK]["equal_room_candidate"],
                          CANDIDATES.index(arm),candidate))
        out["candidates"][candidate]=detail
    # A missing required endpoint must stay visible and cannot earn release on partial coverage.
    # Mechanism data are descriptive; publishing a fresh enrollment also requires external qualification and source locks.
    out["selected"]=min(ranks)[-1] if ranks else None
    out["time_matched_baseline_available"]=bool(out["selected"] and out["candidates"][out["selected"]]["time_match"]["selected_steps"])
    out["mechanisms"]=mechanisms(index,groups,jobs,draws)
    return out


def mechanisms(index, groups, jobs, draws):
    result={}
    for group,rooms in groups.items():
        outputs={endpoint for room,endpoint,seed in index if room in rooms}
        comparisons=[
            ("Cache10/supplied","Cache10/native"),("Fixed10/supplied","Fixed10/native"),
            ("Fixed10/native","Cache10/native"),("Fixed10/supplied","Cache10/supplied"),
            ("Fixed10/shared_s0","Cache10/shared_s0")]
        for left,right in comparisons:
            if left in outputs or right in outputs:
                result[f"{group} {left} vs {right}"]=comparison(index,rooms,left,right,draws=draws)
    for room in sorted({room_key(j) for j in jobs.values() if j["phase"]=="mechanism"}):
        spec=next(j for j in jobs.values() if room_key(j)==room and j["phase"]=="mechanism")
        cases={room:[spec["seed"]]}
        for left,right in (("Fixed10/supplied","Fixed10FrozenScale/supplied"),
                           ("Fixed10FrozenScaleAux/supplied","Fixed10FrozenScale/supplied"),
                           ("Fixed10FrozenScaleAux/supplied","Cache10/supplied")):
            result[f"{room} {left} vs {right}"]=comparison(index,cases,left,right,draws=draws)
    return result


def archive_audit(plan):
    counts={}
    for (tag,(expected,expected_predictions)),entry in zip(PRIOR_GROUP_COUNTS.items(),plan["archive"]["sources"]):
        source=ROOT/entry["path"]
        require(digest(source)==entry["sha256"],"Changed historical score source: "+str(source))
        rows=read(source)["rows"]
        n=sum(r.get("status","completed")=="completed" for r in rows)
        require((len(rows),n)==(expected,expected_predictions) and entry["expected_slots"]==expected,
                "Historical counts differ: "+tag)
        counts[tag]=dict(registered=expected,original_predictions=n,source_sha256=entry["sha256"])
    require(len(counts)==len(plan["archive"]["sources"])==5,"Missing source register")
    return counts


def archived_factorial(packet, swaps):
    slots={r["id"]:r for r in packet["rows"]}
    tests=defaultdict(dict)
    for r in swaps["rows"]:
        depth=slots[r["depth_slot"]]
        camera=slots[r["camera_slot"]]
        require(all(depth[k]==camera[k]==r[k] for k in ("dataset","room","seed"))
                and all(depth[k]==camera[k] for k in ("frames","input_sha256","reference_sha256"))
                and depth["arm"]==r["depth_arm"] and camera["arm"]==r["camera_arm"],"Unmatched archived swap")
        key=(r["role"],r["dataset"],r["room"],r["seed"])
        case=tests[key]
        for slot in (depth,camera):
            case[slot["arm"],slot["arm"]]=slot["scores"]["rebuilt"]
        case[depth["arm"],camera["arm"]]=r["scores"].get("swap")
    groups=defaultdict(list)
    for (role,dataset,room,seed),cases in sorted(tests.items()):
        arm="Narrow" if role=="office" else "Cache10"
        fields=[("Full10","Full10"),(arm,"Full10"),("Full10",arm),(arm,arm)]
        require(set(fields)==set(cases),"Incomplete crossed geometry design")
        if not all(usable(cases[key],ERRORS) for key in fields):
            groups[role].append(dict(room=dataset+"/"+room,seed=seed,arm=arm,status="unobservable"))
            continue
        require(len({v["valid_points"] for v in cases.values()})==1,"Crossed geometry changed support")
        contrasts={}
        for m in ERRORS:
            base,depth,camera,both=(cases[key][m] for key in fields)
            contrasts[m]=dict(full=base,depth_only_shift=depth-base,camera_only_shift=camera-base,
                              interaction=both-depth-camera+base,both_shift=both-base)
        groups[role].append(dict(room=dataset+"/"+room,seed=seed,arm=arm,status="completed",contrasts_mm=contrasts))
    return dict(groups=dict(groups),selection=swaps["cache10_historical_room_adverse_ranking"],
                interpretation="Within-seed differences in surface errors after independently aligning each issued point map.")


def metric_text(table,metric):
    s=table["metrics"].get(metric)
    if s is None:
        return "—"
    return f"{s['percent_change']:+.2f}% ({100*(s['upper_95']-1):+.2f}%)"


def md_archive(report):
    lines=["# Archived five-view readouts","",
           "Each window contributes one seed-median error ratio. Changes compare the candidate with the named control against the same reference surface. Parentheses give the one-sided 95% upper bound. All rooms were previously exposed.","",
           f"The source registers contain {report['original_registered']} slots, {report['original_saved_runs']} previously delivered predictions, and {report['unique_windows']} unique five-view windows.","",
           "| Register | Registered | Originally completed | Qualified now |",
           "| --- | ---: | ---: | ---: |"]
    for registry,c in report["coverage"].items():
        lines.append(f"| {registry} | {c['registered']} | {c['original_predictions']} | {c['qualified']} |")
    if "verification" in report:
        warnings=report["verification"]["off_tolerance_slots"]
        lines.extend(["",f"The Office bridge passed. Independent replay covered {report['verification']['independent']} cases. "
                      f"The native/rebuilt tolerance check flagged {len(warnings)} archive slots. "
                      "Comparisons involving flagged slots require review." if warnings else
                      f"The Office bridge passed. Independent replay covered {report['verification']['independent']} cases. All archived native/rebuilt tolerance checks passed."])
    for group,d in report["groups"].items():
        lines.extend(["",f"## {group.replace('_',' ')}","",
            "| Candidate | Control | Rooms | Accuracy change (upper) | Completeness change (upper) | Both lower |",
            "| --- | --- | ---: | ---: | ---: | ---: |"])
        for name,t in d["comparisons"].items():
            if "_vs_" not in name:
                continue
            lines.append(f"| {t['candidate']} | {t['control']} | {t['complete']}/{t['registered_rooms']} | "
                         f"{metric_text(t,ERRORS[0])} | {metric_text(t,ERRORS[1])} | {t.get('wins_both',0)} |")
        lines.extend(["","| Window | Source arm | Native accuracy / completeness, mm | Supplied accuracy / completeness, mm |",
                      "| --- | --- | ---: | ---: |"])
        for room in d["rooms"]:
            for arm in ("ZERO","Full10","Cache10","Narrow"):
                key=arm+"_readout"
                if key not in d["comparisons"]:
                    continue
                v=d["comparisons"][key]["per_room"].get(room)
                if v:
                    a,c=(v[k] for k in ERRORS)
                    lines.append(f"| {room} | {arm} ({d['arm_sources'][arm]}) | {a['control']:.3f} / {c['control']:.3f} | "
                                 f"{a['candidate']:.3f} / {c['candidate']:.3f} |")
                else:
                    lines.append(f"| {room} | {arm} ({d['arm_sources'][arm]}) | Missing matched set | — |")
    if "cross_camera" in report:
        lines.extend(["","## Crossed archived cameras and depths","",
            "Median within-seed shifts in surface error, in millimetres, relative to the Full10-depth/Full10-camera reconstruction. The interaction is the combined shift minus the individual camera and depth shifts.","",
            "| Window | Alternative | Error | Depth only | Camera only | Interaction | Both |","| --- | --- | --- | ---: | ---: | ---: | ---: |"])
        for rows in report["cross_camera"]["groups"].values():
            complete=[r for r in rows if r["status"]=="completed"]
            if len(complete)!=3:
                continue
            for metric in ERRORS:
                cells=[median(r["contrasts_mm"][metric][k] for r in complete)
                       for k in ("depth_only_shift","camera_only_shift","interaction","both_shift")]
                lines.append(f"| {rows[0]['room']} | {rows[0]['arm']} | {metric} | "+" | ".join(f"{c:+.3f}" for c in cells)+" |")
    lines.extend(["","The machine-readable tables include signed within-arm changes, matched control comparisons, failures, wins and losses by metric, uncertainty, and leave-one-room-out estimates."])
    return "\n".join(lines)+"\n"


def md_gpu(report):
    sel=report["selected"] or "None"
    lines=["# Five-view local fixed-camera comparison","",
        f"The exposed selection rule chose **{sel}**. At least one completed output was recorded for "
        f"{report['jobs_with_any_completed_output']}/{report['jobs_registered']} clean or mechanism jobs.","",
        "Ratios give equal weight to each room after pairing the seed medians. Lower errors are better. Parentheses give the one-sided 95% upper bound on the error change.","",
        "| Cohort | Candidate | Control | Rooms | Accuracy change (upper) | Completeness change (upper) |",
        "| --- | --- | --- | ---: | ---: | ---: |"]
    for candidate,d in report["candidates"].items():
        for group,ts in d["comparisons"].items():
            for name,t in ts.items():
                if ERRORS[0] not in t["metrics"] and name not in ("native_quality","same_rig_quality"):
                    continue
                lines.append(f"| {group} | {candidate} | {t['control']} | {t['complete']}/{t['registered_rooms']} | "
                             f"{metric_text(t,ERRORS[0])} | {metric_text(t,ERRORS[1])} |")
    lines.extend(["","| Candidate | Window | Candidate accuracy / completeness, mm | Ordinary native, mm | Ordinary supplied, mm | Candidate / ordinary native time, s | Candidate / ordinary native peak live, MiB |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for candidate,d in report["candidates"].items():
        for name in ("development","stress"):
            tables=d["comparisons"][name]
            quality=tables["native_quality"]["per_room"]
            rig=tables["same_rig_quality"]["per_room"]
            res=tables["native_resources"]["per_room"]
            def display(row,key,fields,scale=1):
                if row is None:
                    return "—"
                return " / ".join(f"{row[f][key]/scale:.3f}" for f in fields)
            for room in sorted(set(quality)|set(rig)|set(res)):
                own=display(quality.get(room),"candidate",ERRORS)
                ref=display(quality.get(room),"control",ERRORS)
                common=display(rig.get(room),"control",ERRORS)
                rr=res.get(room)
                t=" / ".join(display(rr,k,[TIME]) for k in ("candidate","control"))
                peak=" / ".join(display(rr,k,[PEAK],2**20) for k in ("candidate","control"))
                lines.append(f"| {candidate} | {room} | {own} | {ref} | {common} | {t} | {peak} |")
    lines.extend(["","| Candidate | Cohort | Time speedup | Peak live saving | Exposed point gates |",
                  "| --- | --- | ---: | ---: | --- |"])
    for cand,d in report["candidates"].items():
        for name,res in d["resource_targets"].items():
            speed=f"{res['speedup']:.2f}×" if res["complete_coverage"] else "—"
            peak=f"{100*res['peak_live_saving_fraction']:.2f}%" if res["complete_coverage"] else "—"
            passed="pass" if all(x["passed"] for x in d["gates"][name].values()) else "did not pass"
            lines.append(f"| {cand} | {name} | {speed} | {peak} | {passed} |")
    lines.extend(["","See the machine-readable results for the two-by-two depth–camera contrasts, matched first-seed time control, absolute differences, recorded failures, confidence bounds and individual-room sensitivity."])
    return "\n".join(lines)+"\n"


def sealed_text(path, message):
    if path.exists():
        require(path.read_bytes()==message.encode(),"Changed sealed report: "+str(path))
    else:
        with path.open("xb") as stream:
            stream.write(message.encode())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("archive","gpu"))
    args=parser.parse_args()
    plan=read(MASTER)
    require(plan["study"]==STUDY,"Wrong study")
    if args.stage=="archive":
        inv=PUBLIC/"archive_inventory.json"
        path=PUBLIC/"archive_rows.json"
        inventory,packet=read(inv),read(path)
        require(inventory["study"]==packet["study"]==STUDY and
                inventory["registration_sha256"]==packet["registration_sha256"]==digest(MASTER)
                and packet["inventory_sha256"]==digest(inv),
                "Archive recovery or scores use a different registration")
        result=archive_analysis(inventory,packet)
        proof=PUBLIC/"archive_verification.json"
        bridge=PUBLIC/"archive_office_bridge.json"
        swap=PUBLIC/"archive_swaps.json"
        v,b=read(proof),read(bridge)
        require(v["rows_sha256"]==digest(path) and b["registration_sha256"]==digest(MASTER) and b["passed"],
                "Office bridge or independently verified archive differs")
        result.update(verification=dict(independent=len(v["independent"]),off_tolerance_slots=[r["id"] for r in v["off_tolerance"]],
                      verification_sha256=digest(proof),office_bridge_sha256=digest(bridge)),
                      cross_camera=archived_factorial(packet,read(swap)),swap_file_sha256=digest(swap))
        result.update(original_sources=archive_audit(plan),inventory_file_sha256=digest(inv))
        note=md_archive(result)
    else:
        path=PUBLIC/"gpu_rows.json"
        packet=read(path)
        require(packet["study"]==STUDY and packet["registration_sha256"]==digest(MASTER),"Wrong GPU score registration")
        required={j["id"] for j in plan["jobs"] if j["phase"] in ("clean","mechanism")}
        require(required.issubset(r["id"] for r in packet["rows"]) and
                not any(r.get("status") in ("pending","running") for r in packet["rows"] if r["id"] in required),
                "GPU snapshot is incomplete; wait for terminal case receipts before sealing the decision")
        result=gpu_analysis(plan,packet)
        note=md_gpu(result)
    result.update(study=STUDY,registration_sha256=digest(MASTER),score_file_sha256=digest(path),
                  draws=DRAWS,bootstrap_seed=DRAW_SEED,rental_compute_usd=0)
    seal(PUBLIC/(args.stage+"_analysis.json"),result)
    sealed_text(PUBLIC/(args.stage+"_analysis.md"),note)


if __name__=="__main__":
    main()
