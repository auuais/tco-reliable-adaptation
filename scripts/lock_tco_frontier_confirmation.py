"""Replay exposed eligibility and lock the deployed method and both fresh queues."""
import argparse
import hashlib
from pathlib import Path
import random
from statistics import mean, median
import subprocess

from report_tco_fixed_camera_cache import ERRORS, add, comparison, room_key
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
import tco_frontier_stage1_gpu as screen


POLICY = ROOT/"manifests/tco_frontier_confirmation_policy_v1.json"
DESIGN = ROOT/"manifests/tco_frontier_fresh_execution_v1.json"
ROSTER = ROOT/"manifests/tco_frontier_confirmed_nominee_jobs_v1.json"
PUBLIC = screen.PUBLIC/"confirmation"
NOMINEE = PUBLIC/"nominee.json"
PREP = Path("E:/ResearchData/TCO/preparation/tco_frontier_v1")
PRIVATE = ROOT/"reports/tco_frontier_v1/confirmation"
STUDY = "tco_frontier_v1"
SEEDS = (7,77,777)
METRICS = ERRORS+("scene_seconds","peak_allocated_bytes")
BASE = "scripts/run_tco_fixed_camera.py"
WORKERS = {"Full4":BASE,"Full5":BASE,"Full10":BASE,"ZERO":BASE,"Cache10":BASE,
           "Narrow":"scripts/run_tco_frontier_gpu_model.py",
           "PackedDirect10":"scripts/run_tco_frontier_projection_model.py",
           "PackedCamera10":"scripts/run_tco_frontier_projection_factorial.py",
           "Storage10":"scripts/run_tco_frontier_depth_storage_model.py",
           "PackedStorage10":"scripts/run_tco_frontier_depth_storage_model.py",
           "BalancedCache10":"scripts/run_tco_frontier_balanced_model.py",
           "BalancedFull10":"scripts/run_tco_frontier_balanced_model.py"}
STEPS = {arm:(0 if arm=="ZERO" else 4 if arm=="Full4" else 5 if arm=="Full5" else 10) for arm in WORKERS}
SCREENS = {
    "stage1":(screen.LEDGER,screen.PUBLIC/"stage1_gpu/gpu_rows.json",("Cache10","Narrow")),
    "projection":(ROOT/"manifests/tco_frontier_projection_v1.json",screen.PUBLIC/"projection/gpu_rows.json",("PackedDirect10",)),
    "camera":(ROOT/"manifests/tco_frontier_projection_factorial_v1.json",screen.PUBLIC/"projection_factorial/gpu_rows.json",("PackedCamera10",)),
    "storage":(ROOT/"manifests/tco_frontier_depth_storage_v1.json",screen.PUBLIC/"depth_storage/gpu_rows.json",("Storage10","PackedStorage10")),
    "balanced":(ROOT/"manifests/tco_frontier_balanced_jobs_v1.json",screen.PUBLIC/"balanced/gpu_rows.json",("BalancedCache10",))}
ARCHIVE = ROOT/"results/tco_fixed_camera_cache10_v1/gpu_rows.json"
COHORTS = {d:screen.PUBLIC/f"fresh_{d}_packets.json" for d in ("arkit","hypersim")}
AUDITS = {d:screen.PUBLIC/f"fresh_{d}_geometry_audit.json" for d in COHORTS}
PROJECTION_CONTROL_HELPER="scripts/tco_frontier_stage1_gpu.py"
PROJECTION_CONTROL_REV="c4dc5759b884b1be8fae306f467cd744892c4a5b"


def need(value, message):
    if not value:
        raise ValueError(message)


def relative(file):
    return file.relative_to(ROOT).as_posix()


def source_dependencies(source, signed):
    """Verify exact source-specific code before using any exposed scores."""
    records={}
    for path,want in signed.items():
        if source=="projection" and path==PROJECTION_CONTROL_HELPER:
            # Projection actually ran its original host-side registration helper from Git.
            # This exception names a single path in a single study. Its deployed worker
            # and the helpers for all other studies must match the working tree.
            from run_tco_frontier_projection_pinned import pinned_comparator
            _,historical_sha=pinned_comparator()
            spec=PROJECTION_CONTROL_REV+":"+path
            blob=subprocess.check_output(["git","rev-parse","--verify",spec],cwd=ROOT,text=True).strip()
            raw=subprocess.check_output(["git","cat-file","blob",blob],cwd=ROOT)
            need(historical_sha(ROOT/path)==want==hashlib.sha256(raw).hexdigest(),"Invalid historical projection helper pin: "+path)
            records[path]=dict(origin="git_blob",commit=PROJECTION_CONTROL_REV,blob=blob,sha256=want)
        else:
            need(sha(ROOT/path)==want,"Live exposed worker changed: "+source+"/"+path)
            records[path]=dict(origin="working_tree",sha256=want)
    return records


def live_dependencies(attested):
    flat={}
    for evidence in attested.values():
        for path,rec in evidence.items():
            if rec["origin"]=="working_tree":
                need(path not in flat or flat[path]==rec["sha256"],"Conflicting live hashes: "+path)
                flat[path]=rec["sha256"]
    return flat


def storage_closure(directory=None):
    directory=directory or screen.PUBLIC/"depth_storage"
    reg=SCREENS["storage"][0]
    arms=set(SCREENS["storage"][2])
    evidence={}
    for batch in ("pilot","extension","replication"):
        if not arms:
            break
        f=directory/(batch+"_decision.json")
        need(f.is_file(),"Native storage decision still pending for "+batch)
        decision=read(f)
        need(decision["batch"]==batch and decision["registration_sha256"]==sha(reg),"Incorrect native storage gate")
        need(set(decision["methods"])==set(SCREENS["storage"][2]),"Incomplete native storage gate")
        for arm,v in decision["methods"].items():
            need(v["entered_gate"]==(arm in arms) and (not v["advance"] or arm in arms),"Native storage gate chain changed")
        arms={arm for arm in arms if decision["methods"][arm]["advance"]}
        evidence[relative(f)]=sha(f)
    return evidence


def git_snapshot(path,expected,revision="HEAD"):
    commit=subprocess.check_output(["git","rev-parse","--verify",revision+"^{commit}"],cwd=ROOT,text=True).strip()
    blob=subprocess.check_output(["git","rev-parse","--verify",commit+":"+path],cwd=ROOT,text=True).strip()
    raw=subprocess.check_output(["git","cat-file","blob",blob],cwd=ROOT)
    need(hashlib.sha256(raw).hexdigest()==expected,"Committed released score snapshot differs: "+path)
    return dict(commit=commit,blob=blob,path=path,sha256=expected)


def score_snapshots(selection):
    result={}
    for source in selection["exposed_code_by_study"]:
        key=relative(SCREENS[source][1])
        result[source]=git_snapshot(key,selection["sources"][key])
    return result


def index_rows(plan, evidence, index):
    jobs = {j["id"]:j for j in plan["jobs"] if j["phase"]!="engineering" and j["batch"]!="timing"}
    rows = evidence["rows"]
    need({r["id"] for r in rows}==set(jobs),"Exposed source lost registered cases")
    for row in rows:
        job = jobs[row["id"]]
        need(all(row.get(k)==job[k] for k in ("arm","seed","dataset","room","steps","frames","input_sha256","reference_sha256")),
             "Incorrectly matched exposed case")
        if row["status"]=="completed" and row["readout"] in ("native","supplied"):
            need(row["completed_adam_updates"]==job["steps"] and len(row["view_permutations"])==job["steps"],
                 "Exposed step/order mismatch")
            add(index,row,row["readout"])
    return jobs


def point_vector(c):
    return [c["metrics"][m]["ratio"] for m in METRICS] if c["complete_coverage"] else None


def rank(vectors):
    """Smaller is better on all four components. The input is already quality eligible."""
    if not vectors:
        return [],None
    def dominates(a,b):
        return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
    front = sorted(name for name,v in vectors.items() if not any(dominates(w,v) for w in vectors.values()))
    practical = [k for k in front if vectors[k][3] <= .8] or front
    fastest = min(vectors[k][2] for k in practical)
    nearby = [k for k in practical if vectors[k][2]<=fastest*1.03]
    return front,min(nearby,key=lambda n:(max(vectors[n][:2]),vectors[n][3],vectors[n][2],n))


def summarize_candidates(index, registrations, room_seeds):
    eligible, methods = {}, {}
    for name in registrations:
        endpoint = name+"/supplied"
        family="BalancedFull10" if name=="BalancedCache10" else "Full10"
        groups={"all":room_seeds,"office":{r:s for r,s in room_seeds.items() if r=="7scenes/office/seq-02"}}
        for dataset in ("7scenes","eth3d"):
            groups[dataset]={r:s for r,s in room_seeds.items() if r.startswith(dataset+"/")}
        required = [family+"/supplied","Full10/supplied","Full10/native"]
        evidence = {}
        for group,spec in groups.items():
            evidence[group]={ref:comparison(index,spec,endpoint,ref,METRICS,draws=20) for ref in dict.fromkeys(required)}
        # The two arms should have used the same seeded permutations in the matched family.
        for room, seeds in room_seeds.items():
            for seed in seeds:
                a,b = [index.get((room,k,seed)) for k in (endpoint,family+"/supplied")]
                if a and b:
                    need(a["view_permutations"]==b["view_permutations"],"Ordinary/control source schedules differ")
        vec = point_vector(evidence["all"]["Full10/supplied"])
        complete = bool(vec) and all(v["complete_coverage"] for v in evidence["all"].values())
        good = complete and all(all(point_vector(x)[i]<=1.05 for i in (0,1)) for x in evidence["all"].values())
        if good and all(point_vector(evidence["all"][ref])[i]<1 for i in (2,3) for ref in (family+"/supplied","Full10/supplied")):
            eligible[endpoint] = vec
        # Only release the deterministic point values used to rank exposed candidates.
        def table(items):
            return {k:dict(complete=c["complete_coverage"],rooms=c["per_room"],missing=c["missing"],
                           ratio=point_vector(c)) for k,c in items.items()}
        methods[endpoint] = dict(screen=registrations[name],eligible=endpoint in eligible,
                                 office_point_pass=all(point_vector(c) is not None and max(point_vector(c)[:2])<=1.05
                                     for c in evidence["office"].values()),groups={k:table(v) for k,v in evidence.items()})
    frontier, best=rank(eligible)
    return methods,frontier,best


def timing(index,selected,report):
    rows=[r for r in report["rows"] if r["readout"]=="supplied" and r["status"]=="completed"
          and r["arm"] in ("Full4","Full5","Full10")]
    common=sorted({r[0] for r in index if r[1]==selected} & {room_key(r) for r in rows})
    need(len(common)==4,"Need four shared historical timing windows")
    values={}
    for step in (4,5,10):
        per_room={}
        for room in common:
            controls=[r for r in rows if room_key(r)==room and r["arm"]=="Full"+str(step)]
            hist_seed=min(r["seed"] for r in controls)
            control,=[r for r in controls if r["seed"]==hist_seed]
            candidate=[index[(room,selected,s)] for s in screen.SEEDS]
            need(all(r["input_sha256"]==control["input_sha256"] and r["frames"]==control["frames"] for r in candidate),
                 "Incompatible historical timing pair")
            per_room[room]=dict(candidate=[r["scene_seconds"] for r in candidate],historical_seconds=control["scene_seconds"],
                                earlier_seed=hist_seed,historical_allocation_retries=control["allocation_retries"],
                                candidate_allocation_retries=[r["allocation_retries"] for r in candidate])
        delta=abs(mean(median(x["candidate"]) for x in per_room.values())-mean(x["historical_seconds"] for x in per_room.values()))
        values[str(step)]=dict(delta_seconds=delta,rooms=per_room)
    best=min((4,5,10),key=lambda k:(values[str(k)]["delta_seconds"],k))
    return dict(selected_steps=best,per_step=values,archive_sha256=sha(ARCHIVE))


def exposed():
    need(read(POLICY)["seed_triplet"]==list(SEEDS)==read(DESIGN)["seed_triplet"],"Fresh seeding policy changed")
    index, registered, available, provenance, attestations = {}, {}, {}, {}, {}
    baseline = read(screen.LEDGER)
    room_seeds={room_key(j):list(screen.SEEDS) for j in baseline["jobs"]}
    need(len(room_seeds)==5,"Five exposed rooms required")
    for source,(plan_file,rows_file,arms) in SCREENS.items():
        plan=read(plan_file)
        if not rows_file.exists():
            available[source]="no released signed rows"
            continue
        rows=read(rows_file)
        need(rows["registration_sha256"]==sha(plan_file) and rows["rental_compute_usd"]==0,"Inconsistent source/scores")
        attestations[source]=source_dependencies(source,plan["pins"])
        index_rows(plan,rows,index)
        registered.update({a:source for a in arms})
        provenance.update({relative(plan_file):sha(plan_file),relative(rows_file):sha(rows_file)})
    methods,frontier,selected=summarize_candidates(index,registered,room_seeds)
    if {"PackedDirect10","PackedCamera10","PackedStorage10"} & set(registered):
        for tag in ("cpu_qualification","gpu_qualification"):
            f=screen.PUBLIC/"projection"/(tag+".json")
            need(read(f)["passed"],"Packed gradient-identity qualification missing")
            provenance[relative(f)]=sha(f)
    if "PackedCamera10" in registered:
        f=screen.PUBLIC/"projection_factorial/gpu_qualification.json"
        need(read(f)["passed"],"Checkpointed-camera signed-gradient qualification missing")
        provenance[relative(f)]=sha(f)
    if "Storage10" in registered:
        reg=SCREENS["storage"][0]
        for tag in ("cpu_qualification","gpu_qualification"):
            f=screen.PUBLIC/"depth_storage"/(tag+".json")
            q=read(f)
            need(q["passed"],"Native-source activation-storage qualification missing")
            if tag=="gpu_qualification":
                need(q["registration_sha256"]==sha(reg) and q["capture_sha256"]==read(reg)["capture_sha256"],
                     "Changed real-gradient replay or native-storage qualification")
            provenance[relative(f)]=sha(f)
    return dict(methods=methods,pareto=frontier,selected=selected,unreleased=available,
                time_control=timing(index,selected,read(ARCHIVE)) if selected else None,sources=provenance,
                exposed_code_by_study=attestations)


def make_jobs(cohorts,selected,timed):
    rng=random.Random(read(DESIGN)["job_order_seed"])
    arm,readout=selected.split("/")
    need(arm in WORKERS and readout=="supplied" and timed in (4,5,10),"Unsupported frozen endpoint")
    rows=[]
    for cohort, rooms in cohorts.items():
        need(len(rooms)==6 and all(len({r[k] for r in rooms})==6 for k in ("site_group","room","input_sha256","reference_sha256")),
             "Fresh physical identity or coverage mismatch")
        order=list(rooms)
        rng.shuffle(order)
        pool=list(dict.fromkeys(["Full10","Cache10",arm,"Full"+str(timed)]+(["BalancedFull10"] if arm=="BalancedCache10" else [])))
        rotations={}
        for seed in SEEDS:
            group=pool+(["ZERO"] if seed==SEEDS[0] else [])
            pattern=list(group)
            rng.shuffle(pattern)
            rotations[seed]=pattern
        for i,room in enumerate(order):
            seeds=list(SEEDS)
            rng.shuffle(seeds)
            for seed in seeds:
                pattern=rotations[seed]
                pos=i%len(pattern)
                for method in pattern[pos:]+pattern[:pos]:
                    rows.append(dict(room,id=f'confirm_{room["slug"]}_{seed}_{method}',cohort=cohort,batch="fresh",phase="fresh",
                                     profile="clean",arm=method,seed=seed,steps=STEPS[method]))
    need(len({j["id"] for j in rows})==len(rows),"Duplicate fresh job")
    return rows


def pins():
    paths=[POLICY,DESIGN,ARCHIVE,*COHORTS.values(),*AUDITS.values(),Path(__file__),ROOT/"scripts/run_tco_frontier_confirmation.py",
           ROOT/"scripts/report_tco_frontier_confirmation.py",ROOT/"scripts/score_tco_frontier_confirmation_independent.py",
           ROOT/"scripts/run_experiment.py",ROOT/"scripts/score_tco_fixed_camera.py",
           ROOT/"scripts/run_tco_fixed_camera_local.py",ROOT/"scripts/report_tco_fixed_camera_cache.py",
           ROOT/"scripts/replay_tco_final_ln.py",ROOT/"scripts/run_tco_final_ln_local.py",ROOT/"scripts/tco_two_track_hybrid.py",
           ROOT/"scripts/tco_frozen_prefix.py",ROOT/"scripts/tco_final_ln_protocol.py",ROOT/"scripts/tco_fixed_camera_policy.py",
           ROOT/"scripts/tco_frontier_source_schedule.py",ROOT/"scripts/run_tco_frontier_projection_pinned.py",
           ROOT/"scripts/tco_frontier_projection.py",ROOT/"scripts/tco_frontier_depth_vjp.py",ROOT/"scripts/tco_frontier_depth_storage.py",
           *[ROOT/p for p in set(WORKERS.values())]]
    return {relative(p):sha(p) for p in paths}


def nominate(persist):
    selection=exposed()
    if not persist:
        print("Provisional selection",selection["selected"],"unreleased",selection["unreleased"])
        return
    need(selection["selected"],"No full three-seed five-room candidate qualified")
    need("stage1" not in selection["unreleased"],"Complete original screening cohort before nominating")
    # The original registered arms, including both stage-1 alternatives, must have complete
    # results or explicit failure receipts. A pending pilot is not a finished comparison.
    for source,(_,f,_) in SCREENS.items():
        if source not in selection["unreleased"]:
            rows=read(f)["rows"]
            if source=="stage1":
                need(all(r["status"] not in ("pending","running") for r in rows),"Exposed screen unfinished")
    evidence={**pins(),**selection["sources"],**storage_closure()}
    # Snapshot files in a staged study can accumulate additional score rows. Freeze the
    # exact committed bytes considered today independently of subsequent file updates.
    selection["frozen_screen_scores"]=score_snapshots(selection)
    for frozen in selection["frozen_screen_scores"].values():
        del evidence[frozen["path"]]
    for path,h in live_dependencies(selection["exposed_code_by_study"]).items():
        need(path not in evidence or evidence[path]==h,"Live nomination and fresh-worker pins conflict: "+path)
        evidence[path]=h
    committed(*[ROOT/n for n in evidence])
    payload=dict(study=STUDY,selection=selection,pins=evidence,quality_limits=[1.05,1.05],rental_compute_usd=0)
    seal(NOMINEE,payload)
    rooms={k:read(v)["rooms"] for k,v in COHORTS.items()}
    ordinary=read(screen.LEDGER)
    seal(ROSTER,dict(study=STUDY,nominee_sha256=sha(NOMINEE),selected=selection["selected"],runtime=ordinary["runtime"],
         evaluation=ordinary["evaluation"],pins=evidence,seeds=list(SEEDS),rooms=rooms,
         time_control=selection["time_control"]["selected_steps"],jobs=make_jobs(rooms,selection["selected"],selection["time_control"]["selected_steps"])))
    print("Frozen",selection["selected"],"jobs",len(read(ROSTER)["jobs"]))


def locked():
    committed(ROSTER,NOMINEE)
    r,n=read(ROSTER),read(NOMINEE)
    need(r["nominee_sha256"]==sha(NOMINEE) and r["selected"]==n["selection"]["selected"] and r["pins"]==n["pins"],
         "Frozen nominee and roster differ")
    for file,h in r["pins"].items():
        need(sha(ROOT/file)==h,"Pinned dependency changed: "+file)
    for source,old in n["selection"]["exposed_code_by_study"].items():
        planfile=SCREENS[source][0]
        need(sha(planfile)==r["pins"][relative(planfile)] and source_dependencies(source,read(planfile)["pins"])==old,
             "Exposed code evidence changed for "+source)
    need(set(n["selection"]["frozen_screen_scores"])==set(n["selection"]["exposed_code_by_study"]),"Missing frozen exposure cohort")
    for source,snapshot in n["selection"]["frozen_screen_scores"].items():
        path=relative(SCREENS[source][1])
        h=n["selection"]["sources"][path]
        need(snapshot==git_snapshot(path,h,snapshot["commit"]),"Frozen exposed score origin differs: "+source)
    rooms={k:read(v)["rooms"] for k,v in COHORTS.items()}
    need(r["rooms"]==rooms and r["jobs"]==make_jobs(rooms,r["selected"],r["time_control"]),"Fresh job list changed")
    return r


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("preview","nominate","verify"))
    opt=p.parse_args()
    if opt.action=="verify":
        print("Verified jobs",len(locked()["jobs"]))
    else:
        nominate(opt.action=="nominate")
