"""Run the registered TCO archive study on local CPUs. All evidence is restartable by case."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean,median
import subprocess
import sys
import time
import uuid

import numpy as np
from run_profiled_d0_local import DOCKER
from run_profiled_d1_local import host_lock
from run_tco_final_ln_local import mount
from tco_final_ln_protocol import IMAGE,ROOT,read,seal,sha
from tco_fixed_camera_archive_worker import packet_signature,check


STUDY="tco_fixed_camera_cache10_v1"
MANIFEST=ROOT/"manifests"/(STUDY+".json")
PUB=ROOT/"results"/STUDY
RAW=ROOT/"reports"/STUDY/"archive"
PACK=RAW/"packets"
SRC=RAW/"sources"
MIRROR=Path("E:/ResearchData/TCO/research_results")/STUDY/"archive"
OLD=Path("E:/ResearchData/TCO/research_results/tco_one_percent_v1/snapshots/study-v1")
RECENT=Path("E:/ResearchData/TCO/research_results/tco_two_track_v1")
WORKER=ROOT/"scripts/tco_fixed_camera_archive_worker.py"
NAMES=("historical_development","historical_transfer","recent_development","recent_alternative","recent_stress")


def utc():
    return datetime.now(timezone.utc).isoformat()


def copy_verified(src,dest,digest,hardlink=False):
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        if hardlink and src.drive==dest.drive:
            try:
                os.link(src,dest)
            except OSError:
                pass
        if not dest.exists():
            tmp=dest.with_suffix(dest.suffix+".partial")
            shutil.copyfile(src,tmp)
            check(sha(tmp)==digest,"Copy failed: "+str(src))
            tmp.replace(dest)
    check(sha(dest)==digest,"Changed file: "+str(dest))


def docker(stage,tag,plan,bindings,workers=4):
    name="tco-fixed-camera-"+stage+"-"+tag[:20]+"-"+uuid.uuid4().hex[:7]
    batch=RAW/"jobs"/name
    batch.mkdir(parents=True)
    args=DOCKER+["run","--rm","--name",name,"--pull","never","--network","none","--cpus",str(min(10,workers*2)),
                 "--shm-size","8g","-e","CUDA_VISIBLE_DEVICES=","-e","OMP_NUM_THREADS=2","-e","MKL_NUM_THREADS=2",
                 "-e","OPENBLAS_NUM_THREADS=2","-e","HF_HUB_OFFLINE=1","-e","PYTHONDONTWRITEBYTECODE=1","-w","/workspace"]
    for d in ("scripts","third_party/TCO","configs"):
        args+=mount(ROOT/d,"/workspace/"+d)
    args+=mount(plan,"/plan.json")+bindings+[IMAGE,"python","-B","-u","scripts/"+WORKER.name,stage,"--workers",str(workers)]
    start=utc()
    rc=None
    print(start,stage,tag,name,flush=True)
    try:
        with (batch/"stdout.log").open("xb") as f:
            rc=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,timeout=43200).returncode
    finally:
        subprocess.run(DOCKER+["rm","-f",name],capture_output=True,timeout=45)
        seal(batch/"terminal.json",dict(stage=stage,tag=tag,started=start,ended=utc(),exit_code=rc,image=IMAGE,
             worker_sha256=sha(WORKER),plan_sha256=sha(plan),rental_compute_usd=0))
    if rc:
        print((batch/"stdout.log").read_text(encoding="utf8",errors="replace")[-2800:])
        raise SystemExit(rc)


def evidence_sources():
    reg=read(MANIFEST)
    committed=subprocess.check_output(["git","show","HEAD:manifests/"+MANIFEST.name],cwd=ROOT)
    check(json.loads(committed)==reg and reg["rental_compute_usd"]==0,"Uncommitted registration")
    check(sha(ROOT/"scripts/run_experiment.py")==reg["pins"]["scripts/run_experiment.py"],"Scorer changed")
    sources=reg["archive"]["sources"]
    check(len(sources)==len(NAMES),"Unexpected archive registers")
    records=[]
    for name,s in zip(NAMES,sources):
        f=ROOT/s["path"]
        check(sha(f)==s["sha256"],"Signed source changed: "+name)
        data=read(f)["rows"]
        check(len(data)==s["expected_slots"],"Incorrect source coverage")
        records.extend((name,s,r) for r in data)
    return records


def prepare(records):
    prior={}
    for entry in read(MANIFEST)["input_sources"].values():
        check(sha(ROOT/entry["path"])==entry["sha256"],"Changed input roster")
        prior.update({r["room"]:r for r in read(ROOT/entry["path"])["rooms"]})
    rooms={}
    for name,src,r in records:
        if not name.startswith("historical"):
            continue
        room=r["scene"]
        p=dict(room=room,slug=room.replace("/","__"),dataset=r["dataset"],frames=r["frames"],
               input_sha256=r["input_sha256"],reference_sha256=r["reference_sha256"])
        check(rooms.setdefault(room,p)==p,"Multiple packet signatures for "+room)
    check(len(rooms)==15,"Expected 15 original windows")
    prepared=Path("E:/ResearchData/TCO/preparation/tco_two_track_v1")
    for room,p in prior.items():
        for role,key in (("model","input_file_sha256"),("reference","reference_file_sha256")):
            file=prepared/role/(p["slug"]+".npz")
            copy_verified(file,PACK/role/file.name,p[key])
    plan=RAW/"room_plan.json"
    seal(plan,dict(rooms=list(rooms.values()),registration_sha256=sha(MANIFEST)))
    if not (PACK/"packets.json").exists():
        args=mount(PACK,"/restored",True)+mount(Path("E:/ResearchData/TCO/data"),"/data/data")
        args+=mount(ROOT/"environment","/workspace/environment")
        docker("restore","historical",plan,args,2)
    rooms=read(PACK/"packets.json")["rooms"]
    for p in rooms:
        for role,key in (("model","model_file_sha256"),("reference","reference_file_sha256")):
            rel=Path(role)/(p["slug"]+".npz")
            copy_verified(PACK/rel,MIRROR/"packets"/rel,p[key])
    return {p["room"]:p for p in rooms}


def normalize(arm,n):
    if arm=="four":
        return "Full"+str(n)
    if arm=="cached12":
        return "Cache"+str(n)
    return "ZERO" if arm=="zero" else arm


def inventory(records,rooms):
    of=OLD/"manifest.json"
    recent_snap=RECENT/"snapshots/final.json"
    check(sha(of)==read(ROOT/"results/tco_one_percent_v1/archive_receipt.json")["manifest_sha256"] and
          sha(recent_snap)==read(ROOT/"results/tco_two_track_v1/archive_final.json")["manifest_sha256"] and
          sha(recent_snap)==sha(ROOT/"reports/tco_two_track_v1/archives/final.json"),"Prior archive index mismatch")
    oldidx={r["file"]:r["sha256"] for r in read(of)["selection"]["files"]}
    newidx=read(recent_snap)["files"]
    SRC.mkdir(parents=True,exist_ok=True)
    def one(spec):
        name,src,r=spec
        old=name.startswith("historical")
        room=r["scene"] if old else r["room"]
        p=rooms[room]
        check(r["dataset"]==p["dataset"] and r["input_sha256"]==p["input_sha256"] and r["reference_sha256"]==p["reference_sha256"],
              "Unmatched original packet "+r["id"])
        status=r.get("status","completed")
        item=dict(id=name+":"+r["id"],source_id=r["id"],registry=name,cohort=src["cohort"],room=room,slug=p["slug"],
                  dataset=p["dataset"],frames=p["frames"],seed=r["seed"],steps=r["steps"],arm=normalize(r["arm"],r["steps"]),
                  source_arm=r["arm"],input_sha256=p["input_sha256"],reference_sha256=p["reference_sha256"],
                  status=status,reason=None if status=="completed" else status,valid_points=p["valid_points"],emitted_points=p["emitted_points"],
                  raster=p["raster"])
        if status!="completed":
            return item
        if old:
            rel=Path("reports/tco_one_percent_v1/cases")/r["id"]/r["attempt"]
            local=ROOT/rel
            backup=OLD/"data"/rel
            hashes={n:oldidx[(rel/n).as_posix()] for n in ("prediction.npz","complete.json","metrics.json")}
            baseline=dict(accuracy_mm=1000*r["metrics"]["accuracy_mean_m"],completeness_mm=1000*r["metrics"]["completeness_mean_m"])
            check(r["frames"]==p["frames"] and r["metrics"]["valid_points"]==p["valid_points"] and
                  r["metrics"]["protocol"]=="upstream_Umeyama_then_rigid_ICP_0.1m_then_nearest_neighbor","Native source metadata")
        else:
            rel=Path("evidence/cases")/r["id"]/f"attempt{len(r['attempts']):02d}"/"model"
            local=ROOT/"reports/tco_two_track_v1/cases"/r["id"]/rel.parts[-2]/"model"
            backup=RECENT/rel
            hashes={n:newidx[(rel/n).as_posix()]["sha256"] for n in ("prediction.npz","complete.json")}
            check(hashes["prediction.npz"]==r["predictions_sha256"] and hashes["complete.json"]==r["model_receipt_sha256"]
                  and r["valid_points"]==p["valid_points"],"Wrong recent native source")
            baseline={m:r[m] for m in ("accuracy_mm","completeness_mm")}
        paths={}
        for n,h in hashes.items():
            primary,mirror=local/n,backup/n
            check(mirror.is_file() and sha(mirror)==h,"Changed verified mirror: "+str(mirror))
            paths[n]=primary if primary.is_file() and sha(primary)==h else mirror
        complete=read(paths["complete.json"])
        file=paths["prediction.npz"]
        item.update(prior_native=baseline,source_file_sha256=hashes["prediction.npz"],source_receipt_sha256=hashes["complete.json"],
                    source_array_sha256=complete["output_sha256"])
        if old:
            check(complete["output_sha256"]==r["output_sha256"] and complete["metrics"]==r["metrics"]==read(paths["metrics.json"]),
                  "Wrong historical source receipt")
        else:
            check(complete["frames"]==p["frames"] and complete["completed_adam_updates"]==r["steps"],"Wrong recent source receipt")
        # Each complete source is checked independently, including duplicate zero predictions.
        with np.load(file,allow_pickle=False) as z:
            arrays={k:z[k] for k in z.files}
        required={"canonical","depth","extrinsics","intrinsics","depth_conf"}
        check(set(arrays)==(required|({"pipeline"} if old else set())) and
              packet_signature(arrays)==item["source_array_sha256"],"Archived tensor contents differ: "+str(file))
        h,w=p["raster"]
        check(arrays["canonical"].shape==(5,h,w,3) and arrays["depth"].shape==(1,5,h,w,1)
              and arrays["extrinsics"].shape==(1,5,4,4) and arrays["intrinsics"].shape==(1,5,3,3)
              and all(arrays[k].dtype==np.float32 for k in required),"Archived shape or precision differs")
        geom=packet_signature({k:arrays[k] for k in ("canonical","depth","extrinsics","intrinsics")})
        item["prediction_group"]=hashlib.sha256((p["input_sha256"]+geom).encode()).hexdigest()
        item["geometry_sha256"]=geom
        # Defer hardlink creation to the single coordinator to avoid race on identical content.
        item["_file"]=str(file)
        return item
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,records))
    representatives={}
    for r in rows:
        if r["status"]!="completed":
            continue
        src=Path(r.pop("_file"))
        dest=SRC/(r["source_file_sha256"]+".npz")
        if not dest.exists():
            copy_verified(src,dest,r["source_file_sha256"],hardlink=True)
        r["representative"]=representatives.setdefault(r["prediction_group"],r["id"])
    receipt=dict(study=STUDY,registration_sha256=sha(MANIFEST),rows=rows,registered=len(rows),qualified=sum(
        r["status"]=="completed" for r in rows),distinct_predictions=len(representatives),rooms=list(rooms.values()),rental_compute_usd=0)
    seal(PUB/"archive_inventory.json",receipt)
    print("Inventory",receipt["registered"],receipt["qualified"],receipt["distinct_predictions"],flush=True)
    return receipt


def plan_files(tag,selected):
    plans=RAW/"plans"
    proj=plans/(tag+"_generate.json")
    score=plans/(tag+"_score.json")
    fields=("group","slug","input_sha256","model_file_sha256","source")
    seal(proj,dict(jobs=[{k:v for k,v in j.items() if k in fields or k=="cameras"} for j in selected]))
    fields=("group","slug","input_sha256","reference_sha256","model_file_sha256","reference_file_sha256","valid_points","seed")
    seal(score,dict(jobs=[{k:j[k] for k in fields} for j in selected]))
    return proj,score


def run_batch(tag,jobs,kind="primary",workers=4):
    points=RAW/kind/"points"
    scores=RAW/kind/"scores"
    control=RAW/"control"
    for path in (points,scores,control):
        path.mkdir(parents=True,exist_ok=True)
    if (RAW/"PAUSE").exists() or (control/"PAUSE").exists():
        raise SystemExit(75)
    proj,ev=plan_files(tag,jobs)
    bindings=mount(control,"/control")+mount(PACK/"model","/model")
    if not all((points/j["group"]/"prediction.json").is_file() for j in jobs):
        docker("generate",tag,proj,bindings+mount(SRC,"/sources")+mount(points,"/points",True),workers)
    if not all((scores/(j["group"]+".json")).is_file() for j in jobs):
        docker("score",tag,ev,bindings+mount(points,"/points")+mount(PACK/"reference","/reference")+
               mount(scores,"/scores",True),workers)


def jobs_from_inventory(inv):
    rooms={p["room"]:p for p in inv["rooms"]}
    groups={}
    for r in inv["rows"]:
        if r["status"]!="completed" or r["prediction_group"] in groups:
            continue
        p=rooms[r["room"]]
        groups[r["prediction_group"]]=dict(group=r["prediction_group"],slug=p["slug"],room=p["room"],seed=r["seed"],
            input_sha256=p["input_sha256"],reference_sha256=p["reference_sha256"],model_file_sha256=p["model_file_sha256"],
            reference_file_sha256=p["reference_file_sha256"],valid_points=p["valid_points"],
            source=dict(file_sha256=r["source_file_sha256"],array_sha256=r["source_array_sha256"]))
    return groups


def select_audit(inv):
    candidates={}
    for r in inv["rows"]:
        if r["status"]=="completed" and r["arm"] in ("ZERO","Full10","Cache10","Narrow"):
            candidates.setdefault((r["registry"],r["dataset"],r["arm"]),[]).append(r)
    return [min(rs,key=lambda r:(r["room"],r["seed"],r["source_id"])) for _,rs in sorted(candidates.items())]


def case_scores(r,kind="primary"):
    group=r["prediction_group"]
    path=RAW/kind/"points"/group/"prediction.json"
    pred=read(path)
    s=read(RAW/kind/"scores"/(group+".json"))
    check(pred["group"]==s["group"]==group and sha(path)==s["prediction_receipt_sha256"]
          and pred["input_sha256"]==r["input_sha256"] and set(pred["scores_input_hashes"])==set(s["scores"]),
          "Changed score/prediction provenance")
    for key,m in s["scores"].items():
        check(m["point_sha256"]==pred["scores_input_hashes"][key] and
              m["valid_points"]==r["valid_points"] and m["emitted_points"]==r["emitted_points"],"Changed score support")
    scores=dict(s["scores"])
    if "self" in scores:
        scores["rebuilt"]=scores["self"]
    return pred,scores


def office_bridge(inv,selected):
    expected={"ZERO":(77.41404150918592,53.1811098298731,38.44602983939764,34.119490475286284),
              "Full10":(28.119767877609934,34.21863764272577,27.168929055351644,27.09763997158122),
              "Narrow":(34.20088735889157,41.03270200933287,24.926178694580308,25.382330330728536)}
    base=ROOT/"reports/tco_office_exploratory_readout"
    check(sha(base/"summary.json")=="2bdff984cad714b5a7e7f3439644c0d36500ed1d1c2c832ccc58dda2632312f1"
          and sha(base/"zero_summary.json")=="54c25c1c4dbd16e987f64a4d47b7f45038df160b0d15bd12f5ed6f1332819611",
          "Existing Office comparison changed")
    groups={}
    rows=[]
    for r in selected:
        pred,sc=case_scores(r)
        prior=r["prior_native"]
        delta={key:max(abs(sc[key][m]-prior[m]) for m in prior) for key in ("native","rebuilt")}
        check(delta["native"]<=.0001 and delta["rebuilt"]<=.05 and pred["self_max_abs_coordinates"]<.0001
              and r["valid_points"]==736931,"Office native bridge failed: "+r["id"])
        groups.setdefault(r["arm"],[]).append(sc)
        rows.append(dict(id=r["id"],group=r["prediction_group"],seed=r["seed"],scores=sc,native_bridge=delta,
                         self_max_abs_coordinates=pred["self_max_abs_coordinates"]))
    medians={}
    for arm,rs in groups.items():
        medians[arm]=[median(x[readout][m] for x in rs) for readout in ("native","supplied")
                      for m in ("accuracy_mm","completeness_mm")]
        check(max(abs(a-b) for a,b in zip(medians[arm],expected[arm]))<=.0001,"Office supplied median differs")
    seal(PUB/"archive_office_bridge.json",dict(study=STUDY,registration_sha256=sha(MANIFEST),rows=rows,
         medians_native_accuracy_completeness_then_supplied_mm=medians,passed=True,rental_compute_usd=0))
    print("Office bridge confirmed",medians,flush=True)


def release(inv,selection):
    rows=[]
    verified=[]
    for orig in inv["rows"]:
        r=dict(orig)
        r["scores"]={}
        if r["status"]=="completed":
            pred,scores=case_scores(r)
            r["scores"]=scores
            r["scale_fit"]=pred["gauge"]
            r["self_max_abs_coordinates"]=pred["self_max_abs_coordinates"]
            r["native_score_deltas_mm"]={k:{m:scores[k][m]-r["prior_native"][m] for m in r["prior_native"]}
                                         for k in ("native","rebuilt")}
            if pred["unobservable"]:
                r.update(status="unobservable",reason="Insufficient positive finite centre baselines")
        rows.append(r)
    for r in selection:
        p,orig=case_scores(r)
        q,new=case_scores(r,"independent")
        check(p==q and orig.keys()==new.keys(),"Independent CPU reconstruction differs")
        deviations={k:{m:abs(v[m]-new[k][m]) for m in ("accuracy_mm","completeness_mm")} for k,v in orig.items() if k!="self"}
        check(all(x<=.0001 for m in deviations.values() for x in m.values()),"Independent CPU scoring differs")
        verified.append(dict(id=r["id"],group=r["prediction_group"],dataset=r["dataset"],registry=r["registry"],
                             arm=r["arm"],max_abs_mm=deviations))
    warnings=[]
    for r in rows:
        if not r["scores"]:
            continue
        ds=r["native_score_deltas_mm"]
        if max(map(abs,ds["native"].values()))>.0001 or max(map(abs,ds["rebuilt"].values()))>.05 or r["self_max_abs_coordinates"]>=.0001:
            warnings.append(dict(id=r["id"],original_deltas_mm=ds,self_max_abs_coordinates=r["self_max_abs_coordinates"]))
    seal(PUB/"archive_rows.json",dict(study=STUDY,registration_sha256=sha(MANIFEST),inventory_sha256=sha(PUB/"archive_inventory.json"),
         rows=rows,registered=len(rows),qualified_sources=inv["qualified"],distinct_predictions=inv["distinct_predictions"],
         completed_supplied=sum("supplied" in r["scores"] for r in rows),scorer_sha256=sha(ROOT/"scripts/run_experiment.py"),
         rental_compute_usd=0))
    seal(PUB/"archive_verification.json",dict(study=STUDY,registration_sha256=sha(MANIFEST),
         rows_sha256=sha(PUB/"archive_rows.json"),independent=verified,
         rule="First completed room, seed and source ID per registry, dataset and primary arm. Every saved readout regenerated and rescored.",
         off_tolerance=warnings,rental_compute_usd=0))
    return rows


def swaps(rows,groups,workers):
    pairs={}
    for r in rows:
        if r["registry"] in ("historical_development","historical_transfer") and r["arm"] in ("Cache10","Full10") and "supplied" in r["scores"]:
            pairs.setdefault((r["dataset"],r["room"]),{}).setdefault(r["seed"],{})[r["arm"]]=r
    ranking=[]
    for (dataset,room),samples in pairs.items():
        if len(samples)!=3 or not all(set(s)=={"Cache10","Full10"} for s in samples.values()):
            continue
        delta=mean(s["Cache10"]["scores"]["supplied"]["accuracy_mm"]/s["Cache10"]["scores"]["native"]["accuracy_mm"]-1
                   for s in samples.values())
        ranking.append((-delta,dataset,room,samples))
    ranking.sort(key=lambda rec:rec[:3])
    office={}
    for r in rows:
        if r["registry"]=="recent_stress" and r["room"]=="office/seq-02" and r["arm"] in ("Full10","Narrow"):
            office.setdefault(r["seed"],{})[r["arm"]]=r
    entrants=[("office",office)]
    if ranking and ranking[0][0]<0:
        entrants.append(("largest_adverse",ranking[0][3]))
    jobs,where=[],{}
    for role,sd in entrants:
        for seed,ss in sorted(sd.items()):
            check(len(ss)==2,"Incomplete swap group")
            for depth,cam in (tuple(ss.values()),tuple(reversed(ss.values()))):
                g,c=depth["prediction_group"],cam["prediction_group"]
                key=hashlib.sha256(("swap/"+g+"/"+c).encode()).hexdigest()
                j=dict(groups[g],group=key,cameras=groups[c]["source"])
                jobs.append(j)
                where[key]=(role,depth,cam)
    run_batch("cross",jobs,"cross",workers)
    outputs=[]
    for j in jobs:
        role,r,c=where[j["group"]]
        pred,sc=case_scores(dict(r,prediction_group=j["group"]),"cross")
        outputs.append(dict(role=role,dataset=r["dataset"],room=r["room"],seed=r["seed"],depth_slot=r["id"],camera_slot=c["id"],
                            depth_arm=r["arm"],camera_arm=c["arm"],scores=sc,gauge=pred["gauge"],camera_gauge=pred["camera_gauge"]))
    seal(PUB/"archive_swaps.json",dict(rows=outputs,cache10_historical_room_adverse_ranking=[
         dict(dataset=d,room=r,mean_seed_accuracy_change_percent=-100*x) for x,d,r,_ in ranking],rental_compute_usd=0))


def mirror():
    # Previously signed source arrays already exist in two historical copies. Mirror new products, packets and provenance.
    files={}
    for src in sorted(RAW.rglob("*")):
        if not src.is_file() or src.relative_to(RAW).parts[0] in ("sources","control") or src.name in ("PAUSE","archive_mirror.json"):
            continue
        rel=src.relative_to(RAW)
        h=sha(src)
        copy_verified(src,MIRROR/rel,h)
        files[rel.as_posix()]=dict(sha256=h,bytes=src.stat().st_size)
    manifest=RAW/"archive_mirror.json"
    seal(manifest,dict(files=files,study=STUDY))
    copy_verified(manifest,MIRROR/manifest.name,sha(manifest))
    seal(PUB/"archive_mirror.json",dict(files=len(files),bytes=sum(v["bytes"] for v in files.values()),
         manifest_sha256=sha(manifest),two_volumes=True,rental_compute_usd=0))


def run(workers):
    records=evidence_sources()
    rooms=prepare(records)
    inv=(read(PUB/"archive_inventory.json") if (PUB/"archive_inventory.json").exists() else inventory(records,rooms))
    check(inv["registration_sha256"]==sha(MANIFEST),"Registration mismatch")
    groups=jobs_from_inventory(inv)
    independent=select_audit(inv)
    audit=RAW/"independent_selection.json"
    seal(audit,dict(slot_ids=[r["id"] for r in independent],registration_sha256=sha(MANIFEST)))
    office=[r for r in inv["rows"] if r["room"]=="office/seq-02" and r["status"]=="completed" and
            ((r["registry"]=="recent_stress" and r["arm"] in ("Narrow","Full10")) or
             (r["registry"]=="historical_transfer" and r["arm"]=="ZERO"))]
    unique=lambda rows:list({r["prediction_group"]:groups[r["prediction_group"]] for r in rows}.values())
    run_batch("office",unique(office),workers=workers)
    office_bridge(inv,office)
    run_batch("primary",list(groups.values()),workers=workers)
    run_batch("independent",unique(independent),"independent",workers)
    rows=release(inv,independent)
    swaps(rows,groups,workers)
    mirror()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("inventory","run","mirror"))
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    check(1<=args.workers<=5,"Invalid CPU worker count")
    with host_lock():
        if args.stage=="run":
            run(args.workers)
        elif args.stage=="inventory":
            raw=evidence_sources()
            inventory(raw,prepare(raw))
        else:
            mirror()
