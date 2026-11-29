"""Score registered forty-update timeout returns and optional Fire/117 in their own cloud cohort."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4

import score_tco_frontier_3090_office as office
from replay_tco_frontier_courtyard_forty_scale import ratio
from run_tco_frontier_portability import ALLOCATOR, KERNEL, WEIGHTS, WRAPPERS
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, IMAGE, read, seal, sha


FORTY = ROOT/"manifests/tco_frontier_40step_jobs.json"
POLICY = ROOT/"manifests/tco_frontier_40step_deadline_amendment_v1.json"
FIRE = "g_fire__seq-03_117_Full10"
PUBLIC = office.PUBLIC/"registered_timeout_cases"
ENDS = {"native":"canonical_native","final":"canonical_supplied","starting":"canonical_shared_s0"}
PAIRS = ("Full40","PackedStorage40")
require = office.require


def check_trigger(record, job, registry_sha, seconds, amendment_sha):
    ident=job["id"]
    forty=job["steps"]==40 and job["arm"] in PAIRS
    fire=ident==FIRE and job["arm"]=="Full10" and job["steps"]==10
    require((forty or fire) and record["job"]==job and record["original_registry_sha256"]==registry_sha,
            "Cloud case differs from the registered source, arm or training budget")
    attempts=record["original_timeout_attempts"]
    require(len(attempts)==(1 if forty else 2) and all(a["attempt"]==n and a["deadline_seconds"]==seconds
                and all(re.fullmatch("[0-9a-f]{64}",a[k]) for k in ("start_sha256","terminal_sha256"))
                for n,a in enumerate(attempts,1)),"Local timeout receipts or original watchdog changed")
    if forty:
        require(record["deadline_amendment_sha256"]==amendment_sha and record["effective_watchdog_seconds"]==seconds,
                "Missing or changed 40-update deadline amendment")


def sources(session):
    from prepare_tco_frontier_3090_timeout import timeout_case
    matches=[(p,read(p)) for p in office.PRIVATE.glob("*/transfer.json")]
    rows=[(p,t) for p,t in matches if t["archive_sha256"]==session["transfer_sha256"]]
    require(len(rows)==1,"No unique local model-only transport")
    path,t=rows[0]
    require(t["cases"]==session["requested_case_ids"] and len(set(t["cases"]))==len(t["cases"])
            and t["exact_model_sha256"]==WEIGHTS and t["renderer"]==KERNEL,"Wrong model archive roster or dependencies")
    archive=path.parent/"model_only.tar.gz"
    require(sha(archive)==t["archive_sha256"],"Model transport archive changed")
    with tarfile.open(archive) as tar:
        blobs={k:tar.extractfile(k+".json").read() for k in ("cases","files")}
    require(all(hashlib.sha256(v).hexdigest()==t[k+"_sha256"] for k,v in blobs.items()),"Transport design changed")
    reg=json.loads(blobs["cases"])
    expected={j["id"]:j for ledger in (office.LEDGER,FORTY) for j in read(ledger)["jobs"]}
    order=[r["job"]["id"] for r in reg["cases"]]
    require(order==t["cases"] and reg["primary_cap_mib"]==20480 and reg["cloud_gpu"]==office.DEVICE,
            "Transport configuration differs from returned roster")
    selected={}
    caps=read(POLICY)["local_jobs"]
    for rec in reg["cases"]:
        i=rec["job"]["id"]
        if i in office.IDS:
            continue
        job=expected[i]
        is40=job["steps"]==40
        check_trigger(rec,job,sha(FORTY if is40 else office.LEDGER),caps[i] if is40 else 1200,sha(POLICY))
        # Reopen the original on-disk 3080 start/terminal receipts. No prediction or reference is read.
        require(timeout_case(i)==rec,"Returned model request cannot replay its original sealed local timeout")
        selected[i]=rec
    require(bool(selected),"This session has no registered forty-update timeout or optional Fire/117")
    return t,sha(path),selected


def validate_model(model,job,transfer):
    steps=job["steps"]
    runtime=model["runtime"]
    require(all(model.get(k)==v for k,v in job.items()) and runtime["gpu"]==office.DEVICE
            and model["hardware_namespace"]==office.NAMESPACE and model["local_timeout_registration"]==transfer["cases_sha256"]
            and model["cap_mib"]==20480 and model["cap_bytes"]==office.CAP
            and 23*2**30<model["cuda_device_total"]<=25*2**30
            and abs(runtime["fraction"]*model["cuda_device_total"]-office.CAP)<=2048
            and model["rental_compute_usd"] is None and runtime["torch"]=="2.7.1+cu128" and runtime["cuda"]=="12.8"
            and runtime["allocator"]==ALLOCATOR and runtime["gsplat_sha256"]==model["compiled_renderer_sha256"]==KERNEL
            and model["gsplat_python_sha256"]==WRAPPERS and model["checkpoint_sha256"]==WEIGHTS,
            "Wrong 3090, training inputs, absolute cap, checkpoint or renderer")
    order=model["view_permutations"]
    require(model["completed_adam_updates"]==steps and model["active_counts"]==[384]*steps
            and model["adam_state_counts"]=={f"prefix_{steps}":192,f"suffix_{steps}":192}
            and model["camera_head_calls"]==steps+2 and model["provided_renderer_calls"]==0
            and model["diagnostic_camera_calls"]==0 and model["rank"]==4 and model["alpha"]==16 and model["lora_lr"]==.0003
            and len(model["losses"])==steps and all(math.isfinite(v) for v in model["losses"])
            and len(order)==steps and all(sorted(p)==list(range(5)) for p in order),"Full-scope adaptation was not completed")
    for field in ("initial_scale","final_predicted_scale"):
        scale=model[field]["scale"]
        require(math.isfinite(scale) and scale>0,"Missing or invalid camera-baseline depth multiplier")
    if steps==40:
        packed=job["arm"]=="PackedStorage40"
        tapes=model["depth_storage_tapes"]
        projections=model["packed_projections"]
        require(model["policy_arm"]=="Full10" and model["direct_parameter_restore"]==packed
                and model["depth_backward"]==("source_storage" if packed else "ordinary")
                and ((packed and projections["packed_projection_modules"]==192 and projections["fp32_factors_reinitialized"]==384
                      and len(tapes)==40 and all(t["native_views"]==5 and t["path"] in ("compressed","dense_fallback","zero")
                                                 for t in tapes)) or (not packed and not tapes and not projections)),
                "Ordinary/packed 40-update implementation mismatch")


def receive(path,meta,job,transfer,folder):
    require(path.stat().st_size==meta["bytes"] and sha(path)==meta["archive_sha256"] and meta["case"]==job["id"],
            "Cloud return archive differs from collection")
    folder.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(path) as tar:
        entries=office.retained_members(tar)
        def record(name):
            raw=tar.extractfile(entries[name]).read()
            return json.loads(raw),hashlib.sha256(raw).hexdigest()
        start,sh=record("start.json")
        end,th=record("terminal.json")
        require(end==meta["terminal"] and end["id"]==start["id"]==job["id"] and end["cap_mib"]==start["cap_mib"]==20480
                and start["cases_sha256"]==transfer["cases_sha256"] and start["files_sha256"]==transfer["files_sha256"]
                and start["local_timeout_only"] is True and start["hardware_namespace"]==office.NAMESPACE
                and end["timeout_seconds"]==start["timeout_seconds"] and 0<end["timeout_seconds"]<=600
                and math.isfinite(end["elapsed_wall_seconds"]) and end["elapsed_wall_seconds"]>0,"Changed case start/end")
        row=dict(status=end["status"],archive_sha256=meta["archive_sha256"],start_sha256=sh,terminal_sha256=th,
                 watchdog_seconds=end["timeout_seconds"],occupied_wall_seconds=end["elapsed_wall_seconds"])
        if end["status"]!="completed":
            require(end["status"] in ("failed","timeout") and end["complete_sha256"] is None,"Invalid failure receipt")
            return row
        model,mh=record("complete.json")
        require(end["returncode"]==0 and mh==end["complete_sha256"],"Unbound return receipt")
        validate_model(model,job,transfer)
        files={"complete.json":mh,"prediction.npz":model["predictions_sha256"],"readouts.npz":model["readouts_sha256"]}
        if folder.exists():
            require(all(sha(folder/k)==v for k,v in files.items()),"Previously imported bytes changed")
        else:
            with TemporaryDirectory(dir=folder.parent) as tmp:
                out=Path(tmp)/"verified"
                out.mkdir()
                for name,digest in files.items():
                    with (out/name).open("xb") as f:
                        shutil.copyfileobj(tar.extractfile(entries[name]),f)
                    require(sha(out/name)==digest,"Returned prediction bytes differ")
                out.rename(folder)
        return dict(row,files_sha256=files)


def import_session(tag,dest):
    here=office.PRIVATE/"sessions"/tag
    s=read(here/"session.json")
    transfer,transport_hash,selected=sources(s)
    observed={r["case"]:r for r in s["collected"]}
    require(len(observed)==len(s["collected"]) and set(observed)<=set(s["requested_case_ids"]),"Unregistered or duplicate return")
    cases=[]
    for i,rec in selected.items():
        if i in observed:
            require(read(here/(i+".json"))==observed[i],"Conflicting collector receipts")
            outcome=receive(here/(i+".tar"),observed[i],rec["job"],transfer,here/"registered_import"/i)
        else:
            outcome=dict(status="no_collected_terminal")
        cases.append(dict(rec,remote=outcome))
    seal(dest/"returned.json",dict(hardware_namespace=office.NAMESPACE,session_sha256=sha(here/"session.json"),
         model_archive_sha256=transfer["archive_sha256"],transfer_receipt_sha256=transport_hash,
         registration_sha256=transfer["cases_sha256"],files_sha256=transfer["files_sha256"],
         registry40_sha256=sha(FORTY),registry10_sha256=sha(office.LEDGER),deadline_amendment_sha256=sha(POLICY),cases=cases))


def readout_metrics(model,output,images,surface,mask,seed,metric):
    group={}
    for name,key in ENDS.items():
        result=metric(output[key],images,surface,mask,seed)
        del result["scoring_seconds"]
        if name!="starting":
            prefix="supplied_" if name=="final" else ""
            seconds,live,reserved=(model[prefix+k] for k in ("scene_seconds","peak_allocated","peak_reserved"))
            require(math.isfinite(seconds) and seconds>0 and 0<live<=office.CAP and live<=reserved,"Invalid measured resources")
            result.update(scene_seconds=seconds,peak_allocated_bytes=live,peak_reserved_bytes=reserved)
        group[name]=result
    return group


def paired_cloud(rows):
    groups={}
    for r in rows:
        if r["steps"]==40:
            cells=groups.setdefault((r["dataset"],r["room"],r["seed"]),{})
            require(r["arm"] not in cells,"Repeated cloud method in room/seed")
            cells[r["arm"]]=r
    out=[]
    for (dataset,room,seed),cells in groups.items():
        methods={a:cells[a]["status"] if a in cells else "not_in_recovery_request" for a in PAIRS}
        result=dict(dataset=dataset,room=room,seed=seed,methods=methods)
        out.append(result)
        if any(s!="completed" for s in methods.values()):
            continue
        standard,packed=(cells[a] for a in PAIRS)
        if any(standard[k]!=packed[k] for k in ("frames","input_sha256","reference_sha256","view_permutations",
                   "device","cap_bytes","cloud_watchdog_seconds")):
            result["ineligible_reason"]="The two collected arms differ in inputs, source order, device, cap or rental watchdog."
            continue
        ratios={}
        for end in ENDS:
            a,b=packed["readouts"][end],standard["readouts"][end]
            require(all(a[k]==b[k] for k in ("valid_points","emitted_points","protocol")),"Paired geometry support differs")
            q=ratio(a,b)
            if end!="starting":
                q.update(scene_speedup=b["scene_seconds"]/a["scene_seconds"],
                         live_saving_percent=100*(1-a["peak_allocated_bytes"]/b["peak_allocated_bytes"]))
            ratios[end]=q
        result["same_session_packed_vs_standard"]=ratios
    return out


def score(seal_file,imported,prepared,destination):
    import numpy as np
    import torch
    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric
    require(not torch.cuda.is_available(),"Surface scoring requires an isolated CPU")
    registered=read(seal_file)
    rows=[]
    for case in registered["cases"]:
        job,remote=case["job"],case["remote"]
        row={k:job[k] for k in ("id","arm","dataset","room","seed","steps","frames","input_sha256","reference_sha256")}
        row.update(status=remote["status"],readouts={},original_status="timeout",
                   original_watchdog_seconds=case["original_timeout_attempts"][0]["deadline_seconds"])
        rows.append(row)
        if remote["status"]!="completed":
            continue
        folder=imported/job["id"]
        require(all(sha(folder/f)==h for f,h in remote["files_sha256"].items()),"Imported model output bytes changed")
        rec=read(folder/"complete.json")
        validate_model(rec,job,dict(cases_sha256=registered["registration_sha256"]))
        packet=prepared/"model"/(job["slug"]+".npz")
        reference=prepared/"reference"/packet.name
        require(sha(packet)==job["input_file_sha256"] and sha(reference)==job["reference_file_sha256"],"Changed scoring files")
        with np.load(packet,allow_pickle=False) as inputs,np.load(reference,allow_pickle=False) as truth:
            images,mask,surface=inputs["images"],truth["valid_mask"],truth["pointclouds"]
            require(signature(dict(rgb=images,poses=inputs["extrs"],intrinsics=inputs["intrs"]))==job["input_sha256"]
                    and signature(dict(surface=surface,mask=mask))==job["reference_sha256"]
                    and mask.dtype==np.bool_ and mask.shape==surface.shape[:-1] and mask.reshape(5,-1).any(axis=1).all()
                    and np.isfinite(surface[mask]).all() and images.shape==(5,3,*job["raster"]),"Scoring support differs")
        with np.load(folder/"prediction.npz",allow_pickle=False) as p,np.load(folder/"readouts.npz",allow_pickle=False) as q:
            require(signature(dict(p))==rec["output_sha256"] and signature(dict(q))==rec["readouts_array_sha256"]
                    and set(ENDS.values())<=set(q.files) and np.array_equal(p["canonical"],q[ENDS["native"]]),
                    "Changed camera readouts or primary surface")
            row["readouts"]=readout_metrics(rec,q,images,surface,mask,job["seed"],metric)
        row.update(model_receipt_sha256=remote["files_sha256"]["complete.json"],view_permutations=rec["view_permutations"],
            device=rec["runtime"]["gpu"],cap_bytes=rec["cap_bytes"],cloud_watchdog_seconds=remote["watchdog_seconds"],
            depth_multipliers=dict(starting=rec["initial_scale"]["scale"],final=rec["final_predicted_scale"]["scale"]),
            same_model_starting_vs_final=ratio(row["readouts"]["starting"],row["readouts"]["final"]))
    seal(destination,dict(study=office.NAMESPACE+"/registered_timeout_cases",return_seal_sha256=sha(seal_file),
         rows=rows,within_session_40_pairs=paired_cloud(rows),scorer_sha256=sha(Path(__file__)),
         upstream_metric_sha256=sha(ROOT/"scripts/score_tco_fixed_camera.py"),
         upstream_evaluate_sha256=sha(ROOT/"scripts/run_experiment.py"),
         readout_convention=dict(starting="Supplied cameras with pre-adaptation baseline scale, diagnostic geometry only.",
            final="Supplied cameras with the final baseline scale.",native="Final predicted cameras and native depth."),
         limits="Timeout-selected RTX 3090 cases, recorded separately from the local efficiency evaluation. Speed requires both methods on the same cloud session, scene, seed, watchdog, device and allocation cap."))


def launch(tag,destination):
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import docker_base,mount
    from tco_frontier_depth_storage_clean import quiescent
    from tco_frontier_stage1_gpu import PACKETS
    data=office.PRIVATE/"sessions"/tag/"registered_import"
    data.mkdir(parents=True,exist_ok=True)
    name="tco-3090-timeout-score-"+uuid4().hex[:12]
    cmd=docker_base(name)
    cmd[cmd.index("create")]="run"
    cmd.insert(cmd.index("run")+1,"--rm")
    cmd[cmd.index("--label")+1]="tco.study=rtx3090_registered_timeout_cpu"
    cmd+=mount(data,"/imported")+mount(PACKETS,"/prepared")+mount(destination,"/scores",True)
    with host_lock():
        quiescent()
        try:
            subprocess.run(cmd+[IMAGE,"python","-B","scripts/score_tco_frontier_3090_timeout.py","inside"],check=True,
                           timeout=180+600*len(read(destination/"returned.json")["cases"]))
        finally:
            subprocess.run(DOCKER+["rm","-f",name],timeout=30,capture_output=True)


def compare_fire(destination):
    source=destination/"surface.json"
    committed(source,office.RESCUE)
    use=[r for r in read(source)["rows"] if r["id"]==FIRE]
    require(len(use)==1,"This session did not register the optional Fire/117 case")
    cloud=use[0]
    local_id="long_fire__seq-03_117_Full10"
    target,=[j for j in read(office.RESCUE)["jobs"] if j["id"]==local_id]
    require(all(cloud[k]==target[k] for k in ("dataset","room","seed","steps","arm","frames","input_sha256","reference_sha256")),
            "Candidate local Fire control differs in inputs, seed, room or method")
    path=office.BASE/"completion_sensitivity/gpu_rows.json"
    out=dict(remote=FIRE,local=local_id,remote_status=cloud["status"],local_status="no_published_recovery",
             rental_surface_sha256=sha(source),local_registry_sha256=sha(office.RESCUE),error_residuals={})
    tag="awaiting_local_scores"
    if path.is_file():
        committed(path)
        data=read(path)
        require(data["registration_sha256"]==sha(office.RESCUE) and data["rental_compute_usd"]==0,"Wrong local recovery source")
        digest=sha(path)
        tag=digest[:16]
        cases=[v for v in data["rows"] if v["id"]==local_id]
        require(cases and all(v["status"]==cases[0]["status"] for v in cases),"Nonfinal or conflicting Fire rows")
        out.update(local_status=cases[0]["status"],local_scores_sha256=digest)
        if cloud["status"]==out["local_status"]=="completed":
            for ep,label in (("native","native"),("final","supplied"),("starting","shared_s0")):
                found,=[r for r in cases if r["readout"]==label]
                obs=cloud["readouts"][ep]
                require(all(found[k]==cloud[k] for k in ("dataset","room","seed","steps","arm","frames","input_sha256",
                            "reference_sha256","view_permutations")) and all(obs[k]==found[k] for k in
                            ("valid_points","emitted_points","protocol")),"Unmatched Fire source, scale or scoring support")
                out["error_residuals"][ep]=dict(local_score_sha256=found["score_sha256"],
                    **{k:dict(local_mm=found[k],remote_mm=obs[k],remote_minus_local_mm=obs[k]-found[k])
                       for k in office.ERRORS})
    seal(destination/("fire_3080_"+tag+".json"),out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("import","score","compare-fire","inside"))
    p.add_argument("--session")
    args=p.parse_args()
    if args.action=="inside":
        score(Path("/scores/returned.json"),Path("/imported"),Path("/prepared"),Path("/scores/surface.json"))
        return
    require(re.fullmatch("[0-9a-f]{32}",args.session or ""),"Supply the specific collector session")
    dest=PUBLIC/args.session
    committed(Path(__file__),office.LEDGER,FORTY,POLICY,ROOT/"scripts/score_tco_frontier_3090_office.py",
              ROOT/"scripts/prepare_tco_frontier_3090_timeout.py",ROOT/"scripts/score_tco_fixed_camera.py",
              ROOT/"scripts/run_experiment.py",ROOT/"scripts/replay_tco_frontier_courtyard_forty_scale.py")
    if args.action=="import":
        from run_profiled_d1_local import host_lock
        from tco_frontier_depth_storage_clean import quiescent
        with host_lock():
            quiescent()
            import_session(args.session,dest)
    elif args.action=="score":
        committed(dest/"returned.json")
        launch(args.session,dest)
    else:
        compare_fire(dest)


if __name__=="__main__":
    main()
