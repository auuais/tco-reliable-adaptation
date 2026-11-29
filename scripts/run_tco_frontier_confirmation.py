"""Run the frozen fresh model-only queue, seal all predictions, then permit CPU scoring."""
import argparse
from contextlib import contextmanager
import subprocess
from unittest.mock import patch

from lock_tco_frontier_confirmation import (NOMINEE, PREP, PRIVATE, PUBLIC, ROSTER, ROOT, STUDY, WORKERS,
                                            committed, locked, need, read, seal, sha)
from run_profiled_d0_local import DOCKER, docker_json
from run_profiled_d1_local import host_lock
import run_tco_fixed_camera_local as gpu
import score_tco_fixed_camera as scoring
from score_tco_frontier_confirmation_independent import launch as launch_independent


GLOBAL_SEAL = PUBLIC/"sealed_model_predictions.json"
ROWS = PUBLIC/"fresh_rows.json"


@contextmanager
def workspace():
    with patch.multiple(gpu,PRIVATE=PRIVATE,MANIFEST=ROSTER,STUDY=STUDY,FRESH_PREP=PREP):
        yield


def observe_quiet():
    live=subprocess.check_output(DOCKER+["ps","-q"],text=True,timeout=25).splitlines()
    states=docker_json(["inspect",*live]) if live else []
    paused=[c["Name"] for c in states if c["State"].get("Paused")]
    workers=[c["Name"] for c in states if c["HostConfig"].get("DeviceRequests") or (c["Name"] not in paused and
             ("tco.study" in (c["Config"].get("Labels") or {}) or c["Name"].lower().startswith(("/tco-","/frontier-"))))]
    need(not workers,"A research scorer or GPU container is active: "+str(workers))
    return dict(running_docker=[c["Name"] for c in states if c["Name"] not in paused],paused_cpu_docker=paused,gpu_snapshot=gpu.device())


def run(reg, cohort=None, limit=None):
    need(not GLOBAL_SEAL.exists(),"Prediction set is already sealed")
    count=0
    with workspace(),host_lock():
        runtime=gpu.verify_runtime(reg)
        for job in reg["jobs"]:
            if cohort and job["cohort"]!=cohort:
                continue
            if (PRIVATE/"PAUSE").exists() or limit is not None and count>=limit:
                break
            attempts=gpu.terminal_rows(job)
            if attempts and (attempts[-1][1]["status"] not in reg["evaluation"]["retry_statuses"] or
                             len(attempts)>=reg["evaluation"]["max_attempts"]):
                continue
            arm=job["arm"]
            worker=ROOT/WORKERS[arm]
            for i in range(len(attempts),reg["evaluation"]["max_attempts"]):
                state=observe_quiet()
                seal(PRIVATE/"quiet"/(job["id"]+f"_{i+1}.json"),dict(checked=True,**state,
                     checkpoint_sha256=runtime["checkpoint_sha256"],worker_sha256=sha(worker),roster_sha256=sha(ROSTER)))
                with patch.object(gpu,"WORKER",worker):
                    status=gpu.launch(job,reg)
                if status not in reg["evaluation"]["retry_statuses"]:
                    break
            count+=1
            if status=="error":
                raise RuntimeError("Inspect systematic fresh worker failure before queue continuation: "+job["id"])


def validate_case(job, directory, terminal):
    model=directory/"model"
    receipt=read(model/"complete.json")
    need(all(receipt.get(k)==v for k,v in job.items()) and sha(model/"complete.json")==terminal["complete_sha256"],
         "Incorrect fresh model receipt")
    need(receipt["completed_adam_updates"]==job["steps"]==len(receipt["view_permutations"]) and
         receipt["cap_mib"]==8960 and receipt["rental_compute_usd"]==0,"Fresh compute or update count changed")
    arm=job["arm"]
    stages=[208]+[192]*9 if arm=="Narrow" else [192 if "Cache" in arm else 384]*job["steps"]
    need(receipt["active_counts"]==stages,"Incorrect number of trainable adapter tensors")
    if arm in ("PackedDirect10","PackedCamera10"):
        need(receipt["projection_policy"]["fp32_factors_reinitialized"]==384,"Packed full adapter fidelity failed")
    if arm=="PackedCamera10":
        need(receipt["factorial"]["camera_checkpoint"],"Registered camera checkpoint missing")
    if arm in ("Storage10","PackedStorage10"):
        tapes=receipt["depth_storage_tapes"]
        need(len(tapes)==job["steps"] and all(t["native_views"]==5 and t["path"] in ("compressed","zero","dense_fallback") for t in tapes),
             "Missing native depth-gradient support receipts")
        need(all(t["actual"]==[t["forecast"]] and t.get("native_unpacks",0)>0 for t in tapes if t["path"]=="compressed"),
             "Compressed backward discarded an active view or failed to reuse its tape")
        need(receipt["forecasts_matching_renderer"]==sum(t["forecast"]==p[0] for t,p in zip(tapes,receipt["view_permutations"])),
             "Incorrect renderer source count")
        if arm=="PackedStorage10":
            need(receipt["packed_projections"]["fp32_factors_reinitialized"]==384,"Packed full adapter scope differs")
    if arm.startswith("Balanced"):
        from tco_frontier_source_schedule import balanced_sources
        need([v[0] for v in receipt["view_permutations"]]==balanced_sources(job["seed"]),"Balanced source schedule changed")
    for key,file in (("predictions_sha256","prediction.npz"),("readouts_sha256","readouts.npz")):
        need(receipt[key]==sha(model/file),"Sealed tensor bytes diverge: "+str(model/file))
    return receipt


def collect(reg):
    rowlist=[]
    with workspace():
        for job in reg["jobs"]:
            attempts=gpu.terminal_rows(job)
            need(attempts,"All fresh jobs must be terminal before any scoring: "+job["id"])
            directory,terminal=attempts[-1]
            need(terminal["status"] not in reg["evaluation"]["retry_statuses"] or
                 len(attempts)==reg["evaluation"]["max_attempts"],"Required unchanged retry pending")
            stamps=[]
            for i,(d,t) in enumerate(attempts):
                qfile=PRIVATE/"quiet"/(job["id"]+f"_{i+1}.json")
                start=read(d/"start.json")
                need(start["worker_sha256"]==sha(ROOT/WORKERS[job["arm"]]) and start["registration_sha256"]==sha(ROSTER)
                     and read(qfile)["checked"] and read(qfile)["roster_sha256"]==sha(ROSTER),"Changed worker/launch metadata")
                stamps.append(dict(status=t["status"],wall_seconds=t["wall_seconds"],terminal_sha256=sha(d/"terminal.json"),
                                   quiet_sha256=sha(qfile),start_sha256=sha(d/"start.json")))
            row=dict(id=job["id"],status=terminal["status"],attempts=stamps,
                     path=directory.relative_to(PRIVATE/"cases").as_posix())
            if terminal["status"]=="completed":
                receipt=validate_case(job,directory,terminal)
                row.update(receipt_sha256=terminal["complete_sha256"],predictions_sha256=receipt["predictions_sha256"],
                           readouts_sha256=receipt["readouts_sha256"])
            rowlist.append(row)
    return dict(study=STUDY,nominee_sha256=sha(NOMINEE),roster_sha256=sha(ROSTER),registered=len(reg["jobs"]),
                completed=sum(r["status"]=="completed" for r in rowlist),cases=rowlist,rental_compute_usd=0)


def seal_predictions(reg):
    need(not (PRIVATE/"scores").exists() or GLOBAL_SEAL.exists(),"Unexpected fresh scores predate the prediction seal")
    seal(GLOBAL_SEAL,collect(reg))
    print("Sealed",len(reg["jobs"]),"registered predictions/terminal receipts",flush=True)


def score(reg):
    committed(GLOBAL_SEAL)
    manifest=read(GLOBAL_SEAL)
    need(manifest==collect(reg),"Fresh prediction or terminal ledger changed after sealing")
    cases={r["id"]:r for r in manifest["cases"]}
    tasks=[dict(job=j,path=cases[j["id"]]["path"],receipt_sha256=cases[j["id"]]["receipt_sha256"])
           for j in reg["jobs"] if cases[j["id"]]["status"]=="completed"]
    # Predefined lexical first successful input per role/dataset. Failure remains in the ledger.
    independent={}
    for task in sorted(tasks,key=lambda t:(t["job"]["room"],t["job"]["seed"])):
        j=task["job"]
        independent.setdefault((j["cohort"],j["arm"]),task)
    # Only the private model and reference subdirectories are necessary for scoring.
    # Mount them to both role-specific paths used by the verified scorer, while keeping the
    # rest of the data-preparation drive (including publisher sources) out of the container.
    scorer=ROOT/"scripts/score_tco_fixed_camera.py"
    from run_tco_final_ln_local import mount
    def safe_mount(path, dest, writable=False):
        if dest=="/prepared":
            return []
        if dest=="/fresh":
            return mount(PREP/"model","/fresh/model")+mount(PREP/"reference","/fresh/reference")
        return mount(path,dest,writable)
    import run_tco_final_ln_local
    with patch.multiple(scoring, PRIVATE=PRIVATE, PUBLIC=PUBLIC, STUDY=STUDY, MANIFEST=ROSTER,PREP=PREP,FRESH_PREP=PREP), \
         patch.object(run_tco_final_ln_local,"mount",safe_mount):
        # Called only after the complete two-cohort prediction manifest is in Git.
        scoring.launch(tasks,False)
    launch_independent(list(independent.values()),PRIVATE,PREP)
    checked={t["job"]["id"] for t in independent.values()}
    rows=[]
    for j in reg["jobs"]:
        case=cases[j["id"]]
        if case["status"]!="completed":
            rows.append(dict(j,status=case["status"],readout="native",attempts=case["attempts"]))
            continue
        identifier=j["id"]
        file=PRIVATE/"scores/first"/(identifier+".json")
        packet=read(file)
        need(packet["receipt_sha256"]==case["receipt_sha256"],"Incorrect scored prediction hash")
        receipt=read(PRIVATE/"cases"/case["path"]/"model/complete.json")
        inds={}
        if identifier in checked:
            rep=read(PRIVATE/"scores/independent"/file.name)
            need(rep["receipt_sha256"]==packet["receipt_sha256"],"Independent scorer used another prediction")
            inds={r["readout"]:r for r in rep["rows"]}
        for obs in packet["rows"]:
            if obs["readout"] not in ("native","supplied"):
                continue
            obs=dict(obs,site_group=j["site_group"],attempts=case["attempts"],score_sha256=sha(file),
                     allocation_retries=receipt["allocation_retries"],oom_count=receipt["oom_count"])
            if identifier in checked:
                other=inds[obs["readout"]]
                delta=max(abs(obs[k]-other[k]) for k in ("accuracy_mm","completeness_mm"))
                need(delta<=.0001 and obs["valid_points"]==other["valid_points"],"Independent CPU scoring mismatch")
                obs["independent_rescore_max_abs_mm"]=delta
                obs["independent_rescore_protocol"]=other["protocol"]
            rows.append(obs)
    seal(ROWS,dict(study=STUDY,predictions_sha256=sha(GLOBAL_SEAL),nominee_sha256=sha(NOMINEE),
                   roster_sha256=sha(ROSTER),scorer_sha256=sha(scorer),rows=rows,rental_compute_usd=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("run","seal","score"))
    p.add_argument("--cohort",choices=("arkit","hypersim"))
    p.add_argument("--limit",type=int)
    opts=p.parse_args()
    reg=locked()
    if opts.stage=="run":
        run(reg,opts.cohort,opts.limit)
    elif opts.stage=="seal":
        seal_predictions(reg)
    else:
        score(reg)
