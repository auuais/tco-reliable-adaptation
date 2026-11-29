"""Cross-check the primary point-distance library on one ordinary and compound run per dataset."""
import subprocess
from uuid import uuid4

from run_profiled_d0_local import DOCKER
from run_tco_final_ln_local import docker_base, mount
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha
from tco_frontier_depth_storage_stage import REGISTER
from tco_frontier_stage1_gpu import LEDGER, PACKETS, PUBLIC


PRIVATE=ROOT/"reports/tco_frontier_v1"
WORKER=ROOT/"scripts/score_tco_frontier_confirmation_independent.py"
DEST=PRIVATE/"exposed_surface_check"
ERRORS=("accuracy_mm","completeness_mm")


def select(plan, arm, family):
    jobs=[j for j in read(plan)["jobs"] if j["seed"]==17 and j["steps"]==10 and j["arm"]==arm]
    picked=[]
    for data in ("7scenes","eth3d"):
        j=min((j for j in jobs if j["dataset"]==data),key=lambda j:j["room"])
        attempts=sorted((PRIVATE/family/"cases"/j["id"]).glob("attempt[0-9][0-9]"))
        last=attempts[-1]
        t=read(last/"terminal.json")
        if t["status"]!="completed" or read(last/"job.json")!=j or sha(last/"model/complete.json")!=t["complete_sha256"]:
            raise ValueError("Missing sealed model for the preselected case")
        picked.append(dict(job=j,path=last.relative_to(PRIVATE/family/"cases").as_posix(),receipt_sha256=t["complete_sha256"]))
    return picked


def launch(family, tasks):
    destination=DEST/"scores"/family
    pending=[t for t in tasks if not (destination/"independent"/(t["job"]["id"]+".json")).exists()]
    if not pending:
        return
    name="tco-frontier-independent-"+uuid4().hex[:10]
    logs=DEST/"runs"/name
    plan=logs/"plan.json"
    seal(plan,dict(tasks=pending))
    destination.mkdir(parents=True,exist_ok=True)
    args=docker_base(name)
    args[args.index("--label")+1]="tco.study=tco_frontier_v1"
    args[args.index("--cpus")+1]="2"
    for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        args[args.index(var+"=3")]=var+"=2"
    args[args.index("create")]="run"
    args.insert(args.index("run")+1,"--rm")
    args+=["--cpu-shares","128"]+mount(plan,"/plan.json")+mount(PACKETS/"model","/prepared/model")
    args+=mount(PACKETS/"reference","/prepared/reference")+mount(PRIVATE/family/"cases","/cases")
    args+=mount(destination,"/scores",True)+[IMAGE,"python","-Bu","scripts/"+WORKER.name]
    with (logs/"stdout.log").open("xb") as output:
        try:
            subprocess.run(args,stdout=output,stderr=subprocess.STDOUT,check=True,timeout=180+600*len(pending))
        finally:
            subprocess.run(DOCKER+["rm","-f",name],capture_output=True,timeout=30)


def run():
    release=[]
    for family,plan,arm in (("stage1_gpu",LEDGER,"Full10"),("depth_storage",REGISTER,"PackedStorage10")):
        tasks=select(plan,arm,family)
        launch(family,tasks)
        for t in tasks:
            j=t["job"]
            name=j["id"]+".json"
            primary=PRIVATE/family/"scores/first"/name
            second=DEST/"scores"/family/"independent"/name
            a,b=read(primary),read(second)
            if a["receipt_sha256"]!=t["receipt_sha256"] or b["receipt_sha256"]!=t["receipt_sha256"]:
                raise ValueError("Independent scorer used different geometry")
            reference={r["readout"]:r for r in a["rows"]}
            check={r["readout"]:r for r in b["rows"]}
            if set(reference)!=set(check) or not {"supplied","native"}<=set(check):
                raise ValueError("Unmatched readout list")
            for key,r in reference.items():
                s=check[key]
                if any(r[k]!=s[k] for k in ("input_sha256","reference_sha256","valid_points","emitted_points",
                                             "predictions_sha256","readouts_sha256","completed_adam_updates")):
                    raise ValueError("Different input, point support or output")
                release.append(dict(dataset=j["dataset"],room=j["room"],seed=j["seed"],arm=arm,case=j["id"],readout=key,
                     receipt_sha256=t["receipt_sha256"],primary_sha256=sha(primary),independent_sha256=sha(second),
                     primary={k:r[k] for k in ERRORS},open3d={k:s[k] for k in ERRORS},valid_points=r["valid_points"],
                     emitted_points=r["emitted_points"],max_abs_difference_mm=max(abs(r[k]-s[k]) for k in ERRORS)))
    worst=max(r["max_abs_difference_mm"] for r in release)
    result=dict(rows=release,cases=len({r["case"] for r in release}),max_abs_difference_mm=worst,
         threshold_mm=.0001,passed=worst<=.0001,independent_worker_sha256=sha(WORKER),
         ordinary_plan_sha256=sha(LEDGER),compound_plan_sha256=sha(REGISTER),rental_usd=0,
         selection="First room by name within each exposed dataset among registered five-room seed-17 cases. Matched input cloud and ordinary registration alignment; SciPy cKDTree versus Open3D C++ distance queries.")
    seal(PUBLIC/"independent_exposed_surfaces.json",result)
    print(result["cases"],"cases,",len(release),"readouts; max discrepancy in mm",worst,"pass",result["passed"])


if __name__=="__main__":
    run()
