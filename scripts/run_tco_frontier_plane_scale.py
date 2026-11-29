"""Run a reference-isolated CPU readout on the five exposed compound/ordinary pairs."""
import argparse
import hashlib
from pathlib import Path
from statistics import mean, median
import subprocess
import time
from uuid import uuid4

import numpy as np

from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


REGISTER = ROOT / "manifests/tco_frontier_plane_scale_v1.json"
STUDY = ROOT / "reports/tco_frontier_v1"
DEST = STUDY / "plane_scale"
PUBLIC = ROOT / "results/tco_frontier_v1/plane_scale"
ARMS = ("Full10", "PackedStorage10")
FIELDS = ("accuracy_mm", "completeness_mm")


def digest(points):
    return hashlib.sha256(np.ascontiguousarray(points).view(np.uint8)).hexdigest()


def inventory():
    from tco_frontier_depth_storage_stage import REGISTER as STORAGE
    from tco_frontier_stage1_gpu import LEDGER
    jobs, inputs = [], {}
    for arm, family, plan in zip(ARMS, ("stage1_gpu", "depth_storage"), (LEDGER, STORAGE)):
        selected = [j for j in read(plan)["jobs"] if j["arm"]==arm and j["seed"]==17 and j["profile"]=="clean"]
        if len(selected)!=5:
            raise ValueError("Expected five registered ten-update rooms")
        for j in selected:
            attempt = sorted((STUDY/family/"cases"/j["id"]).glob("attempt[0-9][0-9]"))[-1]
            terminal = read(attempt/"terminal.json")
            mdl = attempt/"model"
            receipt = read(mdl/"complete.json")
            if (terminal["status"]!="completed" or terminal["complete_sha256"]!=sha(mdl/"complete.json")
                    or read(attempt/"job.json")!=j or receipt["completed_adam_updates"]!=10):
                raise ValueError("Unmatched completed ten-update case")
            jobs.append(dict(id=j["id"], room=j["room"], dataset=j["dataset"], slug=j["slug"], arm=arm, seed=17,
                             model_sha=receipt["readouts_sha256"], model_packet_sha=j["input_file_sha256"],
                             reference_sha=j["reference_file_sha256"], receipt_sha=terminal["complete_sha256"]))
            inputs[j["id"]]=(mdl/"readouts.npz",STUDY/family/"scores/first"/(j["id"]+".json"))
    if len({j["id"] for j in jobs})!=10 or len({j["slug"] for j in jobs})!=5:
        raise ValueError("Incorrect paired-room coverage")
    return jobs,inputs


def generate(jobs):
    from tco_frontier_plane_scale import correct
    for j in jobs:
        target = Path("/output")/j["id"]
        if (target/"proposal.json").is_file():
            continue
        binary = Path("/maps")/(j["id"]+".npz")
        model = Path("/cameras")/(j["slug"]+".npz")
        if sha(binary)!=j["model_sha"] or sha(model)!=j["model_packet_sha"]:
            raise ValueError("Geometry or camera packet changed")
        with np.load(binary,allow_pickle=False) as maps, np.load(model,allow_pickle=False) as packet:
            points,poses,intr = maps["canonical_supplied"],packet["extrs"],packet["intrs"]
        started=time.perf_counter()
        output, fit = correct(points,poses,intr)
        elapsed=time.perf_counter()-started
        if output.shape!=points.shape or output.dtype!=np.float32 or not np.isfinite(output).all():
            raise ValueError("Changed full-resolution output")
        a,b=digest(points),digest(output)
        if not fit["accepted"] and a!=b:
            raise ValueError("Fallback changed original points")
        target.mkdir(parents=True,exist_ok=True)
        if fit["accepted"]:
            binary=target/"corrected.npy"
            if binary.exists():
                if digest(np.load(binary,allow_pickle=False))!=b:
                    raise ValueError("Interrupted output disagrees on replay")
            else:
                with binary.open("xb") as file:
                    np.save(file,output,allow_pickle=False)
        seal(target/"proposal.json",dict(id=j["id"],source_sha=j["model_sha"],input_sha=j["model_packet_sha"],fit=fit,
             cpu_fit_and_output_seconds=elapsed,before_tensor_sha=a,after_tensor_sha=b))


def score(jobs):
    from score_tco_fixed_camera import metric
    for j in jobs:
        dest=Path("/output")/(j["id"]+".json")
        if dest.exists():
            continue
        directory=Path("/points")/j["id"]
        proposal=read(directory/"proposal.json")
        if not proposal["fit"]["accepted"]:
            continue
        corrected=np.load(directory/"corrected.npy",allow_pickle=False)
        model=Path("/cameras")/(j["slug"]+".npz")
        truth=Path("/truth")/(j["slug"]+".npz")
        if sha(model)!=j["model_packet_sha"] or sha(truth)!=j["reference_sha"] or digest(corrected)!=proposal["after_tensor_sha"]:
            raise ValueError("Sealed proposal or evaluation packet changed")
        with np.load(model,allow_pickle=False) as m, np.load(truth,allow_pickle=False) as t:
            values=metric(corrected,m["images"],t["pointclouds"],t["valid_mask"],j["seed"])
        seal(dest,dict(id=j["id"],proposal_sha=sha(directory/"proposal.json"),scores=values))
        print(j["id"],flush=True)


def container(stage,jobs,inputs):
    from run_profiled_d0_local import DOCKER
    from run_tco_final_ln_local import docker_base,mount
    from tco_frontier_stage1_gpu import PACKETS
    dest=DEST/("points" if stage=="generate" else "scores")
    dest.mkdir(parents=True,exist_ok=True)
    name="tco-plane-"+uuid4().hex[:10]
    plan=DEST/"roster.json"
    seal(plan,dict(jobs=jobs,registration_sha256=sha(REGISTER)))
    args=docker_base(name)
    args[args.index("--label")+1]="tco.study=tco_frontier_v1"
    args[args.index("create")]="run"
    args.insert(args.index("run")+1,"--rm")
    args[args.index("--cpus")+1]="2"
    for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        args[args.index(var+"=3")]=var+"=1"
    args+=["--cpu-shares","128"]+mount(plan,"/plan.json")+mount(PACKETS/"model","/cameras")+mount(dest,"/output",True)
    if stage=="generate":
        for j in jobs:
            args+=mount(inputs[j["id"]][0],"/maps/"+j["id"]+".npz")
    else:
        args+=mount(PACKETS/"reference","/truth")+mount(DEST/"points","/points")
    args+=[IMAGE,"python","-Bu","scripts/"+Path(__file__).name,"inside-"+stage]
    with (DEST/(name+".log")).open("xb") as log:
        try:
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240+600*len(jobs))
        finally:
            subprocess.run(DOCKER+["rm","-f",name],capture_output=True,timeout=30)


def run(stage):
    from run_tco_two_track_a_local import committed
    mathfile=ROOT/"scripts/tco_frontier_plane_scale.py"
    committed(REGISTER,mathfile,Path(__file__))
    jobs,inputs=inventory()
    feasibility=PUBLIC/"feasibility.json"
    if stage=="generate":
        container(stage,jobs,inputs)
        rows=[]
        for j in jobs:
            file=DEST/"points"/j["id"]/"proposal.json"
            r=read(file)
            if r["id"]!=j["id"] or r["source_sha"]!=j["model_sha"] or r["input_sha"]!=j["model_packet_sha"]:
                raise ValueError("Proposal detached from its original model")
            rows.append(dict(j,**{"proposal_sha":sha(file),"fit":r["fit"],"seconds":r["cpu_fit_and_output_seconds"],
                                   "before_tensor_sha":r["before_tensor_sha"],"after_tensor_sha":r["after_tensor_sha"]}))
        elapsed=median(r["seconds"] for r in rows)
        accepted=sum(r["fit"]["accepted"] for r in rows if r["arm"]=="PackedStorage10")
        seal(feasibility,dict(rows=rows,median_seconds=elapsed,compound_accepted=accepted,dense_gate=accepted>0 and elapsed<=1,
             source_sha=sha(mathfile),policy_sha=sha(REGISTER),rental_compute_usd=0))
        print("Accepted compound proposals:",accepted,"/5; median seconds:",elapsed)
        return
    committed(feasibility)
    fs=read(feasibility)
    if not fs["dense_gate"]:
        print("Prediction-only feasibility stopped this branch")
        return
    if not all(sha(DEST/"points"/r["id"]/"proposal.json")==r["proposal_sha"] for r in fs["rows"]):
        raise ValueError("One or more previously sealed proposals changed")
    container("score",jobs,inputs)
    cases={}
    for r in fs["rows"]:
        source=read(inputs[r["id"]][1])
        if source["receipt_sha256"]!=r["receipt_sha"]:
            raise ValueError("Mismatched original surface score")
        baseline,=[o for o in source["rows"] if o["readout"]=="supplied"]
        revised=baseline
        if r["fit"]["accepted"]:
            item=read(DEST/"scores"/(r["id"]+".json"))
            if item["proposal_sha"]!=r["proposal_sha"]:
                raise ValueError("Score detached from revised geometry")
            revised=item["scores"]
        elif r["before_tensor_sha"]!=r["after_tensor_sha"]:
            raise ValueError("Original surface may only be reused for identical points")
        if any(baseline[k]!=revised[k] for k in ("valid_points","emitted_points","protocol")):
            raise ValueError("Unmatched output support or scorer")
        cases.setdefault(r["room"],{})[r["arm"]]=dict(ordinary={k:baseline[k] for k in FIELDS},
              corrected={k:revised[k] for k in FIELDS},accepted=r["fit"]["accepted"],scale=r["fit"]["scale"])
    ratios={}
    for label,a,c,d in (("own","corrected","PackedStorage10","ordinary"),("ordinary","corrected","Full10","ordinary"),
                        ("matched","corrected","Full10","corrected")):
        ratios[label]={k:mean(room["PackedStorage10"][a][k]/room[c][d][k] for room in cases.values()) for k in FIELDS}
    passed=all(v<1 for v in ratios["own"].values()) and all(v<=1.05 for name in ("ordinary","matched") for v in ratios[name].values())
    seal(PUBLIC/"decision.json",dict(cases=cases,ratios=ratios,advance=passed,feasibility_sha256=sha(feasibility),rental_compute_usd=0))
    print(ratios,"advance",passed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("generate","score","inside-generate","inside-score"))
    selected=parser.parse_args().stage
    if selected.startswith("inside-"):
        (generate if selected=="inside-generate" else score)(read(Path("/plan.json"))["jobs"])
    else:
        run(selected)
