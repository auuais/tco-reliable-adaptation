"""Score the prospective camera-memory screen separately from the timing-only block."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import score_tco_fixed_camera as scoring
from report_tco_fixed_camera_cache import ERRORS,RESOURCES,add,comparison,room_key
from score_tco_frontier_low_cpu import launch_low_cpu
from tco_frontier_projection_factorial_stage import PRIVATE,PUBLIC,REGISTER,STUDY,base,gpu
from tco_final_ln_protocol import read,seal,sha


def score():
    def only_scientific_jobs(path):
        record=read(path)
        if Path(path)==REGISTER:
            record["jobs"]=[j for j in record["jobs"] if j["batch"] in ("pilot","replicate")]
        return record
    launch=partial(launch_low_cpu,private=PRIVATE,prepared=base.screen.PACKETS)
    with patch.object(gpu,"PRIVATE",PRIVATE),patch.multiple(scoring,MANIFEST=REGISTER,PRIVATE=PRIVATE,
            PUBLIC=PUBLIC,STUDY=STUDY,PREP=base.screen.PACKETS,launch=launch,read=only_scientific_jobs):
        scoring.release()


def summarize(batch):
    index={}
    sources=((PUBLIC/"gpu_rows.json",REGISTER,"PackedCamera10"),(base.PUBLIC/"gpu_rows.json",base.REGISTER,"PackedDirect10"),
             (base.screen.PUBLIC/"stage1_gpu/gpu_rows.json",base.screen.LEDGER,"Full10"))
    for filename,manifest,arm in sources:
        data=read(filename)
        if data["registration_sha256"]!=sha(manifest):
            raise ValueError("Scoring file and registration differ")
        jobs={j["id"]:j for j in read(manifest)["jobs"]}
        for r in data["rows"]:
            if r["status"]!="completed" or r["arm"]!=arm or r["readout"] not in ("native","supplied"):
                continue
            j=jobs[r["id"]]
            if any(r[key]!=j[key] for key in ("dataset","room","seed","arm","frames","steps","input_sha256","reference_sha256")):
                raise ValueError("Registered case changed")
            add(index,r,r["readout"])
    seeds=[17] if batch=="pilot" else list(base.screen.SEEDS)
    rooms={room_key(j):seeds for j in read(REGISTER)["jobs"] if j["batch"]=="pilot"}
    contrasts={}
    for control in ("Full10","PackedDirect10"):
        for endpoint in ("supplied","native"):
            left="PackedCamera10/"+endpoint
            right=control+"/"+endpoint
            for room in rooms:
                for seed in seeds:
                    a=index.get((room,left,seed))
                    b=index.get((room,right,seed))
                    if a and b and a["view_permutations"]!=b["view_permutations"]:
                        raise ValueError("View permutations differ for matched model runs")
            contrasts[right]=comparison(index,rooms,left,right,metrics=ERRORS+RESOURCES)
    primary=contrasts["Full10/supplied"]
    if not primary["complete_coverage"]:
        raise ValueError("All five matched rooms are required for a camera decision")
    checks={k:primary["metrics"][k]["ratio"]<=1.05 for k in ERRORS}
    checks.update({k:primary["metrics"][k]["ratio"]<1 for k in ("scene_seconds","peak_allocated_bytes")})
    result=dict(registration_sha256=sha(REGISTER),scores_sha256={arm:sha(f) for f,_,arm in sources},
                batch=batch,contrasts=contrasts,checks=checks,advance=all(checks.values()),rental_compute_usd=0)
    seal(PUBLIC/(batch+"_decision.json"),result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("score","pilot","replicate"))
    args=p.parse_args()
    if args.action=="score":
        score()
    else:
        summarize(args.action)
