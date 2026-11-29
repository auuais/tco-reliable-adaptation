"""Interleave the two already registered full-scope methods at each replication seed and room."""
import argparse
import random
from pathlib import Path
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
from run_profiled_d1_local import host_lock
from run_tco_two_track_a_local import committed
from run_tco_frontier_projection_pinned import pinned_comparator
from tco_final_ln_protocol import ROOT,read,seal,sha
import tco_frontier_projection_stage as projection
from report_tco_frontier_projection import analyze


ORDER=ROOT/"manifests/tco_frontier_full_paired_replications_v1.json"


def register():
    screen,_=pinned_comparator()
    packs=read(projection.REGISTER)
    standard=read(screen.LEDGER)
    groups={}
    for label,reg,arm,batch in (("control",standard,"Full10","replicate"),
                               ("candidate",packs,"PackedDirect10","replication")):
        for j in reg["jobs"]:
            if j["arm"]==arm and j["batch"]==batch:
                groups.setdefault((j["room"],j["seed"]),{})[label]=j
    if len(groups)!=10:
        raise ValueError("Expected five rooms by two new matched seeds")
    schedule=[]
    rng=random.Random(2026113019)
    for i,seed in enumerate((117,1017)):
        rooms=list(screen.ROOMS)
        rng.shuffle(rooms)
        for name in rooms:
            pairs=groups[name,seed]
            a,b=pairs["control"],pairs["candidate"]
            common=("dataset","room","seed","frames","steps","input_sha256","reference_sha256",
                    "input_file_sha256","reference_file_sha256","raster","profile")
            if any(a[k]!=b[k] for k in common):
                raise ValueError("The predeclared arms do not share the exact same case")
            # Each room has opposite order in its two paired replications.
            sequence=("control","candidate") if (i+screen.ROOMS.index(name))%2==0 else ("candidate","control")
            schedule.append(dict(seed=seed,room=name,order=[dict(role=k,id=pairs[k]["id"]) for k in sequence]))
    seal(ORDER,dict(study="tco_frontier_v1",purpose="Only the order of already registered nonpilot jobs is added. Pair consecutive runs by room and seed. The ordinary and packed workers, receipt roots, inputs, allowed retries and scoring remain the registered ones.",
        control_registration_sha256=sha(screen.LEDGER),candidate_registration_sha256=sha(projection.REGISTER),
        qualification_sha256=sha(projection.PUBLIC/"gpu_qualification.json"),
        launcher_sha256=sha(Path(__file__)),pinned_helper_loader_sha256=sha(ROOT/"scripts/run_tco_frontier_projection_pinned.py"),
        gate="All five room-median candidate/Full10 ratios in the seed-17 pilot enter an equal-room mean. Require complete coverage, both mean surface-error ratios ≤1.05, and both mean time and peak-allocated ratios <1.",
        pairs=schedule,rental_compute_usd=0))


def run(args):
    screen,runtime_sha=pinned_comparator()
    schedule=read(ORDER)
    if (schedule["control_registration_sha256"]!=sha(screen.LEDGER) or
            schedule["candidate_registration_sha256"]!=sha(projection.REGISTER) or
            schedule["launcher_sha256"]!=sha(Path(__file__)) or
            schedule["pinned_helper_loader_sha256"]!=sha(ROOT/"scripts/run_tco_frontier_projection_pinned.py")):
        raise ValueError("An ordered roster or executor changed")
    locked=read(projection.PUBLIC/"pilot_decision.json")
    current=analyze(read(screen.PUBLIC/"stage1_gpu/gpu_rows.json"),read(projection.PUBLIC/"gpu_rows.json"),"pilot")
    if not locked["advance"] or any(current[k]!=locked[k] for k in current):
        raise ValueError("The prospective five-room pilot has not qualified")
    control=read(screen.LEDGER)
    candidate=read(projection.REGISTER)
    if (control["runtime"]!=candidate["runtime"] or control["evaluation"]!=candidate["evaluation"] or
            not read(projection.PUBLIC/"gpu_qualification.json")["passed"] or
            sha(projection.PUBLIC/"gpu_qualification.json")!=schedule["qualification_sha256"]):
        raise ValueError("The two workers' pinned runtime or qualification changed")
    committed(ORDER,Path(__file__),screen.LEDGER,projection.REGISTER,projection.WORKER,screen.WORKER,
              *[ROOT / p for p in set(control["pins"])|set(candidate["pins"])])
    pools=dict(control=(screen,control),candidate=(projection,candidate))
    with host_lock(),patch.object(gpu,"sha",runtime_sha):
        for p,h in control["pins"].items():
            if runtime_sha(ROOT/p)!=h:
                raise ValueError("Ordinary worker dependency changed: "+p)
        with patch.object(gpu,"MANIFEST",projection.REGISTER):
            gpu.verify_runtime(candidate)
        for pair in schedule["pairs"]:
            if args.seed and pair["seed"]!=args.seed:
                continue
            for item in pair["order"]:
                if any((base.PRIVATE/"PAUSE").exists() for base,reg in pools.values()):
                    return
                role=item["role"]
                stage,reg=pools[role]
                j,=[j for j in reg["jobs"] if j["id"]==item["id"]]
                manifest=screen.LEDGER if role=="control" else projection.REGISTER
                with patch.multiple(gpu,MANIFEST=manifest,PRIVATE=stage.PRIVATE,STUDY=stage.STUDY,PREP=screen.PACKETS,WORKER=stage.WORKER):
                    status=gpu.launch(j,reg)
                    if status in reg["evaluation"]["retry_statuses"]:
                        status=gpu.launch(j,reg)
                    if status!="completed":
                        raise RuntimeError(f"Inspect {j['id']}: {status}")
                    folder,terminal=gpu.terminal_rows(j)[-1]
                    evidence=read(folder/"model/complete.json")
                    if role=="control":
                        screen.validate_results(j,folder)
                    else:
                        if (evidence["active_counts"]!=[384]*10 or evidence["projection_policy"]["fp32_factors_reinitialized"]!=384
                                or evidence["camera_head_calls"]!=12 or evidence["provided_renderer_calls"]!=0):
                            raise ValueError("Full optimizer scope, resident storage, or cameras changed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","run"))
    p.add_argument("--seed",type=int,choices=(117,1017))
    args=p.parse_args()
    if args.action=="register":
        register()
    else:
        run(args)
