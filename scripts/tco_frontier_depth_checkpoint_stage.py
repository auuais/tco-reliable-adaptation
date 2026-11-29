"""Register and run a conditional native dense depth checkpoint comparator after storage promotion."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import score_tco_fixed_camera as scoring
from run_profiled_d1_local import host_lock
from score_tco_frontier_low_cpu import launch_low_cpu
from tco_frontier_depth_storage_clean import quiescent
import tco_frontier_depth_storage_stage as storage
from tco_frontier_depth_storage_stage import ROOT,first,gpu,committed,read,seal,sha


STUDY="tco_frontier_depth_checkpoint_control_v1"
REGISTER=ROOT/"manifests"/(STUDY+".json")
PRIVATE=storage.PRIVATE.parent/"depth_checkpoint_control"
PUBLIC=first.PUBLIC/"depth_checkpoint_control"
WORKER=ROOT/"scripts/run_tco_frontier_depth_checkpoint.py"
FIXTURE=ROOT/"results/tco_full40_recompute_v1/qualification.json"
ARMS={"DepthCheckpoint10":"Storage10","PackedDepthCheckpoint10":"PackedStorage10"}


def register():
    orig=storage.verify()
    src=read(FIXTURE)
    if not src["qualified"] or "8" not in src["fixture"]["chunks"]:
        raise ValueError("Frozen native-size depth checkpoint fixture missing")
    controls={v:k for k,v in ARMS.items()}
    jobs=[]
    for s in orig["jobs"]:
        if s["batch"]=="pilot":
            a=controls[s["arm"]]
            jobs.append(dict(s,arm=a,id=f'dck_{s["slug"]}_{s["seed"]}_{a}'))
    deps=(WORKER,Path(__file__),ROOT/"scripts/tco_full40_recompute.py",ROOT/"scripts/tco_frontier_projection.py",
          ROOT/"scripts/run_tco_fixed_camera.py",ROOT/"scripts/run_tco_fixed_camera_local.py",ROOT/"scripts/score_tco_fixed_camera.py")
    seal(REGISTER,dict(study=STUDY,design="Five views, seed 17, ten actual full-scope optimizer updates, native depth chunk size eight yielding one batch of five. Compare checkpointed vanilla and checkpointed packed frozen projections against their respective source-storage deployments and ordinary controls. All eight camera/geometry readouts are measured on the same packets. The older dense native checkpoint implementation is reused unchanged.",
         gate="Each checkpoint arm runs only when its corresponding previously registered native-storage arm passes the signed Office/Courtyard point quality and real-resource gate. Pre-existing nomination/confirmation and candidate screening work has GPU priority. This engineering control cannot select a nominee or change the storage promotion decision.",
         endpoints="Ground-truth accuracy/completeness in mm, same-readout and released native geometry; scene/cold times with allocator retries; peak allocated and reserved bytes; exact call count for one full-five-view recomputation at each of ten updates. Report each case and paired differences separately per packing treatment.",
         conditions=ARMS,jobs=jobs,signed_storage_replay_sha256=sha(storage.QUAL),storage_registration_sha256=sha(storage.REGISTER),
         original_checkpoint_fixture_sha256=sha(FIXTURE),runtime=orig["runtime"],evaluation=orig["evaluation"],
         pins={p.relative_to(ROOT).as_posix():sha(p) for p in deps},rental_compute_usd=0))


def verify():
    r=read(REGISTER)
    committed(REGISTER,FIXTURE,storage.QUAL,storage.REGISTER,*[ROOT/k for k in r["pins"]])
    if (any(sha(ROOT/k)!=v for k,v in r["pins"].items()) or sha(storage.REGISTER)!=r["storage_registration_sha256"] or
            sha(FIXTURE)!=r["original_checkpoint_fixture_sha256"] or sha(storage.QUAL)!=r["signed_storage_replay_sha256"]):
        raise ValueError("Conditional checkpoint control changed")
    return r


def run(reg,room=None):
    gate=storage.PUBLIC/"pilot_decision.json"
    committed(gate)
    decision=read(gate)
    if decision["registration_sha256"]!=sha(storage.REGISTER):
        raise ValueError("Expected registered storage pilot decision")
    with host_lock(),patch.multiple(gpu,MANIFEST=REGISTER,PRIVATE=PRIVATE,STUDY=STUDY,PREP=first.PACKETS,WORKER=WORKER):
        gpu.verify_runtime(reg)
        for j in reg["jobs"]:
            if (PRIVATE/"PAUSE").exists():
                break
            if not decision["methods"][ARMS[j["arm"]]]["advance"] or room and room!=j["room"]:
                continue
            prev=gpu.terminal_rows(j)
            if prev and prev[-1][1]["status"]=="completed":
                continue
            for i in range(len(prev),reg["evaluation"]["max_attempts"]):
                state=quiescent()
                seal(PRIVATE/"quiet"/(j["id"]+f"_{i+1}.json"),dict(state,registration_sha256=sha(REGISTER),gate_sha256=sha(gate)))
                status=gpu.launch(j,reg)
                if status not in reg["evaluation"]["retry_statuses"]:
                    break
            if gpu.terminal_rows(j)[-1][1]["status"]!="completed":
                raise RuntimeError("Inspect failed diagnostic checkpoint: "+j["id"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","verify","run","score"))
    p.add_argument("--room",choices=("office/seq-02","courtyard"))
    opt=p.parse_args()
    if opt.action=="register":
        register()
    else:
        reg=verify()
        if opt.action=="run":
            run(reg,opt.room)
        elif opt.action=="score":
            launch=partial(launch_low_cpu,private=PRIVATE,prepared=first.PACKETS)
            with patch.object(gpu,"PRIVATE",PRIVATE),patch.multiple(scoring,MANIFEST=REGISTER,PRIVATE=PRIVATE,PUBLIC=PUBLIC,
                            STUDY=STUDY,PREP=first.PACKETS,launch=launch):
                scoring.release()
