"""Score the four presealed per-view RGB factors with the registered supplied-final world-cloud readout."""
import argparse
import hashlib
import os
import subprocess
from pathlib import Path

if __name__=="__main__":
    for setting in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[setting]="1"

from audit_tco_frontier_forty_axial_depth import quiet_cpu

if __name__=="__main__":
    quiet_cpu()

import numpy as np

from run_tco_frontier_frozen_depth_anchor import surface_errors, ERRORS
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
from test_tco_forty_centered_sift_depth import CASES, FACTORS, MODEL, OUT, PLAN


PUBLIC=ROOT/"results/tco_frontier_v1/forty_step"
RELEASE=PUBLIC/"pairs_07.json"
AXIAL=OUT/"axial_scores.json"
SCORER=ROOT/"scripts/run_tco_frontier_frozen_depth_anchor.py"
CODE=Path(__file__).resolve()


def check_history(path,revision):
    name=path.relative_to(ROOT).as_posix()
    original=subprocess.check_output(["git","show",revision+":"+name],cwd=ROOT)
    if hashlib.sha256(original).hexdigest()!=sha(path):
        raise ValueError(f"Changed released file {name} at {revision}")


def prepare():
    committed(RELEASE,PLAN,FACTORS,AXIAL,CODE,SCORER)
    for path,rev in ((PLAN,"01d14d9"),(FACTORS,"135df6f"),(AXIAL,"72fb08c")):
        check_history(path,rev)
    plan,fit,axial=read(PLAN),read(FACTORS),read(AXIAL)
    if (sha(PLAN)!=fit["protocol_sha256"] or sha(FACTORS)!=axial["factors_sha256"]
            or sha(RELEASE)!=plan["pins"][RELEASE.relative_to(ROOT).as_posix()]):
        raise ValueError("Surface score release or sealed correction has changed")
    rows=read(RELEASE)["rows"]
    cases=[]
    for job in plan["jobs"]:
        originals=[r for r in rows if r["room"]==job["room"] and r["seed"]==job["seed"]
                   and r["status"]=="completed" and r["readout"]=="supplied"]
        a,=[r for r in originals if r["arm"]=="Full40"]
        b,=[r for r in originals if r["id"]==job["id"]]
        factors,=[r for r in fit["cases"] if r["id"]==job["id"]]
        if (any(b[k]!=job[k] for k in ("frames","input_file_sha256","reference_file_sha256","predictions_sha256","model_receipt_sha256"))
            or any(a[k]!=b[k] for k in ("frames","input_sha256","reference_sha256","valid_points","emitted_points","source_order"))
            or any(factors[k]!=b[k] for k in ("room","seed","input_file_sha256"))
            or factors["source_model_sha256"]!=b["model_receipt_sha256"] or factors["prediction_sha256"]!=b["predictions_sha256"]
            or [v["frame"] for v in factors["views"]]!=job["frames"]
            or any(v["factor"]<=0 or not np.isfinite(v["factor"]) or (v["fallback"] and v["factor"]!=1) for v in factors["views"])):
            raise ValueError("Input, frozen factor, matched ordinary comparator or camera readout changed")
        cases.append((job,a,b,factors))
    if len(cases)!=4 or {(j["room"],j["seed"]) for j,*_ in cases}!={(s,t) for s in ("courtyard","electro") for t in (17,117)}:
        raise ValueError("Predeclared four-room/seed cases missing")
    return cases


def run(cases):
    outputs=[]
    for job,full,original,factors in cases:
        model=CASES/job["id"]/"attempt01/model"
        output=model/"readouts.npz"; receipt=model/"complete.json"
        model_file=MODEL/(job["room"]+".npz"); ref=MODEL.parent/"reference"/(job["room"]+".npz")
        if (sha(output)!=original["readouts_sha256"] or sha(receipt)!=original["model_receipt_sha256"]
                or sha(model_file)!=job["input_file_sha256"] or sha(ref)!=job["reference_file_sha256"]):
            raise ValueError("Archived readout, input, reference or model receipt differs")
        with np.load(output,allow_pickle=False) as o, np.load(model_file,allow_pickle=False) as m, np.load(ref,allow_pickle=False) as f:
            points=o["canonical_supplied"]
            poses=m["extrs"].astype(np.float32)
            target,mask=f["pointclouds"],f["valid_mask"]
        if (points.dtype!=np.float32 or mask.dtype!=np.bool_ or points.shape!=target.shape or mask.shape!=points.shape[:-1]
                or int(mask.sum())!=original["valid_points"] or int(mask.size)!=original["emitted_points"]):
            raise ValueError("Canonical surface layout or ground-truth coverage differs")
        centres=-np.einsum("vi,vij->vj",poses[:,:3,3],poses[:,:3,:3])[:,None,None,:]
        gains=np.asarray([v["factor"] for v in factors["views"]])
        # Scale each ray from the actual supplied camera centre without changing camera pose or the scene scale.
        changed=(centres+(points-centres)*gains[:,None,None,None]).astype(np.float32)
        for v in range(5):
            if gains[v]==1:
                changed[v]=points[v]
        base=surface_errors(points,target,mask); diff={k:abs(base[k]-original[k]) for k in ERRORS}
        if max(diff.values())>0.02:
            raise ValueError(f"Published original missed the 0.02 mm reproduction threshold for {job['id']}: {diff}")
        corrected=surface_errors(changed,target,mask)
        result=dict(id=job["id"],room=job["room"],seed=job["seed"],frames=job["frames"],valid_points=int(mask.sum()),
            factors=gains.tolist(),original=base,original_reproduction_abs_mm=diff,corrected=corrected,
            published_original={k:original[k] for k in ERRORS},published_standard={k:full[k] for k in ERRORS},
            change_pct_vs_original={k:100*(corrected[k]/base[k]-1) for k in ERRORS},
            change_pct_vs_standard={k:100*(corrected[k]/full[k]-1) for k in ERRORS},
            input_sha256=job["input_sha256"],reference_sha256=job["reference_sha256"],
            readouts_sha256=sha(output),model_receipt_sha256=sha(receipt))
        print(job["room"],job["seed"],result["original"],corrected,result["change_pct_vs_original"],flush=True)
        outputs.append(result)
    seal(OUT/"surface_scores.json",dict(scores=outputs,policy="Original supplied cameras and final global scale; model-only fixed relative view gains.",
        protocol_sha256=sha(PLAN),factors_sha256=sha(FACTORS),axial_sha256=sha(AXIAL),paired_release_sha256=sha(RELEASE),
        score_code_sha256=sha(CODE),open3d_surface_code_sha256=sha(SCORER),rental_compute_usd=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("check","run"))
    mode=parser.parse_args().stage
    cases=prepare()
    if mode=="check":
        print("Four sealed matched baseline/correction cases ready. No geometry loaded.")
    else:
        from run_profiled_d1_local import host_lock
        with host_lock():
            run(cases)
