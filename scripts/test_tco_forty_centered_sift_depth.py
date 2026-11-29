"""Run the registered relative view-scale test on four forty-update RGB reconstruction packets."""
import argparse
import hashlib
from itertools import combinations
import os
from pathlib import Path
from unittest.mock import patch

# Set numerical library threads before importing NumPy, OpenCV or any scoring code.
if __name__ == "__main__":
    for setting in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[setting]="1"

import cv2
import numpy as np

from fixed_match_validation import sample_points
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_descriptor_gauge import original, track


PLAN=ROOT/"manifests/tco_forty_centered_sift_depth_v1.json"
OUT=ROOT/"results/tco_frontier_v1/forty_step/sift_view_scale"
CASES=ROOT/"reports/tco_frontier_v1/forty_step/cases"
MODEL=ROOT/"reports/tco_fixed_camera_cache10_v1/archive/packets/model"
INVENTORY=ROOT/"results/tco_fixed_camera_cache10_v1/archive_inventory.json"
RGB=ROOT/"results/tco_frontier_v1/camera_prior_audit/rgb_feature_consistency.json"
FACTORS=OUT/"model_only_factors.json"
CODE=Path(__file__).resolve()


def audit(plan, key):
    path=ROOT/key
    if sha(path)!=plan["pins"][key]:
        raise ValueError(f"Registered source changed: {key}")


def array_hash(*arrays):
    digest=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a,dtype="<f8")
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def packet(job):
    folder=CASES/job["id"]/"attempt01/model"
    receipt, predictions=folder/"complete.json", folder/"prediction.npz"
    if sha(receipt)!=job["model_receipt_sha256"] or sha(predictions)!=job["predictions_sha256"]:
        raise ValueError("Saved model receipt or prediction bytes differ")
    record=read(receipt)
    if any(record[k]!=job[k] for k in ("arm","id","steps","seed","room","input_sha256","input_file_sha256",
                                         "reference_file_sha256","reference_sha256","predictions_sha256","frames")):
        raise ValueError("Depth and registered room differ")
    with np.load(predictions,allow_pickle=False) as src:
        depth=src["depth"]
    if depth.shape!=(1,5,*record["raster"],1):
        raise ValueError("Unexpected axial-depth tensor layout")
    return depth[0,:,:,:,0],record


def image_pairs(job, earlier):
    path=MODEL/(job["room"]+".npz")
    if sha(path)!=job["input_file_sha256"] or earlier["model_file_sha256"]!=job["input_file_sha256"]:
        raise ValueError("Registered RGB or rig mismatch")
    raw={}
    geometry=original.metric_tracks
    def counted(x,y,k,e,i,j):
        raw[i,j]=len(x)
        return geometry(x,y,k,e,i,j)
    with np.load(path,allow_pickle=False) as src, patch.object(original,"metric_tracks",counted):
        pairs=track(src["images"],src["intrs"],src["extrs"])
    for i,j in combinations(range(5),2):
        expected,=[r for r in earlier["pairs"] if r["frames"]==[job["frames"][i],job["frames"][j]]]
        if raw.get((i,j),0)!=expected["matches"]:
            raise ValueError(f"SIFT matches differ from the released RGB-only audit for views {i},{j}")
    return pairs,raw


def relative_factors(pairs,depth,frames):
    _,h,w=depth.shape
    logs=[[] for _ in frames]; pixels=[[] for _ in frames]; partners=[[] for _ in frames]; edges=[]
    for i,j in combinations(range(5),2):
        edge=dict(indices=[i,j],frames=[frames[i],frames[j]],triangulated=0,usable=0,used=False)
        if (i,j) in pairs:
            xy,uv,z1,z2=pairs[i,j]
            edge.update(triangulated=len(xy),triangulated_coordinates_depth_sha256=array_hash(xy,uv,z1,z2))
            if len(xy):
                a,b=(sample_points(depth[v,:,:,None],pos)[:,0] for v,pos in ((i,xy),(j,uv)))
                mask=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
                count=int(mask.sum()); edge["usable"]=count
                if count>=12:
                    edge["used"]=True
                    for v,peer,z,pred,pix in ((i,j,z1,a,xy),(j,i,z2,b,uv)):
                        logs[v].extend(np.log(z[mask]/pred[mask]).tolist())
                        pixels[v].append(pix[mask]); partners[v].append(peer)
        edges.append(edge)
    supported=[v for v in range(5) if len(logs[v])>=12]
    centres={v:float(np.median(logs[v])) for v in supported}
    centre=float(np.median(list(centres.values()))) if len(supported)>=2 else None
    by_view=[]
    for v in range(5):
        factor=float(np.exp(centres[v]-centre)) if v in supported and centre is not None else 1.0
        occ, spots = 0,0
        if pixels[v]:
            xy=np.concatenate(pixels[v])
            grid=np.floor(4*xy/np.array([w,h])).astype(int)
            occ=len(np.unique(grid,axis=0)); spots=len(np.unique(xy,axis=0))
        by_view.append(dict(frame=frames[v],factor=factor,fallback=v not in supported or centre is None,
            median_log_reference_to_raw=centres.get(v),endpoints=len(logs[v]),unique_pixel_locations=spots,
            eligible_partners=[frames[i] for i in partners[v]],occupied_of_16_raster_tiles=occ))
    return dict(supported_views=len(supported),supported_frames=[frames[v] for v in supported],
                scene_median_log_scale=centre,views=by_view,edges=edges)


def verify():
    xy=np.column_stack((np.arange(3,27),np.full(24,5)))
    p={(i,j):(xy,xy,np.full(len(xy),6.),np.full(len(xy),6.)) for i,j in combinations(range(4),2)}
    depth=np.broadcast_to(np.array([1.,2.,4.,8.,16.])[:,None,None],(5,32,32))
    r=relative_factors(p,depth,list(range(5)))
    assert r["supported_views"]==4 and r["views"][-1]["factor"]==1
    actual=[r["views"][i]["factor"] for i in range(4)]
    assert np.allclose(np.array(actual)*depth[:4,0,0],np.sqrt(8)) and abs(np.median(np.log(actual)))<1e-12
    assert all(v["factor"]==1 for v in relative_factors({},depth,list(range(5)))["views"])
    assert r["views"][0]["endpoints"]==72 and r["views"][0]["unique_pixel_locations"]==24


def generate(plan):
    rgb=read(RGB)
    if cv2.__version__!=rgb["opencv"]:
        raise ValueError("OpenCV differs from the independent RGB feature audit")
    data=[]; cache={}
    for job in plan["jobs"]:
        room=job["room"]
        if room not in cache:
            record,=[r for r in rgb["rooms"] if r["room"]==room]
            cache[room]=image_pairs(job,record)
        pairs,raw=cache[room]
        depth,r=packet(job)
        fitted=relative_factors(pairs,depth,job["frames"])
        for edge in fitted["edges"]:
            edge["raw_sift_count"]=raw.get(tuple(edge["indices"]),0)
        data.append(dict(id=job["id"],room=room,seed=job["seed"],source_model_sha256=job["model_receipt_sha256"],
                    prediction_sha256=job["predictions_sha256"],own_final=r["final_predicted_scale"]["scale"],
                    common_starting=r["initial_scale"]["scale"],input_file_sha256=job["input_file_sha256"],**fitted))
    seal(FACTORS,dict(protocol_sha256=sha(PLAN),estimator_sha256=sha(CODE),opencv=cv2.__version__,
        inputs_used="Model RGB packet, its supplied poses and intrinsics, adapted model axial depth; historical RGB match counts serve only as a repeat check.", cases=data,rental_compute_usd=0))
    for item in data:
        print(item["room"],item["seed"],[round(v["factor"],5) for v in item["views"]],
              [v["endpoints"] for v in item["views"]], flush=True)


def summarize_subset(rows,indices):
    pred=np.concatenate([rows[i][0] for i in indices])
    corrected=np.concatenate([rows[i][1] for i in indices])
    truth=np.concatenate([rows[i][2] for i in indices])
    def metrics(p):
        return dict(mae_mm=float(np.abs(p-truth).mean()*1000),mean_absolute_relative=float(np.abs(p/truth-1).mean()))
    a,b=metrics(pred),metrics(corrected)
    return dict(samples=len(truth),original=a,corrected=b,change_percent={k:100*(b[k]/a[k]-1) for k in a})


def score(plan):
    committed(FACTORS)
    bound=read(FACTORS)
    if bound["protocol_sha256"]!=sha(PLAN) or bound["estimator_sha256"]!=sha(CODE):
        raise ValueError("Scores require the unchanged estimator and its committed model-only output")
    from audit_tco_frontier_forty_axial_depth import reference_pixels
    inventories=read(INVENTORY)["rooms"]; support={}; data=[]
    for job,case in zip(plan["jobs"],bound["cases"],strict=True):
        if case["id"]!=job["id"] or case["prediction_sha256"]!=job["predictions_sha256"]:
            raise ValueError("Factor receipt and registered prediction mismatch")
        room=job["room"]
        if room not in support:
            r,=[i for i in inventories if i["room"]==room]
            if (r["reference_file_sha256"]!=job["reference_file_sha256"] or r["input_sha256"]!=job["input_sha256"]
                    or r["frames"]!=job["frames"]):
                raise ValueError("Axial GT and model RGB packet belong to different frames")
            support[room]=reference_pixels(r)
        depth,_=packet(job); views=support[room]
        result=dict(room=room,seed=job["seed"],id=job["id"],support=[item[3] for item in views],
                    reference_file_sha256=job["reference_file_sha256"],policies={})
        for policy in ("own_final","common_starting"):
            arrays=[]
            for v,(y,x,truth,_) in enumerate(views):
                base=depth[v,y,x].astype(float)*case[policy]
                if not np.isfinite(base).all() or np.any(base<=0):
                    raise ValueError("Invalid predicted axial depth at the scored pixels")
                arrays.append((base,base*case["views"][v]["factor"],truth))
            result["policies"][policy]={group:summarize_subset(arrays,ix) for group,ix in
              (("all",list(range(5))),("first_three",[0,1,2]),("last_two",[3,4]))}
            result["policies"][policy]["frames"]={str(frame):summarize_subset(arrays,[v]) for v,frame in enumerate(job["frames"])}
        data.append(result)
    seal(OUT/"axial_scores.json",dict(protocol_sha256=sha(PLAN),factors_sha256=sha(FACTORS),worker_sha256=sha(CODE),
         cases=data, sampling="Same deterministic 2,000 valid pixels per view as the independent axial audit; identical locations within each comparison.",rental_compute_usd=0))
    for item in data:
        print(item["room"],item["seed"],item["policies"]["own_final"]["all"],flush=True)


def main():
    from audit_tco_frontier_forty_axial_depth import quiet_cpu
    quiet_cpu(); cv2.setNumThreads(1)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("check","fit","score"));mode=p.parse_args().mode
    verify()
    if mode!="check":
        committed(PLAN,CODE); plan=read(PLAN)
        for source in plan["pins"]:
            audit(plan,source)
        (generate if mode=="fit" else score)(plan)


if __name__=="__main__":
    main()
