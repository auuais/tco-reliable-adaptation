"""Reference-isolated CPU projection, packet recovery and original CPU scoring for archived five-view TCO."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from tco_final_ln_protocol import read, seal, sha


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def packet_signature(arrays):
    import hashlib
    h=hashlib.sha256()
    for name,value in sorted(arrays.items()):
        value=np.ascontiguousarray(value)
        h.update(repr((name,value.shape,value.dtype.str)).encode())
        h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def restore():
    from prepare_tco_two_track_inputs import save_packet
    from run_tco_one_percent import load_case
    import torch
    check(not torch.cuda.is_available(),"Packet recovery must be CPU only")
    rows=[]
    for job in read("/plan.json")["rooms"]:
        slug=job["slug"]
        names=("model","reference")
        pair=[Path("/restored")/n/(slug+".npz") for n in names]
        if all(p.is_file() for p in pair):
            arrays=[]
            for p in pair:
                with np.load(p,allow_pickle=False) as z:
                    arrays.append({k:z[k] for k in z.files})
            src="prepared"
        else:
            with tempfile.TemporaryDirectory() as tmp:
                supplied,truth=load_case(dict(scene=job["room"],dataset=job["dataset"],frames=job["frames"],
                                              phase="confirmation"),Path(tmp),518)
            arrays=[dict(images=supplied["images"].numpy(),extrs=supplied["extrs"],intrs=supplied["intrs"]),
                    dict(pointclouds=truth["pointclouds"],valid_mask=truth["valid_mask"])]
            src="historical loader"
        m,t=arrays
        check(set(m)=={"images","extrs","intrs"} and set(t)=={"pointclouds","valid_mask"},"Unexpected packet fields")
        check(packet_signature(dict(rgb=m["images"],poses=m["extrs"],intrinsics=m["intrs"]))==job["input_sha256"]
              and packet_signature(dict(surface=t["pointclouds"],mask=t["valid_mask"]))==job["reference_sha256"],
              "Historical input or reference signature mismatch: "+job["room"])
        h,w=m["images"].shape[-2:]
        check(m["images"].shape==(5,3,h,w) and t["pointclouds"].shape==(5,h,w,3) and t["valid_mask"].shape==(5,h,w)
              and t["valid_mask"].dtype==np.bool_ and np.isfinite(t["pointclouds"][t["valid_mask"]]).all(),
              "Bad shape or support "+slug)
        hashes=[save_packet(p,a) for p,a in zip(pair,arrays)]
        rows.append(dict(**job,model_file_sha256=hashes[0],reference_file_sha256=hashes[1],raster=[h,w],
                         valid_points=int(t["valid_mask"].sum()),emitted_points=5*h*w))
        print("Verified",slug,src,flush=True)
    seal("/restored/packets.json",dict(rooms=rows))


def save_points(path,arr):
    check(arr.dtype==np.float32 and np.isfinite(arr).all(),"Nonfinite or non-FP32 surface")
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.save(f,arr,allow_pickle=False)
    if path.exists():
        check(sha(tmp)==sha(path),"Changed partially written point output: "+path.name)
        tmp.unlink()
    else:
        tmp.replace(path)
    return sha(path)


@lru_cache(maxsize=2)
def get_model(slug,file_hash,input_hash):
    path=Path("/model")/(slug+".npz")
    check(sha(path)==file_hash,"Model file changed")
    with np.load(path,allow_pickle=False) as z:
        rgb,k,e=z["images"],z["intrs"],z["extrs"]
    check(packet_signature(dict(rgb=rgb,intrinsics=k,poses=e))==input_hash,"Model array signature differs")
    return rgb,k,e


def generate(job):
    import torch
    import run_experiment  # adds the pinned upstream geometry import location
    from tco_one_percent_geometry import scene_scale
    from utils.geometry import unproject_depth_to_world_points_torch
    check(not torch.cuda.is_available() and not Path("/reference").exists(),"Unisolated CPU generation")
    folder=Path("/points")/job["group"]
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"prediction.json"
    if receipt.exists():
        return
    rgb,k,e=get_model(job["slug"],job["model_file_sha256"],job["input_sha256"])
    k=torch.from_numpy(k).float()
    rig=torch.from_numpy(e).float()
    if rig.shape[-2]==3:
        bottom=rig.new_zeros((5,1,4));bottom[:,:,3]=1
        rig=torch.cat((rig,bottom),dim=1)
    def source(key):
        spec=job[key]
        file=Path("/sources")/(spec["file_sha256"]+".npz")
        check(sha(file)==spec["file_sha256"],"Prediction file changed")
        with np.load(file,allow_pickle=False) as z:
            vals={n:z[n] for n in z.files}
        check(packet_signature(vals)==spec["array_sha256"],"Source tensor hash differs")
        return {n:torch.from_numpy(vals[n]).float() for n in ("depth","extrinsics","intrinsics","canonical")}
    depth=source("source")
    ds,fit=scene_scale(rig,depth["extrinsics"][0])
    evidence=dict(group=job["group"],input_sha256=job["input_sha256"],source=job["source"],gauge=fit,
                  scores_input_hashes={},unobservable=ds is None)
    with torch.no_grad():
        if "cameras" in job:
            other=source("cameras")
            cs,other_fit=scene_scale(rig,other["extrinsics"][0])
            evidence.update(cameras=job["cameras"],camera_gauge=other_fit,unobservable=ds is None or cs is None)
            readouts={}
            if not evidence["unobservable"]:
                evidence["gauge_multiplier"]=float(ds/cs)
                readouts["swap"]=unproject_depth_to_world_points_torch(depth["depth"]*(ds/cs),other["extrinsics"],
                                                                      other["intrinsics"])[0].numpy()
        else:
            native=depth["canonical"].numpy()
            own=unproject_depth_to_world_points_torch(depth["depth"],depth["extrinsics"],depth["intrinsics"])[0].numpy()
            readouts={"native":native,"self":own}
            evidence["self_max_abs_coordinates"]=float(np.max(np.abs(own-native)))
            if ds is not None:
                readouts["supplied"]=unproject_depth_to_world_points_torch(depth["depth"]*ds,rig[None],k[None])[0].numpy()
    for key,points in readouts.items():
        check(points.shape==(5,*rgb.shape[-2:],3),"Incomplete generated grid")
        evidence["scores_input_hashes"][key]=save_points(folder/(key+".npy"),points)
    seal(receipt,evidence)


@lru_cache(maxsize=2)
def get_ref(slug,ref_file_hash,ref_hash,model_file_hash,input_hash):
    import torch
    file=Path("/reference")/(slug+".npz")
    check(sha(file)==ref_file_hash,"Wrong reference file")
    with np.load(file,allow_pickle=False) as z:
        truth,mask=z["pointclouds"],z["valid_mask"]
    check(packet_signature(dict(mask=mask,surface=truth))==ref_hash,"Wrong scoring surface")
    rgb,_,_=get_model(slug,model_file_hash,input_hash)
    return dict(images=torch.from_numpy(rgb),valid_mask=mask,pointclouds=truth)


def score(job):
    import torch
    from run_experiment import evaluate
    from run_tco_courtyard_camera import seed_model
    check(not torch.cuda.is_available() and not Path("/sources").exists(),"Unisolated CPU scoring")
    out=Path("/scores")/(job["group"]+".json")
    if out.exists():
        return
    folder=Path("/points")/job["group"]
    proof=read(folder/"prediction.json")
    data=get_ref(job["slug"],job["reference_file_sha256"],job["reference_sha256"],job["model_file_sha256"],job["input_sha256"])
    measurements={}
    cache={}
    for key,digest in proof["scores_input_hashes"].items():
        path=folder/(key+".npy")
        check(sha(path)==digest,"Saved point bytes changed")
        if digest in cache:
            measurements[key]=dict(cache[digest],identical_points_reused=True)
            continue
        p=np.load(path,allow_pickle=False)
        check(p.shape==data["pointclouds"].shape and p.dtype==np.float32 and np.isfinite(p).all(),"Invalid saved points")
        seed_model(job["seed"])
        start=time.perf_counter()
        with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
            m=evaluate(p,data,Path(tmp))
        check(m["protocol"]=="upstream_Umeyama_then_rigid_ICP_0.1m_then_nearest_neighbor" and
              m["valid_points"]==int(data["valid_mask"].sum())==job["valid_points"],"Wrong scorer/support")
        row=dict(accuracy_mm=1000*m["accuracy_mean_m"],completeness_mm=1000*m["completeness_mean_m"],
                 valid_points=m["valid_points"],emitted_points=int(np.prod(p.shape[:-1])),point_sha256=digest,
                 seconds=time.perf_counter()-start,identical_points_reused=False)
        check(all(np.isfinite(row[m]) and row[m]>0 for m in ("accuracy_mm","completeness_mm")),"Invalid metric")
        measurements[key]=cache[digest]=row
    seal(out,dict(group=job["group"],prediction_receipt_sha256=sha(folder/"prediction.json"),scores=measurements))


def batch(stage,workers):
    jobs=read("/plan.json")["jobs"]
    receipt=lambda j:(Path("/points")/j["group"]/"prediction.json" if stage=="generate" else Path("/scores")/(j["group"]+".json"))
    done=sum(receipt(j).exists() for j in jobs)
    remaining=iter(j for j in jobs if not receipt(j).exists())
    last=0
    jobfn=generate if stage=="generate" else score
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        pending={}
        while True:
            while len(pending)<workers and not Path("/control/PAUSE").exists():
                job=next(remaining,None)
                if job is None:
                    break
                pending[pool.submit(jobfn,job)]=job["group"]
            if not pending:
                break
            finished,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in finished:
                key=pending.pop(f)
                try:
                    f.result()
                except Exception as e:
                    raise RuntimeError(stage+" failed for "+key) from e
                done+=1
            if done==len(jobs) or done-last>=10:
                print(stage,done,"/",len(jobs),flush=True);last=done
    if Path("/control/PAUSE").exists() and done<len(jobs):
        print("Paused after completed cases",done,flush=True)
        raise SystemExit(75)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("restore","generate","score"))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.stage=="restore":
        restore()
    else:
        batch(args.stage,args.workers)
