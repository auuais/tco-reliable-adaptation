"""Estimate the scale between two camera rigs from absolute inter-camera distance residuals."""
from pathlib import Path
import numpy as np
from tco_frontier_components import camera_centres


def solve(own, supplied):
    i,j = np.triu_indices(len(own),1)
    def distances(poses):
        xyz = camera_centres(np.asarray(poses,dtype=np.float64))
        return np.linalg.norm(xyz[i]-xyz[j],axis=1)
    b,d = distances(own),distances(supplied)
    ok = (b>1e-6)&(d>1e-6)&np.isfinite(b)&np.isfinite(d)
    if int(ok.sum()) < 2:
        raise ValueError("Unobservable camera scale")
    b,d = b[ok],d[ok]
    ratio = d/b
    order = np.argsort(ratio,kind="stable")
    w = np.cumsum(b[order])
    half = w[-1]/2
    k = int(np.searchsorted(w,half))
    l1 = ratio[order[k]]
    if w[k] == half:
        l1 = (l1+ratio[order[k+1]])/2
    l2 = np.dot(b,d)/np.dot(b,b)
    return dict(l1=float(l1),l2=float(l2),median=float(np.median(ratio)),predicted=b.tolist(),supplied=d.tolist())


def verify_math():
    e = np.tile(np.eye(4), (5,1,1))
    e[:,:3,3] = [[0,0,0],[1,0,1],[2,3,2],[4,2,0],[6,1,3]]
    prior = e.copy()
    prior[:,:3,3] = e[:,:3,3]*3.25 + [0.7,-1.3,1.8]
    result = solve(e,prior)
    np.testing.assert_allclose([result[k] for k in ("l1","l2","median")],3.25,rtol=1e-12)
    prior[1,0,3] += 2
    r = solve(e,prior)
    b,d = np.array(r["predicted"]),np.array(r["supplied"])
    candidates = np.r_[d/b,r["l1"],r["l2"]]
    losses = np.abs(b[None,:]*candidates[:,None]-d)
    np.testing.assert_allclose(np.min(losses.sum(1)),np.abs(b*r["l1"]-d).sum())
    if (np.square(b*r["l2"]-d).sum() > np.square(losses).sum(1).min()+1e-12):
        raise ValueError("Incorrect least squares optimum")


def generate(job):
    import torch
    import run_experiment
    from utils.geometry import unproject_depth_to_world_points_torch
    from tco_final_ln_protocol import read,seal,sha
    from tco_fixed_camera_archive_worker import check,get_model,packet_signature,save_points
    from tco_one_percent_geometry import scene_scale
    check(not Path("/reference").exists() and not torch.cuda.is_available(),"Need isolated CPU generation")
    folder=Path("/points")/job["group"]
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/"prediction.json"
    rgb,cal,supplied=get_model(job["slug"],job["model_file_sha256"],job["input_sha256"])
    source=Path("/sources")/(job["source"]["file_sha256"]+".npz")
    check(sha(source)==job["source"]["file_sha256"],"Wrong depth file")
    if f.exists():
        check(read(f)["source"]==job["source"] and read(f)["input_sha256"]==job["input_sha256"],"Stale gauge")
        return
    with np.load(source,allow_pickle=False) as z:
        fields=dict(z)
    check(packet_signature(fields)==job["source"]["array_sha256"],"Wrong named prediction")
    own=fields["extrinsics"][0]
    k=torch.from_numpy(cal).float()
    rig=torch.from_numpy(supplied).float()
    if rig.shape[-2]==3:
        h=torch.zeros((len(rig),1,4))
        h[:,:,3]=1
        rig=torch.cat((rig,h),dim=1)
    receipt=solve(own,supplied)
    ordinary,fit=scene_scale(rig,torch.from_numpy(own))
    values={key:torch.tensor(receipt[key],dtype=torch.float32) for key in ("l1","l2")}
    if job["check_endpoint"]:
        values["supplied_check"]=ordinary
    hashes={}
    for name,s in values.items():
        z=torch.from_numpy(fields["depth"]).float()*s
        p=unproject_depth_to_world_points_torch(z,rig[None],k[None])[0].numpy()
        check(p.shape==(5,*rgb.shape[-2:],3),"Changed emitted support")
        hashes[name]=save_points(folder/(name+".npy"),p)
    seal(f,dict(group=job["group"],input_sha256=job["input_sha256"],source=job["source"],fit=receipt,
                original_scale=fit,scores_input_hashes=hashes))


if __name__=="__main__":
    import argparse
    from tco_final_ln_protocol import read
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("test","generate","score"))
    stage=p.parse_args().stage
    verify_math()
    if stage!="test":
        from tco_fixed_camera_archive_worker import score
        jobs=read("/plan.json")["jobs"]
        for index,job in enumerate(jobs,1):
            (generate if stage=="generate" else score)(job)
            print(f"{stage} {index}/{len(jobs)} {job['group']}",flush=True)
