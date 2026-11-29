"""Audit released depth and RGB-only publisher tracks across five exposed camera packets."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import os
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np

from tco_final_ln_protocol import ROOT, read, seal, sha


POLICY=ROOT/"manifests/tco_reference_camera_consistency_v1.json"
INVENTORY=ROOT/"results/tco_fixed_camera_cache10_v1/archive_inventory.json"
PACKETS=ROOT/"reports/tco_fixed_camera_cache10_v1/archive/packets"
DEST=ROOT/"results/tco_frontier_v1/reference_camera/consistency.json"


def quant(x,p):
    return float(np.quantile(x,p)) if len(x) else None


def plane_z(world,R,t):
    # The loader constructs world = (camera - t) @ R (row points). Undo that
    # exact construction to recover measured target z even for rounded rotations.
    return world @ np.linalg.inv(R)[:,2]+t[2]


def stats(d,z):
    if not len(z):
        return dict(n=0)
    rel=np.abs(d)/z
    tau=np.maximum(.03,.01*z)
    return dict(n=len(z),med_signed_mm=quant(d*1000,.5),med_abs_mm=quant(np.abs(d)*1000,.5),
        p90_abs_mm=quant(np.abs(d)*1000,.9),median_abs_relative_percent=quant(100*rel,.5),
        agreement_1pct=float(np.mean(rel<=.01)),agreement_5pct=float(np.mean(rel<=.05)),
        possibly_occluded=int((d>tau).sum()),source_in_front=int((d < -tau).sum()),
        near_surface=int((np.abs(d)<=tau).sum()),med_abs_mm_excluding_behind=quant(np.abs(d[d<=tau])*1000,.5))


def depth_check(points,valid,extr,K,limit,seed):
    S,H,W=valid.shape
    geometry=[]; pooled_d=[]; pooled_z=[]; all_self=[]
    for a in range(S):
        candidates=np.flatnonzero(valid[a])
        idx=np.random.default_rng(seed+a).choice(candidates,size=min(limit,len(candidates)),replace=False)
        v,u=np.divmod(idx,W)
        world=points[a,v,u].astype(np.float64)
        for b in range(S):
            R,t=extr[b,:,:3],extr[b,:,3]
            q=world@R.T+t
            proj=q@K[b].T
            pos=q[:,2]>1e-6
            uv=np.zeros_like(proj[:,:2])
            uv[pos]=proj[pos,:2]/proj[pos,2,None]
            if b==a:
                all_self.append(np.linalg.norm(uv-np.stack([u,v],axis=-1),axis=1))
                continue
            xy=np.rint(uv).astype(np.int64)
            x,y=xy.T
            inside=pos & (x>=0) & (x<W) & (y>=0) & (y<H)
            loc=np.flatnonzero(inside)
            ids=loc[valid[b,y[loc],x[loc]]]
            target_z=plane_z(points[b,y[ids],x[ids]],R,t)
            if not np.all(np.isfinite(target_z) & (target_z>1e-4)):
                raise ValueError("Reference mask includes an invalid recovered axial depth")
            d=q[ids,2]-target_z
            pooled_d.append(d);pool=stats(d,target_z);pooled_z.append(target_z)
            geometry.append(dict(source=a,target=b,sampled=len(world),in_front=int(pos.sum()),in_bounds=int(inside.sum()),**pool))
    totals={k:sum(r[k] for r in geometry) for k in ("sampled","in_front","in_bounds")}
    one=np.concatenate(all_self)
    counts=np.array([r["n"] for r in geometry])
    return dict(pairs=geometry,pooled=dict(totals,**stats(np.concatenate(pooled_d),np.concatenate(pooled_z))),
                nonempty_pairs=int((counts>0).sum()),pairs_with_at_least_30_matches=int((counts>=30).sum()),
                equal_pair_median_of_median_abs_mm=quant([r["med_abs_mm"] for r in geometry if r["n"]],.5),
                equal_pair_median_of_median_relative_pct=quant([r["median_abs_relative_percent"] for r in geometry if r["n"]],.5),
                same_view_roundtrip_median_px=quant(one,.5),same_view_roundtrip_max_px=float(one.max()))


def cross(v):
    x,y,z=v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def relative_geometry(ea,eb,yaw=False):
    r=eb[:,:3]@np.linalg.inv(ea[:,:3])
    t=eb[:,3]-r@ea[:,3]
    if yaw:
        theta=np.radians(5)
        perturb=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
        r,t=perturb@r,perturb@t
    return cross(t)@r


def sampson(x,y,ea,eb,ka,kb,yaw=False):
    F=np.linalg.inv(kb).T@relative_geometry(ea,eb,yaw)@np.linalg.inv(ka)
    F/=np.linalg.norm(F)
    fa,fb=x@F.T,y@F
    denominator=np.sum(fa[:,:2]**2+fb[:,:2]**2,axis=1)
    if np.any(denominator<=0):
        raise ValueError("Undefined epipolar distance")
    return np.abs(np.sum(y*fa,axis=1))/np.sqrt(denominator)


def extrinsic(q,t):
    w,x,y,z=q
    return np.c_[np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                          [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                          [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]),t]


def catalog(raw,names):
    poses={};tracks={}
    with (raw/"images.txt").open(encoding="ascii") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            h=line.split()
            observed=next(f)
            name=Path(h[9]).name
            if name not in names:
                continue
            poses[name]=(int(h[8]),extrinsic(np.array(h[1:5],float),np.array(h[5:8],float)))
            q=np.fromstring(observed,sep=" ",dtype=np.float64).reshape(-1,3)
            counts=Counter(q[:,2].astype(np.int64))
            tracks[name]={int(pid):np.array([x,y,1.]) for x,y,pid in q if pid>=0 and counts[int(pid)]==1}
    cameras={}
    for line in (raw/"cameras.txt").read_text(encoding="ascii").splitlines():
        if line.strip() and not line.startswith("#"):
            ID,model,W,H,fx,fy,cx,cy=line.split()
            if model!="PINHOLE":
                raise ValueError("Expected undistorted cameras")
            cameras[int(ID)]=(int(W),int(H),np.array([[float(fx),0,float(cx)],[0,float(fy),float(cy)],[0,0,1]]))
    return poses,cameras,tracks


def track_stats(v):
    return dict(n=len(v),median_px=quant(v,.5),p90_px=quant(v,.9),within_1px=float(np.mean(v<=1)) if len(v) else None)


def eth_tracks(data_dir,room,names,extr,K,raster,seed,limit):
    raw=data_dir/"preparation/tco_one_percent_eth3d/raw"/room/room/"dslr_calibration_undistorted"
    poses,cams,tracks=catalog(raw,set(names))
    mapped=[];axes=[];details=[]
    for v,name in enumerate(names):
        ID,e=poses[name];w,h,k=cams[ID];sy,sx=np.asarray(raster)/[h,w]
        scale=max(sx,sy)
        reproduced=scale*k.copy();reproduced[2]=[0,0,1];reproduced[:2,2]+=(scale-1)*.5
        if not np.allclose(e,extr[v],rtol=1e-6,atol=2e-6) or not np.allclose(K[v],reproduced,rtol=1e-6,atol=2e-5):
            raise ValueError("Packet cameras differ from publisher data plus released image preprocessing: "+name)
        # COLMAP uses the upper-left corner as zero. Resized array pixel centers are integers.
        M=np.array([[sx,0,-.5],[0,sy,-.5],[0,0,1]])
        axes.append(M@k)
        mapped.append({i:M@xy for i,xy in tracks[name].items()})
        details.append(dict(file=name,native_wh=[w,h],sx=float(sx),sy=float(sy),
            released_k_minus_axis_pinhole_px=[float(K[v][a,b]-axes[-1][a,b]) for a,b in ((0,0),(1,1),(0,2),(1,2))],
            observed_tracks=len(tracks[name])))
    totals={k:[] for k in ("packet","axis_corner_corrected","packet_target_yaw_plus5deg")}; pairs=[]
    for a,b in combinations(range(len(names)),2):
        common=sorted(mapped[a].keys()&mapped[b].keys())
        ids=np.random.default_rng(seed+10*a+b).choice(common,size=min(limit,len(common)),replace=False)
        p={}
        if len(ids):
            x=np.stack([mapped[a][i] for i in ids]);y=np.stack([mapped[b][i] for i in ids])
        for label,ks,yaw in (("packet",K,False),("axis_corner_corrected",axes,False),("packet_target_yaw_plus5deg",K,True)):
            s=sampson(x,y,extr[a],extr[b],ks[a],ks[b],yaw) if len(ids) else np.array([])
            totals[label].append(s);p[label]=track_stats(s)
        pairs.append(dict(a=a,b=b,all_shared_tracks=len(common),used=len(ids),errors=p))
    return dict(frames=details,pairs=pairs,pooled={k:track_stats(np.concatenate(v)) for k,v in totals.items()},
        equal_pair_median_px={k:quant([p["errors"][k]["median_px"] for p in pairs if p["used"]],.5) for k in totals},
        nonempty_pairs=sum(p["used"]>0 for p in pairs),sources_sha256={n:sha(raw/n) for n in ("images.txt","cameras.txt")})


def run(data_dir):
    design=read(POLICY); inv=read(INVENTORY)
    rooms={}
    for room in design["rooms"]:
        entry,=[r for r in inv["rooms"] if r["room"]==room]
        name=entry["slug"]+".npz"
        model,ref=PACKETS/"model"/name,PACKETS/"reference"/name
        if sha(model)!=entry["model_file_sha256"] or sha(ref)!=entry["reference_file_sha256"]:
            raise ValueError("Archive hash differs in "+room)
        with np.load(model,allow_pickle=False) as p,np.load(ref,allow_pickle=False) as q:
            e,k=np.asarray(p["extrs"],dtype=np.float64),np.asarray(p["intrs"],dtype=np.float64)
            points,valid=q["pointclouds"],q["valid_mask"]
        if len(e)!=5 or points.shape!=(*valid.shape,3) or valid.sum()!=entry["valid_points"]:
            raise ValueError("Wrong scoring support")
        item=dict(frames=entry["frames"],raster=entry["raster"],model_packet_sha256=sha(model),reference_packet_sha256=sha(ref),
            valid_per_frame=valid.sum(axis=(1,2)).tolist(),valid_fraction_per_frame=valid.mean(axis=(1,2)).tolist(),
            orthogonality_residual_frobenius=[float(np.linalg.norm(r[:,:3]@r[:,:3].T-np.eye(3))) for r in e],
            depth=depth_check(points,valid,e,k,design["source_pixels_per_frame"],design["sampling_seed"]))
        if entry["dataset"]=="eth3d":
            files=sorted(p.name for p in (data_dir/"data/eth3d"/room/"images/custom_undistorted").glob("*.JPG"))
            names=[files[n] for n in entry["frames"]]
            item["publisher_rgb_tracks"]=eth_tracks(data_dir,room,names,e,k,entry["raster"],design["sampling_seed"],
                                                   design["source_pixels_per_frame"])
        else:
            records=[]
            for n,E in zip(entry["frames"],e):
                p=data_dir/"data/7scenes"/room/f"frame-{n:06d}.pose.txt"
                raw=np.loadtxt(p)
                wanted=np.c_[raw[:3,:3].T,-raw[:3,:3].T@raw[:3,3]]
                if not np.allclose(wanted,E,rtol=1e-6,atol=2e-6):
                    raise ValueError("Different 7-Scenes pose convention")
                records.append(sha(p))
            item["source_pose_file_hashes"]=records
        rooms[room]=item
    return dict(registration_sha256=sha(POLICY),inventory_sha256=sha(INVENTORY),script_sha256=sha(Path(__file__)),
        rooms=rooms,depth_units="axial metres converted to millimetres in the report",rgb_units="processed-image pixels",
        cloud_cost_usd=0,model_predictions_read=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("E:/ResearchData/TCO"));p.add_argument("--publish",action="store_true")
    args=p.parse_args()
    if os.name=="nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
    results=run(args.data)
    if args.publish:
        seal(DEST,results)
    for room,rec in results["rooms"].items():
        print(room,rec["depth"]["pooled"],rec.get("publisher_rgb_tracks",{}).get("pooled"))
