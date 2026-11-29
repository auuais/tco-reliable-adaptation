"""Use wide-baseline image descriptors to propose points for the registered triangulation study."""
import argparse
from itertools import combinations
from unittest.mock import patch

import cv2
import numpy as np

import tco_frontier_parallax as original


def track(images, intrinsics, poses):
    cv2.setNumThreads(1)
    k, e = np.asarray(intrinsics, dtype=float), np.asarray(poses, dtype=float)
    if images.shape[:2] != (5,3) or not np.isfinite(images).all() or images.min()<0 or images.max()>1:
        raise ValueError("Expected five unit-interval RGB rasters")
    detector=cv2.SIFT_create(nfeatures=1400)
    features=[]
    for image in images:
        rgb=np.ascontiguousarray(np.rint(image.transpose(1,2,0)*255).astype(np.uint8))
        features.append(detector.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),None))
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def partners(a,b):
        return {m.queryIdx:m.trainIdx for pair in matcher.knnMatch(a,b,k=2)
                if len(pair)==2 for m,n in [pair] if m.distance < .8*n.distance}
    results={}
    h,w=images.shape[-2:]
    for i,j in combinations(range(5),2):
        ka,da=features[i]
        kb,db=features[j]
        if da is None or db is None or min(len(da),len(db))<2:
            continue
        ab,ba=partners(da,db),partners(db,da)
        keep=[(a,b) for a,b in ab.items() if ba.get(b)==a]
        if not keep:
            continue
        x=np.asarray([ka[a].pt for a,b in keep],dtype=float)
        y=np.asarray([kb[b].pt for a,b in keep],dtype=float)
        inside=np.ones(len(keep),dtype=bool)
        for a in (x,y):
            inside &= (a[:,0]>=1)&(a[:,0]<=w-2)&(a[:,1]>=1)&(a[:,1]<=h-2)
        results[i,j]=original.metric_tracks(x[inside],y[inside],k,e,i,j)
    return results


if __name__=="__main__":
    from tco_final_ln_protocol import read
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("test","generate","score"))
    stage=p.parse_args().stage
    original.verify()
    if stage!="test":
        from tco_fixed_camera_archive_worker import score
        with patch.object(original,"track",track):
            for job in read("/plan.json")["jobs"]:
                (original.generate if stage=="generate" else score)(job)
                print(stage,job["group"],flush=True)
