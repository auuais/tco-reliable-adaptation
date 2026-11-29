"""Independent CPU verification of both directed errors at the registered alignment."""
from pathlib import Path
import subprocess
import time
from unittest.mock import patch
from uuid import uuid4

from tco_final_ln_protocol import IMAGE,read,seal


def independent_metric(points,images,surface,mask,seed):
    import numpy as np
    import open3d as o3d
    from run_experiment import umeyama

    if points.shape!=surface.shape or mask.shape!=points.shape[:-1] or points.dtype!=np.float32:
        raise ValueError("Unexpected point-map layout")
    start=time.monotonic()
    pred=points[mask]
    target=surface[mask]
    # Fix the alignment protocol, including the exact upstream Umeyama inputs and
    # floating-point contraction. Compute both final means through Open3D's own
    # C++ distance queries, independently of the primary SciPy cKDTree evaluator.
    scale,rotation,shift=umeyama(pred.T,target.T)
    projected=scale*np.einsum("nhwj,ij->nhwi",points,rotation)+shift.T
    gt=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target))
    recon=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(projected[mask]))
    # The pinned container exposes the RNG API. Legacy CPU builds can also
    # replay this deterministic point-to-point ICP from its identity start.
    random_api=getattr(o3d.utility,"random",None)
    if random_api is not None:
        random_api.seed(seed)
    reg=o3d.pipelines.registration
    result=reg.registration_icp(recon,gt,.1,np.eye(4),reg.TransformationEstimationPointToPoint())
    recon.transform(result.transformation)
    acc=np.asarray(recon.compute_point_cloud_distance(gt))
    comp=np.asarray(gt.compute_point_cloud_distance(recon))
    if len(acc)!=int(mask.sum()) or len(comp)!=len(acc) or not np.isfinite(acc).all() or not np.isfinite(comp).all():
        raise ValueError("Independent neighbor query lost support")
    return dict(accuracy_mm=1000*float(acc.mean()),completeness_mm=1000*float(comp.mean()),
                valid_points=len(acc),emitted_points=mask.size,scoring_seconds=time.monotonic()-start,
                protocol="same Umeyama/rigid ICP; independent Open3D two-direction mean distances")


def launch(tasks, private, prepared):
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import docker_base,mount

    pending=[t for t in tasks if not (private/"scores/independent"/(t["job"]["id"]+".json")).is_file()]
    if not pending:
        return
    name="tco-frontier-verification-"+uuid4().hex[:12]
    logs=private/"scoring"/name
    config=logs/"plan.json"
    seal(config,dict(tasks=pending))
    cmd=docker_base(name)
    cmd[cmd.index("--label")+1]="tco.study=tco_frontier_v1"
    cmd[cmd.index("create")]="run"
    cmd.insert(cmd.index("run")+1,"--rm")
    cmd+=mount(config,"/plan.json")+mount(private/"cases","/cases")+mount(prepared/"model","/fresh/model")
    cmd+=mount(prepared/"reference","/fresh/reference")+mount(private/"scores","/scores",True)
    cmd+=[IMAGE,"python","-B","-u","scripts/score_tco_frontier_confirmation_independent.py"]
    with host_lock(),(logs/"stdout.log").open("xb") as log:
        try:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240+600*len(pending))
        finally:
            subprocess.run(DOCKER+["rm","-f",name],capture_output=True,timeout=30)


if __name__=="__main__":
    import score_tco_fixed_camera as original
    with patch.object(original,"metric",independent_metric):
        for task in read(Path("/plan.json"))["tasks"]:
            original.score_and_seal(task,"independent")
