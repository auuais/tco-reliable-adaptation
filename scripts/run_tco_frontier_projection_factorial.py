"""Full-scope FP32/direct restoration and packed/camera checkpoint counterfactuals."""
import argparse
from contextlib import ExitStack, contextmanager
import faulthandler
from pathlib import Path
from unittest.mock import patch

import run_tco_frontier_projection_model as projection
from run_profiled_d0 import write_new
from tco_courtyard_camera import install_camera
from tco_final_ln_protocol import read
from tco_frontier_projection import use_direct_restore


def run(job, packet, out):
    arm = job["arm"]
    engineering = job["batch"]=="engineering"
    if arm not in ("Full10","Direct10","Packed10","PackedDirect10","PackedCamera10"):
        raise ValueError("Unknown factorial arm")
    report={"camera_checkpoint":arm=="PackedCamera10",
            "direct_restoration":arm in ("Direct10","PackedDirect10","PackedCamera10"),
            "packed_projections":arm.startswith("Packed")}
    if engineering:
        report["camera_recomputes"] = 0

    @contextmanager
    def camera_event(label):
        if label!="camera.recompute":
            raise ValueError("Unexpected camera lifetime event")
        report["camera_recomputes"] += 1
        yield

    def record(path, data):
        if path.name=="complete.json":
            if engineering and report["camera_recomputes"] != (job["steps"] if arm=="PackedCamera10" else 0):
                raise ValueError("Unexpected camera replays")
            data=dict(data,arm=arm,factorial=report)
            if any(data.get(k)!=v for k,v in job.items()):
                raise ValueError("Job receipt does not match factorial registration")
        write_new(path,data)

    with ExitStack() as stack:
        stack.enter_context(patch.object(projection,"write_new",record))
        inner=dict(job)
        if arm=="Direct10":
            if engineering:
                import run_tco_two_track_a as native
            else:
                import run_tco_fixed_camera as native
            original_place=native.place
            def place(model,path):
                use_direct_restore(model)
                return original_place(model,path)
            stack.enter_context(patch.object(native,"place",place))
            inner["arm"]="Full10"
        if arm=="PackedCamera10":
            def install(model):
                use_direct_restore(model)
                install_camera(model,True,camera_event if engineering else None)
            stack.enter_context(patch.object(projection,"use_direct_restore",install))
            inner["arm"]="PackedDirect10"
        projection.run(inner,packet,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("job","inputs","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    j=read(args.job)
    args.out.mkdir(parents=True,exist_ok=False)
    faulthandler.dump_traceback_later(150,repeat=True)
    try:
        run(j,args.inputs,args.out)
    except Exception as exc:
        write_new(args.out/"failed.json",dict(id=j["id"],error_type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
