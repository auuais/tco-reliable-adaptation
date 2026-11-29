"""Replay captured real cotangents on full five-view native GPU kernels."""
import gc
from pathlib import Path
import time
import torch

import run_tco_fixed_camera as worker
from run_tco_frontier_depth_vjp_probe import compare
from tco_final_ln_protocol import read,seal,sha
from tco_frontier_depth_storage import active_views,install_storage_backward,tap_list


def trial(execute,step,images,adjoints):
    gc.collect()
    torch.cuda.empty_cache()
    taps=[v.cuda().requires_grad_(True) for v in step["taps"]]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    with torch.enable_grad(),torch.autocast("cuda",enabled=step["amp"],dtype=step["dtype"]):
        outputs=execute(tap_list(taps),images,step["start_idx"])
    saved=torch.cuda.memory_allocated()
    g=torch.autograd.grad(outputs,taps,grad_outputs=adjoints)
    torch.cuda.synchronize()
    cost=dict(end_forward_gpu_bytes=saved,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
              vjp_forward_backward_seconds=time.monotonic()-start)
    return [v.detach().cpu() for v in outputs],[v.detach().cpu() for v in g],cost


def replay(reg):
    torch.cuda.set_per_process_memory_fraction(.875)
    name=torch.cuda.get_device_name()
    if name!="NVIDIA GeForce RTX 3080":
        raise ValueError("Expected local RTX 3080")
    torch.set_num_threads(3)
    model=worker.base.tco_module.TCO_VGGT_LoRA.from_pretrained(worker.CHECKPOINT,enable_track=False).eval()
    head=model.depth_head.requires_grad_(False)
    del model
    head=head.cuda()
    native=head.forward
    audit=[]
    forecast=[None]
    install_storage_backward(head,audit.append,predict=lambda _:forecast[0],trace=True)
    rows=[]
    for update in (1,2):
        f=Path(f"/captures/dpt_input_{update}.pt")
        if sha(f)!=reg["capture_sha256"][update-1]:
            raise ValueError("Captured Office VJP changed")
        step=torch.load(f,map_location="cpu",weights_only=True)
        images=step["images"].cuda()
        ds=[step["derivatives"][i].cuda() for i in (0,1)]
        want=reg["renderer_sources"][update-1]
        if active_views(ds,images)!=[want]:
            raise ValueError("Native capture lacks expected single source")
        groups=[("actual",ds,want)]
        if update==1:
            groups.extend([("wrong_source",ds,(want+1)%5),
                           ("multiple_view",[v+v.roll(1,dims=1) for v in ds],want),
                           ("zero",[torch.zeros_like(v) for v in ds],want)])
        for mode,grad,guess in groups:
            forecast[0]=guess
            pred,g0,baseline=trial(native,step,images,grad)
            native_again,gr,repeat_cost=trial(native,step,images,grad)
            actual,gt,compact_cost=trial(head.forward,step,images,grad)
            signs=[compare(a,b) for a,b in zip(g0,gt)]
            repeat=[compare(a,b) for a,b in zip(g0,gr)]
            exact=all(torch.equal(a,b) and torch.equal(a,c) and torch.equal(a,d)
                      for a,b,c,d in zip(pred,native_again,actual,step["values"]))
            expected="compressed" if mode=="actual" else "zero" if mode=="zero" else "dense_fallback"
            record=audit[-1]
            passed=(exact and record["path"]==expected and record["actual"]==active_views(grad,images)
                    and record["allocated_slice_bytes"] < record["distinct_candidate_storage_bytes"] and
                    all(d["relative_l2"]<=.02 and d["cosine"]>=.999 for d in signs+repeat))
            rows.append(dict(update=update,condition=mode,forecast=guess,exact_primal_and_capture=exact,
                        taps=signs,native_repeat=repeat,tape=record,passed=passed,native_cost=baseline,
                        repeat_cost=repeat_cost,compact_cost=compact_cost))
            print(update,mode,expected,passed,[(round(m["relative_l2"],8),round(m["cosine"],8)) for m in signs],flush=True)
    seal(Path("/result/qualification.json"),dict(study=reg["study"],passed=all(r["passed"] for r in rows),rows=rows,
         device=name,cap_mib=8960,capture_sha256=reg["capture_sha256"],registration_sha256=sha(Path("/registration.json")),
         cuda=torch.version.cuda,torch_version=torch.__version__,rental_compute_usd=0))


if __name__=="__main__":
    replay(read(Path("/registration.json")))
