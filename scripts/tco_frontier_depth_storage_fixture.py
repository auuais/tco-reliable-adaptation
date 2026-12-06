"""Exercise full-shaped, source-selective DPT storage and native fallbacks on CPU."""
from copy import deepcopy
import sys
import torch

from tco_final_ln_protocol import ROOT,seal,sha
from tco_frontier_depth_storage import SourceTape,Slice,forecast_source,install_storage_backward,tap_list


PUBLIC=ROOT/"results/tco_frontier_v1/depth_storage"
POLICY=ROOT/"manifests/tco_frontier_depth_native_storage_v1.json"
CORE=ROOT/"scripts/tco_frontier_depth_storage.py"


def fixture(views=5):
    upstream=ROOT/"third_party/TCO/base_models/vggt"
    sys.path.insert(0,str(upstream))
    from vggt.heads.dpt_head import DPTHead
    torch.manual_seed(4417)
    torch.set_num_threads(1)
    state=torch.get_rng_state().clone()
    predicted=forecast_source(torch.device("cpu"),views)
    assert torch.equal(state,torch.get_rng_state()) and predicted==int(torch.randperm(views)[0])
    original=DPTHead(dim_in=16,features=16,out_channels=[8]*4,output_dim=2,activation="exp").eval().requires_grad_(False)
    head=deepcopy(original)
    audit=[]
    chosen=[0]
    install_storage_backward(head,audit.append,predict=lambda _:chosen[0],minimum_bytes=0,trace=True,views=views)
    images=torch.rand(1,views,3,28,42)
    taps=[torch.randn(1,views,7,16) for _ in range(4)]
    signed=(torch.randn(1,views,28,42,1),torch.randn(1,views,28,42))
    def invoke(h,tokens,gs,im,requires=(True,)*4):
        leaves=[t.detach().clone().requires_grad_(r) for t,r in zip(tokens,requires)]
        outputs=h(tap_list(leaves),im,1)
        kept=[(o,g) for o,g in zip(outputs,gs) if g is not None]
        grads=torch.autograd.grad([o for o,_ in kept],[t for t in leaves if t.requires_grad],grad_outputs=[g for _,g in kept])
        return [v.detach() for v in outputs],grads
    cases=[]
    last=views-1
    pair=[0,1] if views==3 else [1,last-1]
    scenario=[(0,[0],False,False),(last,[last],True,False),(last-2,[last],False,False),(1,pair,False,True),
              (0,[],False,False),(2,list(range(views)),False,False)]
    for i,(guess,active,conf_only,partial) in enumerate(scenario):
        chosen[0]=guess
        gradouts=[torch.zeros_like(z) for z in signed]
        for out,sign in zip(gradouts,signed):
            out[:,active]=sign[:,active]
        if conf_only:
            gradouts[0]=None
        train=(True,False,True,False) if partial else (True,)*4
        a,ga=invoke(original,taps,gradouts,images,train)
        b,gb=invoke(head,taps,gradouts,images,train)
        path="zero" if not active else "compressed" if active==[guess] else "dense_fallback"
        assert audit[-1]["path"]==path and audit[-1]["actual"]==active and audit[-1]["packed_saves"]>0
        assert all(torch.equal(x,y) for x,y in zip(a,b))
        if path=="compressed":
            assert audit[-1]["native_unpacks"]>0
        error=[]
        for x,y in zip(ga,gb):
            torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
            error.append(dict(bitwise=torch.equal(x,y),max_abs=float((x-y).abs().max())))
        cases.append(dict(which=i,confidence_only=conf_only,partial_taps=partial,stats=audit[-1],tap_gradients=error))
    x=torch.randn(views,4,3,6).to(memory_format=torch.channels_last)
    channel_first=images[0,0]
    protected_rgb=images[0,0].clone()
    tape=SourceTape(last,[x,images,protected_rgb],0,False,views=views)
    assert not isinstance(tape.pack(images),Slice)
    assert not isinstance(tape.pack(channel_first),Slice) and not isinstance(tape.pack(protected_rgb),Slice)
    assert not isinstance(tape.pack(x.detach()),Slice) and not isinstance(tape.pack(x[...,1:]),Slice)
    y=x.clone()
    saved=tape.pack(y)
    assert isinstance(saved,Slice) and tape.pack(y) is saved
    assert not isinstance(tape.pack(y.expand(2,*y.shape)),Slice) and not isinstance(tape.pack(y[:, :, :, ::2]),Slice)
    restored=tape.unpack(saved)
    assert restored.stride()==y.stride() and torch.equal(y[last],restored[last]) and restored[:last].count_nonzero()==0
    # In each guard compare ordinary outputs and check that the compact observer never ran.
    n=len(audit)
    for mode in ("training","trainable_parameter","image_grad","two_views","no_grad","chunk"):
        imgs=images.detach().requires_grad_(mode=="image_grad")
        ts=[t.detach().requires_grad_(True) for t in taps]
        if mode=="two_views":
            imgs=imgs[:,:2]
            ts=[t[:,:2] for t in ts]
        if mode=="training":
            head.train()
        elif mode=="trainable_parameter":
            head.norm.weight.requires_grad_(True)
        with torch.set_grad_enabled(mode!="no_grad"):
            args=(tap_list(ts),imgs,1,2 if mode=="chunk" else 8)
            vals=head(*args)
            ref=original(*args)
            assert all(torch.equal(a,b) for a,b in zip(vals,ref))
            if mode!="no_grad":
                torch.autograd.grad(vals[0].sum(),ts,allow_unused=True)
        head.eval().requires_grad_(False)
    assert len(audit)==n
    return dict(passed=True,policy_sha256=sha(POLICY),worker_sha256=sha(CORE),cpu_torch=torch.__version__,
                actual_dpt_sha256=sha(upstream/"vggt/heads/dpt_head.py"),cases=cases,predicted_without_consuming_rng=True,
                protected_alias_and_strides_verified=True,guards_checked=6,rental_compute_usd=0)


if __name__=="__main__":
    result=fixture()
    seal(PUBLIC/"cpu_qualification.json",result)
    print("CPU signed cases:",[(r["stats"]["path"],[g["max_abs"] for g in r["tap_gradients"]]) for r in result["cases"]])
