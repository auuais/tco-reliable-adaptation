"""Audit real signed depth gradients and compare the actual VGGT DPT forward and adjoint on CPU."""
import argparse
from pathlib import Path
from tco_final_ln_protocol import ROOT, read, seal, sha


PUBLIC = ROOT / "results/tco_frontier_v1/depth_vjp"
POLICY = ROOT / "manifests/tco_frontier_depth_vjp_v1.json"


def archive():
    import numpy as np
    model = ROOT / "reports/tco_fixed_camera_cache10_v1/cases/eng_office_vjp_capture/attempt01/model"
    receipt = read(model / "complete.json")
    fixture = model / "renderer_signed_gradients.npz"
    original = ROOT / "results/tco_fixed_camera_cache10_v1/gpu_qualification.json"
    if not sha(fixture) == receipt["renderer_signed_gradients_sha256"] == read(original)["renderer_signed_gradients_sha256"]:
        raise ValueError("Wrong renderer derivative fixture")
    rows = []
    with np.load(fixture, allow_pickle=False) as packet:
        for step, order in enumerate(receipt["view_permutations"], 1):
            row = dict(step=step, sources=[order[0]], full_target_order=order, fields={})
            for name in ("depth","depth_conf"):
                values = packet[f"grad/{step}/{name}"].reshape(5,-1).astype(np.float64)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite renderer derivatives")
                row["fields"][name] = [dict(nonzero=int(np.count_nonzero(v)), l2=float(np.sqrt((v*v).sum())),
                                            lo=float(v.min()), hi=float(v.max())) for v in values]
            rows.append(row)
    return dict(policy_sha256=sha(POLICY), evidence_sha256=sha(original), actual_vjp_sha256=sha(fixture),
                case=receipt["id"], arm=receipt["arm"], rows=rows, rental_usd=0)


def fixture():
    from copy import deepcopy
    import sys
    import torch
    from tco_frontier_depth_vjp import install_supported_backward, tap_list

    upstream = ROOT / "third_party/TCO/base_models/vggt"
    sys.path.insert(0, str(upstream))
    from vggt.heads.dpt_head import DPTHead
    torch.manual_seed(9182)
    torch.set_num_threads(1)
    native = DPTHead(dim_in=16, features=16, out_channels=[8]*4, output_dim=2, activation="exp").eval().requires_grad_(False)
    fast = deepcopy(native)
    observed = []
    install_supported_backward(fast, observed.append)
    rgb = torch.rand(1,5,3,28,42)
    inputs = [torch.randn(1,5,7,16) for _ in range(4)]
    signed = (torch.randn(1,5,28,42,1), torch.randn(1,5,28,42))

    def run(head, taps, images, cot):
        taps = [x.detach().clone().requires_grad_(True) for x in taps]
        outputs = head(tap_list(taps), images, 1)
        selected = [(out,g) for out,g in zip(outputs,cot) if g is not None]
        grad = torch.autograd.grad([pair[0] for pair in selected], taps, grad_outputs=[pair[1] for pair in selected])
        return tuple(x.detach() for x in outputs), grad

    rows = []
    for order, active, conf_only in (([0,1,2,3,4],[0],False), ([0,1,2,3,4],[4],True),
                                     ([2,3,4,0,1],[2],False), ([0,1,2,3,4],[],False),
                                     ([0,1,2,3,4],[1,3],False), ([0,1,2,3,4],list(range(5)),False)):
        v = [t[:,order] for t in inputs]
        cot = [torch.zeros_like(t) for t in signed]
        for g, initial in zip(cot, signed):
            g[:,active] = initial[:,active]
        if conf_only:
            cot[0] = None
        a, ga = run(native,v,rgb[:,order],cot)
        b, gb = run(fast,v,rgb[:,order],cot)
        if not all(torch.equal(x,y) for x,y in zip(a,b)) or observed[-1] != active:
            raise ValueError("Changed native forward or wrong derivative support")
        delta = []
        for ref, test in zip(ga,gb):
            torch.testing.assert_close(test,ref,rtol=1e-5,atol=1e-6)
            err = (test.double()-ref.double())
            delta.append(dict(max_abs=err.abs().max().item(), relative_l2=(err.norm()/ref.double().norm().clamp_min(1e-18)).item()))
        rows.append(dict(view_order=order, actual_support=active, confidence_only=conf_only, equal_forward=True, taps=delta))
    return dict(policy_sha256=sha(POLICY), actual_dpt_sha256=sha(upstream/"vggt/heads/dpt_head.py"),
                worker_sha256=sha(ROOT/"scripts/tco_frontier_depth_vjp.py"), passed=True, fixtures=rows, rental_usd=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("archive","fixture"))
    action = p.parse_args().action
    result = archive() if action == "archive" else fixture()
    seal(PUBLIC / (action+".json"), result)
    print(result)
