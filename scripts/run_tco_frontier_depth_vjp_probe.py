"""Capture real ordinary-TCO depth cotangents and qualify the view-selective DPT backward on GPU."""
import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
import run_tco_fixed_camera as worker
from run_profiled_d0 import write_new
from tco_final_ln_protocol import read, sha
from tco_frontier_depth_vjp import TAPS, active_views, install_supported_backward, tap_list


def capture(job, packet, out):
    native_place = worker.place
    captures = []

    def place(model, path):
        native_place(model, path)
        head = model.depth_head
        original = head.forward

        def forward(aggregated_tokens_list, images, patch_start_idx, frames_chunk_size=8):
            output = original(aggregated_tokens_list, images, patch_start_idx, frames_chunk_size)
            if torch.is_grad_enabled() and any(p.requires_grad for p in output):
                if frames_chunk_size != 8 or head.training or any(p.requires_grad for p in head.parameters()):
                    raise ValueError("Expected gradient-bearing frozen native depth head")
                step = dict(images=images.detach().cpu(), taps=[aggregated_tokens_list[ix].detach().cpu() for ix in TAPS],
                            values=[p.detach().cpu() for p in output], derivatives={}, start_idx=patch_start_idx,
                            amp=torch.is_autocast_enabled("cuda"), dtype=torch.get_autocast_dtype("cuda"))
                for idx, tensor in enumerate(output):
                    def remember(g, channel=idx):
                        step["derivatives"][channel] = g.detach().cpu()
                    tensor.register_hook(remember)
                captures.append(step)
            return output
        head.forward = forward

    native_dir = out / "native"
    native_dir.mkdir()
    with patch.object(worker,"place",place), patch.dict(worker.STEPS, {"Full2":2}):
        worker.run(job, packet, native_dir)
    receipt = read(native_dir / "complete.json")
    if (len(captures) != 2 or receipt["completed_adam_updates"] != 2
            or receipt["active_counts"] != [384,384] or not all(set(p["derivatives"]) == {0,1} for p in captures)):
        raise ValueError("Missing real gradients or full optimizer updates")
    files = []
    for idx, step in enumerate(captures, 1):
        path = out / f"dpt_input_{idx}.pt"
        torch.save(step,path)
        files.append(path)
    return receipt, files


def compare(ref, test):
    # Evaluate relative distance with double reductions, keeping the replay GPU memory for DPT.
    a = ref.reshape(-1).double()
    b = test.reshape(-1).double()
    an, bn = a.norm().item(), b.norm().item()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Nonfinite signed DPT result")
    delta = a - b
    cosine = (a.dot(b).item()/(an*bn) if an and bn else float(an == bn))
    return dict(relative_l2=delta.norm().item()/max(an,1e-30), cosine=cosine, max_abs=delta.abs().max().item(),
                native_l2=an, bitwise=torch.equal(ref,test))


def replay(job, raw, files, out):
    gc.collect()
    torch.cuda.empty_cache()
    backbone = worker.base.tco_module.TCO_VGGT_LoRA.from_pretrained(worker.CHECKPOINT, enable_track=False).eval()
    head = backbone.depth_head.requires_grad_(False)
    del backbone
    head = head.cuda()
    original = head.forward
    observed = []
    install_supported_backward(head, observed.append)
    sampled = head.forward
    rows = []
    for step_no, path in enumerate(files):
        step = torch.load(path, map_location="cpu", weights_only=True)
        images = step["images"].cuda()
        ds = [step["derivatives"][i].cuda() for i in (0,1)]
        source = raw["view_permutations"][step_no][0]
        supported = active_views(ds, images)
        def trial(execute, adjoints):
            taps = [v.cuda().requires_grad_(True) for v in step["taps"]]
            with torch.enable_grad(), torch.autocast("cuda",enabled=step["amp"],dtype=step["dtype"]):
                values = execute(tap_list(taps), images, step["start_idx"])
            g = torch.autograd.grad(values, taps, grad_outputs=adjoints)
            return [v.detach().cpu() for v in values], [v.detach().cpu() for v in g]

        conditions = [("actual",ds)]
        if step_no == 0:
            conditions.append(("multiple_view_control",[g + g.roll(1, dims=1) for g in ds]))
        for kind, cot in conditions:
            ref, original_grad = trial(original,cot)
            actual, gradient = trial(sampled,cot)
            metrics = [compare(a,b) for a,b in zip(original_grad, gradient)]
            expected = active_views(cot,images)
            forward_equal = all(torch.equal(a,b) for a,b in zip(ref,actual))
            capture_equal = all(torch.equal(a,b) for a,b in zip(ref,step["values"]))
            passed = (forward_equal and capture_equal and observed[-1] == expected and (kind != "actual" or supported == [source])
                      and all(m["relative_l2"] <= 0.02 and m["cosine"] >= 0.999 for m in metrics))
            rows.append(dict(step=step_no+1, kind=kind, source=source, active=expected, forward_equal=forward_equal,
                             replay_matches_capture=capture_equal, passed=passed, taps=metrics))
        del images, ds
    write_new(out / "complete.json", dict(**job, passed=all(r["passed"] for r in rows), rows=rows,
              capture_sha256=[sha(p) for p in files], native_receipt_sha256=sha(out/"native/complete.json"),
              native_orders=raw["view_permutations"], all_lora_factors=384, rental_compute_usd=0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("job","inputs","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    job = read(args.job)
    if not (job["arm"] == "Full2" and job["steps"] == 2 and job["seed"] == 17 and job["room"] == "office/seq-02"):
        raise ValueError("Unexpected qualification case")
    try:
        initial, files = capture(job,args.inputs,args.out)
        replay(job,initial,files,args.out)
    except Exception as err:
        write_new(args.out/"failed.json", dict(message=str(err), type=type(err).__name__, rental_compute_usd=0))
        raise
