"""Replay TCO's tangent-frame quaternion operator on signed exposed predictions."""
import argparse
import hashlib
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


POLICY = ROOT / "manifests/tco_frontier_quaternion_policy_v1.json"
PLAN = ROOT / "manifests/tco_frontier_quaternion_operator_v1.json"
PUBLISHED = ROOT / "results/tco_frontier_v1/quaternion/operator.json"
PRIVATE = ROOT / "reports/tco_frontier_v1/quaternion_operator"
ROOMS = ("fire__seq-03", "courtyard")
ARMS = ("native", "candidate")
COTS = ("gaussian", "rademacher")
REPS = 12
EXPOSED = ROOT / "results/tco_frontier_v1/scale_choice/choices.json"


def schedule(round_index):
    for offset in (0, 1):
        i = (offset + round_index) % 2
        order = ARMS if (i + round_index) % 2 == 0 else ARMS[::-1]
        yield ROOMS[i], order, COTS[(round_index // 2 + i) % 2]


def source_files():
    from tco_frontier_depth_storage_stage import PRIVATE as storage
    published = read(EXPOSED)["rows"]
    result = {}
    for name in ROOMS:
        job = f"ds_{name}_117_PackedStorage10"
        case = storage / "cases" / job
        t, = [p for p in case.glob("attempt*/terminal.json") if read(p)["status"] == "completed"]
        model = t.parent / "model"
        receipt = model / "complete.json"
        r = read(receipt)
        release, = [x for x in published if x["id"] == job]
        if (sha(receipt) != read(t)["complete_sha256"] or r["id"] != job or r["arm"] != "PackedStorage10"
                or r["seed"] != 117 or r["completed_adam_updates"] != 10 or len(r["view_permutations"]) != 10
                or r["predictions_sha256"] != release["prediction_sha256"] or r["input_sha256"] != release["input_sha256"]):
            raise ValueError("Expected the signed model receipt from the original exposed run")
        result[name] = (model / "prediction.npz", dict(id=job, sha256=r["predictions_sha256"], receipt_sha256=sha(receipt),
                            input_sha256=r["input_sha256"], final_update_permutation=r["view_permutations"][-1],
                            raster=r["raster_shape"][2:]))
    return result


def register():
    from run_tco_two_track_a_local import committed
    pins = [Path(__file__), ROOT / "scripts/tco_frontier_quaternion.py", POLICY, EXPOSED,
            ROOT / "scripts/run_tco_fixed_camera.py", ROOT / "configs/7scenes_baseline.yaml"]
    committed(*pins)
    upstream = ROOT / "third_party/TCO"
    proto = read(POLICY)["upstream"]
    origin = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    sources = {n: sha(upstream / n) for n in ("objective.py", "utils/geometry.py", "tco_loss.py", "tco_vggt_lora.py")}
    if origin != proto["git_revision"] or sources["objective.py"] != proto["objective_sha256"] or sources["utils/geometry.py"] != proto["geometry_sha256"]:
        raise ValueError("Upstream source differs from the signed policy")
    seal(PLAN, dict(
        policy_sha256=sha(POLICY), pins={p.relative_to(ROOT).as_posix(): sha(p) for p in pins},
        original_revision=origin, upstream=sources, image=IMAGE,
        cases={name: data for name, (_, data) in source_files().items()},
        input="Use saved final axial depth, predicted W2C and pixel intrinsics at the real raster. Convert W2C using upstream invert_se3. Replay upstream depth_multiview_consistency_energy under the TCO worker's outer CUDA BF16 autocast, num_view_groups=100, and its last signed five-view permutation. Intercept objective.mat_to_quat as called by its WXYZ wrapper before rasterization, record the actual dtype, strides, shape and raw matrix digest. These are final saved predictions with the last source schedule, not an instrumented optimizer step.",
        independent_geometry="At three interior pixels, independently unproject depth to (X,Y,Z), form +du and -dv central tangents, normalize their cross product, restore orthogonal v by n×u, rotate columns by predicted W2C rotation transposed. Demand max absolute matrix difference <=0.015 in BF16, <=0.003 in FP16, <=0.0002 in FP32/64, and positive determinant within 0.06 of one. Record signed axes and determinants.",
        vjp="Use a shared matrix leaf per case and the original renderer's scalar-last XYZW to WXYZ reordering. Run two synthetic dense signed WXYZ cotangents: N(0,1) and independent Rademacher signs, from seeded CPU FP32 generators 73117+case_index and 96117+case_index, cast to the native output dtype on CUDA. Differentiate w.r.t. all nine matrix entries. Record bitwise differences, finite/zero masks, max absolute differences, relative L2, and gradient cosine; a zero native gradient qualifies only with exactly zero difference. The resource gate additionally requires the policy's finite equal outputs and prohibits newly nonfinite gradients.",
        timing="One fresh 3080 process without dataset reference or checkpoint, no real renderer or adaptation. Preload both captured matrices and both cotangents. Warm each branch/cotangent pair once per case. Then collect 12 matched reference/candidate pairs per case, alternating both case order and which arm leads. Each cotangent appears in six pairs per case, three with each arm leading. Use the existing CUDA autocast context, fresh graph, original WXYZ wrapper and torch.autograd.grad. Before each call synchronize the device, reset peak allocated memory and read common live baseline. Start wall timer and CUDA event before the conversion; record end event after VJP, synchronize, stop wall timer, read absolute peak including outputs, subtract baseline. Discard output and gradient before the next measurement. Report every sample, per-case medians and common-baseline check. No timing division or speedup claim for complete TCO.",
        exact_output="Publish numerical equality and full signed-bit equality separately. A signed-zero-only difference is flagged for downstream verification and uses the original numerical gate.",
        resource_gate=read(POLICY)["operator_resource_gate"], rental_compute_usd=0))


def independent_basis(depth, intr, w2c, y, x):
    def pixel(u, v):
        z = float(depth[v, u])
        return np.array([(u-intr[0, 2])*z/intr[0, 0], (v-intr[1, 2])*z/intr[1, 1], z])
    def unit(a):
        return a / max(np.linalg.norm(a), 1e-6)
    u = unit((pixel(x+1, y) - pixel(x-1, y)) / 2)
    v = unit((pixel(x, y-1) - pixel(x, y+1)) / 2)
    n = unit(np.cross(u, v))
    return w2c[:3, :3].T @ np.stack((u, np.cross(n, u), n), axis=-1)


def capture(p, case, geometry, objective):
    import torch
    import gsplat
    if sha(p) != case["sha256"]:
        raise ValueError("Signed model prediction changed")
    with np.load(p, allow_pickle=False) as f:
        depth, extr, intr = [f[k] for k in ("depth", "extrinsics", "intrinsics")]
    if depth.shape[0:2] != (1, 5) or depth.shape[-1] != 1 or list(depth.shape[2:4]) != case["raster"]:
        raise ValueError("Unexpected saved depth shape")
    captured = {}
    class Captured(Exception):
        pass
    def intercept(world):
        captured["matrix"] = world.detach()
        captured["autocast"] = torch.is_autocast_enabled("cuda")
        captured["autocast_dtype"] = str(torch.get_autocast_dtype("cuda"))
        raise Captured()
    def permutation(size, *, device):
        if size != 5:
            raise ValueError("Objective changed the source-view contract")
        return torch.tensor(case["final_update_permutation"], device=device)
    def no_render(*args, **kwargs):
        raise ValueError("Unexpected call to actual rasterizer")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16), patch.object(objective, "mat_to_quat", intercept), \
            patch.object(torch, "randperm", permutation), patch.object(gsplat, "rasterization_2dgs", no_render):
        try:
            objective.depth_multiview_consistency_energy(
                torch.from_numpy(depth).cuda().squeeze(-1), geometry.invert_se3(torch.from_numpy(extr).cuda()),
                torch.from_numpy(intr).cuda(), num_view_groups=100)
        except Captured:
            pass
    matrix = captured.pop("matrix").requires_grad_(True)
    h, w = case["raster"]
    if list(matrix.shape) != [1, h, w, 3, 3] or not captured["autocast"]:
        raise ValueError("Unexpected renderer source support or precision context")
    source = case["final_update_permutation"][0]
    probes = []
    for y, x in ((h//2, w//2), (h//4, w//3), (2*h//3, 3*w//4)):
        ref = independent_basis(depth[0, source, :, :, 0], intr[0, source].astype(np.float64),
                                extr[0, source].astype(np.float64), y, x)
        value = matrix[0, y, x].detach().double().cpu().numpy()
        error = float(np.abs(ref - value).max())
        det = float(np.linalg.det(value))
        probes.append(dict(y=y, x=x, max_abs=error, determinant=det,
                           upstream_columns=value.tolist(), analytic_columns=ref.tolist()))
    tolerance = {torch.bfloat16: .015, torch.float16: .003, torch.float32: .0002, torch.float64: .0002}[matrix.dtype]
    return matrix, dict(**captured, input_dtype=str(matrix.dtype), shape=list(matrix.shape), strides=list(matrix.stride()),
         source_index=source, independent_pixel_checks=probes, tolerance=tolerance,
         coordinates_pass=all(c["max_abs"] <= tolerance and abs(c["determinant"]-1) <= .06 for c in probes),
         sha256=hashlib.sha256(matrix.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())


def agreement(a, b):
    import torch
    with torch.no_grad():
        a, b = a.detach(), b.detach()
        af, bf = torch.isfinite(a), torch.isfinite(b)
        valid = af & bf
        x, y = a[valid].double(), b[valid].double()
        diff = y-x
        xnorm, ynorm, dnorm = (torch.linalg.vector_norm(t).item() for t in (x, y, diff))
        unit = {torch.bfloat16:torch.int16, torch.float16:torch.int16, torch.float32:torch.int32, torch.float64:torch.int64}[a.dtype]
        return dict(dtype=str(a.dtype), entries=a.numel(), native_nonfinite=int((~af).sum()), candidate_nonfinite=int((~bf).sum()),
                    new_nonfinite=int((af & ~bf).sum()), finite_mask_equal=bool(torch.equal(af, bf)),
                    zero_mask_equal=bool(torch.equal(a == 0, b == 0)), finite_values_equal=bool(torch.equal(x, y)),
                    opposite_zero_sign_bits=int(((a == 0) & (b == 0) & (torch.signbit(a) != torch.signbit(b))).sum()),
                    bitwise_all=bool(torch.equal(a.contiguous().view(unit), b.contiguous().view(unit))),
                    max_abs=float(diff.abs().max()) if x.numel() else None, native_norm=xnorm,
                    relative_l2=dnorm/xnorm if xnorm else (0.0 if dnorm == 0 else None),
                    cosine=float(torch.dot(x, y))/(xnorm*ynorm) if xnorm and ynorm else None)


def bench(objective, method, matrix, cot, *, timed=False):
    import torch
    with patch.object(objective, "mat_to_quat", method), torch.autocast("cuda", dtype=torch.bfloat16):
        if timed:
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            # Materialize both events outside the wall timer.
            first.record()
            last.record()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            start = time.perf_counter_ns()
            first.record()
        q = objective._rotation_matrix_to_wxyz_quat(matrix)
        grad, = torch.autograd.grad(q, matrix, grad_outputs=cot)
        if not timed:
            return q.detach(), grad.detach()
        last.record()
        torch.cuda.synchronize()
        wall = (time.perf_counter_ns()-start)/1e6
        peak = torch.cuda.max_memory_allocated()
        return dict(wall_ms=wall, event_ms=first.elapsed_time(last), live_before=baseline,
                    peak_absolute=peak, peak_increment=peak-baseline)


def prepare_cases(plan, geometry, objective, methods):
    import torch
    cases, checks = {}, {}
    for i, room in enumerate(ROOMS):
        m, recorded = capture(Path("/models") / (room + ".npz"), plan["cases"][room], geometry, objective)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            probe = objective._rotation_matrix_to_wxyz_quat(m)
        shape, dtype = probe.shape, probe.dtype
        del probe
        gaussian = torch.randn(shape, generator=torch.Generator().manual_seed(73117+i), dtype=torch.float32)
        signs = 2*torch.randint(0, 2, shape, generator=torch.Generator().manual_seed(96117+i), dtype=torch.int8)-1
        cots = {"gaussian": gaussian.to(device="cuda", dtype=dtype), "rademacher": signs.to(device="cuda", dtype=dtype)}
        checks[room] = dict(matrix=recorded, cotangents={})
        for name, cot in cots.items():
            out1, grad1 = bench(objective, methods["native"], m, cot)
            out2, grad2 = bench(objective, methods["candidate"], m, cot)
            q, g = agreement(out1, out2), agreement(grad1, grad2)
            limit = .01 if m.dtype in (torch.float16, torch.bfloat16) else .00001
            numerical = (q["finite_mask_equal"] and q["zero_mask_equal"] and q["finite_values_equal"]
                         and not g["new_nonfinite"] and g["relative_l2"] is not None and g["relative_l2"] <= limit)
            checks[room]["cotangents"][name] = dict(forward=q, vjp=g, relative_l2_limit=limit,
                         signed_zero_followup=q["opposite_zero_sign_bits"] > 0,
                         passed=numerical)
            del out1, out2, grad1, grad2
        cases[room] = (m, cots)
    return cases, checks


def worker():
    import torch
    from tco_frontier_quaternion import matrix_to_quaternion
    sys.path.insert(0, str(ROOT / "third_party/TCO"))
    import objective
    from utils import geometry
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 3080" or torch.__version__ != "2.7.1+cu128":
        raise ValueError("Unexpected GPU or framework")
    design = Path("/design.json")
    plan = read(design)
    if any(sha(ROOT/"third_party/TCO"/n) != h for n, h in plan["upstream"].items()):
        raise ValueError("Upstream renderer or camera code changed")
    if objective.mat_to_quat is not geometry.mat_to_quat:
        raise ValueError("Expected the original converter at capture")
    methods = {"native": geometry.mat_to_quat, "candidate": matrix_to_quaternion}
    cases, checks = prepare_cases(plan, geometry, objective, methods)
    for m, cots in cases.values():
        for cot in cots.values():
            for method in methods.values():
                bench(objective, method, m, cot)
    samples = []
    for rep in range(REPS):
        for room, order, direction in schedule(rep):
            m, cots = cases[room]
            arms = {arm:bench(objective, methods[arm], m, cots[direction], timed=True) for arm in order}
            samples.append(dict(room=room, round=rep+1, order=list(order), cotangent=direction, arms=arms))
    summary = {}
    for room in ROOMS:
        subset = [s["arms"] for s in samples if s["room"] == room]
        totals = {arm:{k: median(s[arm][k] for s in subset) for k in subset[0][arm]} for arm in ARMS}
        ratios = {k:totals["candidate"][k]/totals["native"][k] for k in ("wall_ms","event_ms","peak_increment")}
        summary[room] = dict(medians=totals, candidate_native_ratios=ratios,
             common_live_baseline=all(s["native"]["live_before"] == s["candidate"]["live_before"] for s in subset),
             numeric_pass=checks[room]["matrix"]["coordinates_pass"] and all(c["passed"] for c in checks[room]["cotangents"].values()))
    good = all(r["common_live_baseline"] and r["numeric_pass"] for r in summary.values())
    speed = all(r["candidate_native_ratios"]["wall_ms"] <= .9 and r["candidate_native_ratios"]["peak_increment"] <= 1.05 for r in summary.values())
    memory = all(r["candidate_native_ratios"]["peak_increment"] <= .9 and r["candidate_native_ratios"]["wall_ms"] <= 1.05 for r in summary.values())
    seal(Path("/output/measurement.json"), dict(registration_sha256=sha(design), torch=torch.__version__, cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()), tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
         checks=checks, samples=samples, per_scene=summary, numerical_and_baseline_gate=good,
         speed_branch=speed, memory_branch=memory, advances_to_whole_model=good and (speed or memory), rental_compute_usd=0))


def run():
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import device, docker_base, mount
    from run_tco_two_track_a_local import committed
    from tco_frontier_projection_factorial_stage import quiet
    plan = read(PLAN)
    committed(PLAN, *(ROOT / n for n in plan["pins"]))
    if any(sha(ROOT / n) != h for n,h in plan["pins"].items()):
        raise ValueError("Changed operator dependency")
    if PUBLISHED.exists():
        if read(PUBLISHED)["registration_sha256"] != sha(PLAN):
            raise ValueError("Existing measurement belongs to a different registration")
        return
    with host_lock():
        quiet()
        observed = device()
        token = uuid4().hex[:8]
        output = PRIVATE / token
        output.mkdir(parents=True)
        cmd = docker_base("tco-frontier-quaternion-" + token, True)
        cmd[cmd.index("create")] = "run"
        cmd.insert(cmd.index("run")+1, "--rm")
        cmd += mount(PLAN, "/design.json") + mount(output, "/output", True)
        for room,(p, info) in source_files().items():
            if info != plan["cases"][room]:
                raise ValueError("Changed model receipt")
            cmd += mount(p, "/models/" + room + ".npz")
        cmd += [IMAGE, "python", "-B", "/workspace/scripts/bench_tco_frontier_quaternion.py", "worker"]
        with (output / "log.txt").open("wb") as log:
            status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if status:
            seal(output / "failed.json", dict(exit_code=status, registration_sha256=sha(PLAN), log_sha256=sha(output/"log.txt")))
            raise RuntimeError("Preserved failed GPU benchmark under " + str(output))
        raw = output / "measurement.json"
        data = read(raw)
        if len(data["samples"]) != REPS * len(ROOMS) or data["registration_sha256"] != sha(PLAN):
            raise ValueError("Incomplete operator measurement")
        seal(PUBLISHED, dict(**data, measurement_sha256=sha(raw), nvidia_smi_before=observed,
                            scope="Isolated converter and signed synthetic VJPs on two replayed model outputs."))


def test():
    from collections import Counter
    for room in ROOMS:
        observations=[(o[0], c) for rep in range(REPS) for r,o,c in schedule(rep) if r==room]
        assert all(n == 3 for n in Counter(observations).values()) and len(set(observations)) == 4
    z = np.full((12, 14), 2., dtype=np.float32)
    intr = np.array([[8,0,6],[0,9,5],[0,0,1.]])
    rotation = np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    w2c = np.column_stack((rotation,np.array([3,2,1])))
    np.testing.assert_allclose(independent_basis(z,intr,w2c,6,7),rotation.T @ np.diag([1,-1,-1]),atol=2e-7)
    print("Balanced repeated signed probes and independent handedness control passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register","run","worker","test"))
    {"register":register, "run":run, "worker":worker, "test":test}[p.parse_args().action]()
