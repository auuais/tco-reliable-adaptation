"""Check actual rasterizer derivatives and fixed-camera worker equivalence."""
import argparse
import math
from pathlib import Path
import subprocess
from uuid import uuid4

from lock_tco_fixed_camera import MANIFEST, PRIVATE, PUBLIC, STUDY
from run_tco_fixed_camera_local import ARCHIVE, WORKER, terminal_rows
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha

SYNTHETIC = PUBLIC / "synthetic_qualification.json"


def synthetic():
    import torch
    import run_experiment
    from objective import depth_multiview_consistency_energy
    from run_tco_final_ln_model import warm_local

    warm_local()
    device = torch.device("cuda")
    n, size = 3, 48
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, size, device=device),) * 2, indexing="ij")
    cameras = torch.eye(4, device=device).repeat(1, n, 1, 1)
    cameras[0, :, 0, 3] = torch.tensor([0, 0.1, -0.05], device=device)
    cameras[0, :, 1, 3] = torch.tensor([0, 0.02, 0.065], device=device)
    intrinsic = torch.tensor([[36, 0, 24], [0, 37, 24], [0, 0, 1]],
                             device=device, dtype=torch.float32).repeat(1, n, 1, 1)
    depth = (1.85 + 0.04 * x + 0.057 * y).repeat(1, n, 1, 1)
    seed = 46
    torch.cuda.manual_seed(seed)
    source = int(torch.randperm(n, device=device)[0])
    depth[:, [view for view in range(n) if view != source]] += 0.20
    colors = []
    for k in range(n):
        u = x + k * 0.09
        v = y + k * 0.06
        colors.append(torch.stack([0.5 + 0.4 * torch.sin(3 * u + 4 * v),
                                   0.5 + 0.4 * torch.cos(4 * u - 3 * v),
                                   0.5 + 0.4 * torch.cos(3 * u + 2 * v)]))
    rgb = torch.stack(colors)[None]
    direction = torch.zeros_like(depth)
    direction[0, source] = 0.10 + 0.03 * x + 0.02 * y

    def loss(d, a, rig=cameras, k=intrinsic):
        torch.cuda.manual_seed(seed)
        return depth_multiview_consistency_energy(
            d * a.exp(), rig, k, real_depth_gt=None, rgb_images=rgb, depth_conf=torch.full_like(d, 2),
            rgb_weight=1, depth_weight=0, normal_weight=0, num_view_groups=n, use_cos_weighting=True,
        )

    d = depth.clone().requires_grad_()
    scalar = torch.tensor(0., device=device, requires_grad=True)
    value = loss(d, scalar)
    grad_depth, grad_scale = torch.autograd.grad(value, (d, scalar))
    depth_gradient = float((grad_depth * direction).sum())
    scale_gradient = float(grad_scale)
    with torch.no_grad():
        base = float(value)
        zero = scalar.detach()
        eps = 0.001
        depth_finite_difference = float((loss(depth + eps * direction, zero)
                                         - loss(depth - eps * direction, zero)) / (2 * eps))
        scale_finite_difference = float((loss(depth, zero + eps) - loss(depth, zero - eps)) / (2 * eps))
        gauge = cameras.clone()
        gauge[..., :3, 3] += torch.tensor([0.13, -0.21, 0.3], device=device)
        gauge_difference = abs(float(loss(depth, zero, gauge)) - base)
        source_rig, target_rig, shifted_k = cameras.clone(), cameras.clone(), intrinsic.clone()
        source_rig[0, source, 0, 3] += 0.04
        target_rig[0, (source + 1) % n, 0, 3] += 0.04
        shifted_k[0, (source + 1) % n, 0, 0] *= 1.08
        camera_changes = [abs(float(loss(depth, zero, rig, k)) - base) for rig, k in
                          ((source_rig, intrinsic), (target_rig, intrinsic), (cameras, shifted_k))]
        inversion_error = float((torch.linalg.inv(cameras) @ cameras - torch.eye(4, device=device)).abs().max())
    pairs = [(depth_gradient, depth_finite_difference), (scale_gradient, scale_finite_difference)]
    passed = (math.isfinite(base) and all(math.isfinite(a) and math.isfinite(fd) and abs(a) > 1e-6
              and a * fd > 0 and abs(a - fd) <= 0.25 * max(abs(a), abs(fd)) for a, fd in pairs)
              and gauge_difference < 2e-5 and inversion_error < 1e-6 and min(camera_changes) > 1e-5)
    return dict(passed=passed, source=source, loss=base, epsilon=eps, depth_gradient=depth_gradient,
                depth_finite_difference=depth_finite_difference, scale_gradient=scale_gradient,
                scale_finite_difference=scale_finite_difference, absolute_loss_change_source_target_focal=camera_changes,
                gauge_difference=gauge_difference, inversion_error=inversion_error, rental_compute_usd=0)


def launch_fixture():
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_courtyard_camera_local import check_device_available
    from run_tco_final_ln_local import docker_base, mount
    from run_tco_two_track_a_local import committed

    committed(MANIFEST, Path(__file__))
    if not ARCHIVE.is_file() or read(ARCHIVE)["registration_sha256"] != sha(MANIFEST):
        raise ValueError("Complete the archive replay before GPU qualification")
    if SYNTHETIC.is_file():
        saved = read(SYNTHETIC)
        if (not saved["passed"] or saved["registration_sha256"] != sha(MANIFEST)
                or saved["fixture_sha256"] != sha(Path(__file__))):
            raise ValueError("Stored rasterizer qualification failed or has different provenance")
        print(saved)
        return
    name = "tco-fixed-synthetic-" + uuid4().hex[:10]
    argv = docker_base(name, gpu=True)
    argv[argv.index("--label") + 1] = f"tco.study={STUDY}"
    argv[argv.index("create")] = "run"
    argv.insert(argv.index("run") + 1, "--rm")
    location = PRIVATE / "fixture"
    location.mkdir(parents=True, exist_ok=True)
    argv += mount(location, "/fixture", True)
    argv += [IMAGE, "python", "-B", "-u", "scripts/qualify_tco_fixed_camera.py", "inside"]
    with host_lock():
        check_device_available()
        try:
            subprocess.run(argv, timeout=300, check=True)
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], timeout=30, capture_output=True)
    result = read(location / "synthetic.json")
    seal(SYNTHETIC, dict(result, registration_sha256=sha(MANIFEST), fixture_sha256=sha(Path(__file__))))
    if not result["passed"]:
        raise ValueError(f"Rasterizer fixture failed: {result}")


def similarity(reference, actual):
    import numpy as np
    if reference.shape != actual.shape or not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid signed comparison")
    reference = reference.ravel().astype(np.float64)
    actual = actual.ravel().astype(np.float64)
    base, other = np.linalg.norm(reference), np.linalg.norm(actual)
    stable = np.abs(reference) > 0.01 * np.max(np.abs(reference))
    return dict(
        relative_l2=float(np.linalg.norm(reference - actual) / max(base, 1e-15)),
        cosine=float(np.dot(reference, actual) / (base * other)) if base and other else float(base == other),
        robust_sign_agreement=float(np.mean(np.sign(reference[stable]) == np.sign(actual[stable]))) if stable.any()
        else 1.,
    )


def verify():
    import numpy as np
    results = []
    for job in read(MANIFEST)["jobs"]:
        if job["batch"] != "engineering":
            continue
        attempt, status = terminal_rows(job)[-1]
        folder = attempt / "model"
        row = read(folder / "complete.json")
        signed = folder / "fixed_signed_gradients.npz"
        if (status["status"] != "completed" or row["completed_adam_updates"] != job["steps"]
                or sha(signed) != row["fixed_signed_gradients_sha256"]
                or sha(folder / "prediction.npz") != row["predictions_sha256"]):
            raise ValueError("Qualification path or prediction has changed")
        results.append((folder, row, signed))
    (reference, control, gradient_path), *twins = results
    if not (control["prefix_immutable"] and control["provided_renderer_calls"] == 2
            and control["active_counts"] == [192, 192] and control["camera_head_calls"] == 4
            and control["scalar_adam_updates"] == 2 and control["cache"]["builds"] == control["cache"]["hits"] == 0
            and any(abs(value) > 1e-6 for value in control["scalar_gradient_trajectory"])):
        raise ValueError("Reference did not apply two fixed-camera updates")
    checks = []
    for directory, row, signed in twins:
        expected_calls = 1 if row["skip_camera_head"] else 4
        support = [value for step in row["per_view_visibility"] for value in step["positive_weight"]]
        same = (row["prefix_immutable"] and row["provided_renderer_calls"] == 2
                and row["camera_head_calls"] == expected_calls and row["scalar_adam_updates"] == 2
                and row["cache"]["builds"] >= 1 and row["cache"]["hits"] >= 1
                and len(support) == 10 and min(support) > 0.0
                and abs(row["initial_scale"]["scale"] - control["initial_scale"]["scale"]) <= 1e-6 and
                all(row[key] == control[key] for key in ("lora_initial_sha256", "view_permutations",
                                                        "active_counts", "adam_state_counts")))
        comparisons = []
        with np.load(gradient_path, allow_pickle=False) as a, np.load(signed, allow_pickle=False) as b:
            if set(a.files) != set(b.files):
                raise ValueError("Signed gradients differ in coverage")
            for token in ("grad/1/", "grad/2/"):
                names = sorted(key for key in a.files if key.startswith(token))
                if len(names) != 192:
                    raise ValueError(f"Signed gradients must cover all 192 suffix factors: {token}")
                src = np.concatenate([a[key].ravel() for key in names])
                dst = np.concatenate([b[key].ravel() for key in names])
                stats = similarity(src, dst)
                stats.update(step=token, tensors=len(names))
                comparisons.append(stats)
            final_names = sorted(key for key in a.files if key.startswith("final/") and key.endswith("lora_B"))
            a_updates = np.concatenate([a[key].ravel() for key in final_names])
            b_updates = np.concatenate([b[key].ravel() for key in final_names])
            updates = similarity(a_updates, b_updates)
            update_nonzero = bool(np.any(a_updates) and np.any(b_updates))
        with np.load(reference / "prediction.npz") as a, np.load(directory / "prediction.npz") as b:
            depth = similarity(a["depth"], b["depth"])
            points = similarity(a["canonical"], b["canonical"])
        scalar_grad = similarity(np.array(control["scalar_gradient_trajectory"]),
                                 np.array(row["scalar_gradient_trajectory"]))
        scalar_steps = similarity(np.array(control["scalar_trajectory"]), np.array(row["scalar_trajectory"]))
        passed = (same and update_nonzero and all(d["relative_l2"] <= 0.02 and d["cosine"] >= 0.9998
                  and d["robust_sign_agreement"] >= 0.999 for d in comparisons)
                  and updates["relative_l2"] <= 0.02 and depth["relative_l2"] <= 0.005
                  and points["relative_l2"] <= 0.005 and scalar_grad["relative_l2"] <= 0.02
                  and scalar_grad["robust_sign_agreement"] == 1 and scalar_steps["relative_l2"] <= 0.02)
        checks.append(dict(id=row["id"], same_policy=same, nonzero_adapter_updates=update_nonzero,
                           comparisons=comparisons, final_lora_b=updates, depth=depth, points=points,
                           camera_head_calls=row["camera_head_calls"], minimum_visible_fraction=min(support),
                           scalar_gradient_trajectory=row["scalar_gradient_trajectory"], scalar_gradient=scalar_grad,
                           scalar_updates=scalar_steps, passed=passed))
    fixture = read(SYNTHETIC)
    pass_all = fixture["passed"] and all(check["passed"] for check in checks)
    report = dict(passed=pass_all, worker_sha256=sha(WORKER), fixture_sha256=sha(SYNTHETIC), checks=checks,
                  sources=[dict(id=row["id"], receipt_sha256=sha(path / "complete.json"))
                           for path, row, _ in results], registration_sha256=sha(MANIFEST), rental_compute_usd=0)
    seal(PUBLIC / "gpu_qualification.json", report)
    print(report)
    if not pass_all:
        raise ValueError("Fixed-camera GPU worker cannot advance to the clean run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixture", "verify", "inside"))
    options = parser.parse_args()
    if options.mode == "fixture":
        launch_fixture()
    elif options.mode == "verify":
        verify()
    else:
        seal(Path("/fixture/synthetic.json"), synthetic())
