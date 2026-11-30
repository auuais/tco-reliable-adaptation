"""Run crossed archived depth, scale and camera readouts on a quiet CPU host."""
import argparse
from pathlib import Path
import subprocess

from audit_tco_ten_outlier_controls import PRIVATE, PUBLIC, evidence
from report_tco_fixed_camera_cache import ERRORS, require
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


BLOCKS = {
    "chess/seq-03": (117, ("PackedDirect10", "PackedStorage10")),
    "electro": (17, ("Full10", "PackedDirect10")),
}
SOURCE = ROOT / "reports/tco_fixed_camera_cache10_v1/archive/packets"
LOCAL = PRIVATE / "ten_outlier_controls"
POLICY = PUBLIC / "ten_outlier_controls/CROSSED_PROTOCOL.md"


def launch(room, geometry_only):
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import mount
    from run_tco_frontier_confirmation import observe_quiet
    from run_tco_two_track_a_local import committed

    committed(Path(__file__).resolve(), POLICY, PUBLIC / "ten_outlier_controls/audit.json")
    cases, _ = evidence()
    seed, arms = BLOCKS[room]
    chosen = [cases[room, seed, arm] for arm in arms]
    require(all(c["status"] == "completed" for c in chosen), "Both signed ten-update predictions are required")
    j = chosen[0]["job"]
    slug = j["slug"]
    stage = "geometry" if geometry_only else "surface"
    key = f"{slug}_{seed}_{stage}"
    plan = LOCAL / "plans" / (key + ".json")
    output = LOCAL / "crossed_readouts"
    sources = {arm: {"receipt": sha(c["receipt_path"]), "readouts": c["rows"]["native"]["readouts_sha256"],
              "predictions": c["rows"]["native"]["predictions_sha256"], "errors": {
                  name: {field: values[field] for field in ERRORS} for name, values in c["rows"].items()}}
               for arm, c in zip(arms, chosen)}
    seal(plan, dict(job=j, key=key, sources=sources, geometry_only=geometry_only, policy_sha256=sha(POLICY),
                    theory="Own depth fixed. Cross final multipliers on the supplied rig and cross metric camera rigs at fixed depth multiplier."))
    output.mkdir(parents=True, exist_ok=True)
    if (output / (key + ".json")).is_file():
        require(read(output / (key + ".json"))["plan_sha256"] == sha(plan), "Stale readout control")
        return
    name = "tco-ten-readout-" + key.lower().replace("_", "-")
    cmd = DOCKER + ["run", "--rm", "--name", name,
                    "--network", "none", "--pull", "never", "--cpus", "1", "--cpu-shares", "128", "--memory", "6g",
                    "-e", "CUDA_VISIBLE_DEVICES=", "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1", "-e",
                    "MKL_NUM_THREADS=1", "-w", "/workspace"]
    for name in ("scripts", "third_party/TCO", "configs"):
        cmd += mount(ROOT / name, "/workspace/" + name)
    for arm, case in zip(arms, chosen):
        for filename in ("complete.json", "prediction.npz", "readouts.npz"):
            cmd += mount(case["receipt_path"].with_name(filename), f"/saved/{arm}/{filename}")
    cmd += mount(SOURCE / "model" / (slug + ".npz"), "/model.npz")
    if not geometry_only:
        cmd += mount(SOURCE / "reference" / (slug + ".npz"), "/reference.npz")
    cmd += mount(plan, "/plan.json") + mount(output, "/out", True)
    with host_lock():
        observe_quiet()
        try:
            subprocess.run(cmd + [IMAGE, "python", "-B", "scripts/replay_tco_ten_outlier_readouts.py", "--worker"],
                           cwd=ROOT, timeout=220, check=True)
        finally:
            subprocess.run(DOCKER + ["rm", "-f", name], capture_output=True, timeout=20)
    print(output / (key + ".json"))


def worker():
    import numpy as np
    import torch
    from run_tco_fixed_camera import cloud, homogeneous
    from run_tco_frozen_prefix import signature
    from score_tco_frontier_confirmation_independent import independent_metric
    from tco_frontier_components import camera_centres, make_pose, metric_poses

    torch.set_num_threads(1)
    plan_file = Path("/plan.json")
    plan = read(plan_file)
    control = plan["job"]
    seed, arms = BLOCKS[control["room"]]
    require(not torch.cuda.is_available() and control["steps"] == 10 and control["seed"] == seed,
            "Cross-readout replay requires CPU and an archived ten-update block")
    supplied_file = Path("/model.npz")
    require(sha(supplied_file) == control["input_file_sha256"], "Wrong archived model packet")
    with np.load(supplied_file, allow_pickle=False) as input_packet:
        images, extr, intr = (input_packet[k] for k in ("images", "extrs", "intrs"))
    require(signature(dict(rgb=images, poses=extr, intrinsics=intr)) == control["input_sha256"], "Wrong supplied camera identity")

    reference = Path("/reference.npz")
    require(reference.exists() != plan["geometry_only"], "Unexpected reference access")
    if reference.exists():
        require(sha(reference) == control["reference_file_sha256"], "Wrong archived reference packet")
        with np.load(reference, allow_pickle=False) as packet:
            truth, mask = packet["pointclouds"], packet["valid_mask"]
        require(signature(dict(surface=truth, mask=mask)) == control["reference_sha256"], "Wrong reference support")

    to_tensor = torch.from_numpy
    supplied_pose = homogeneous(to_tensor(extr)[None].float())
    supplied_intrinsics = to_tensor(intr)[None].float()
    saved = {}
    for arm, digests in plan["sources"].items():
        folder = Path("/saved") / arm
        for name, file in (("receipt", "complete.json"), ("predictions", "prediction.npz"), ("readouts", "readouts.npz")):
            require(sha(folder / file) == digests[name], "Archived bytes changed")
        receipt = read(folder / "complete.json")
        with np.load(folder / "prediction.npz", allow_pickle=False) as packet:
            own = dict(packet)
        final = receipt["final_predicted_scale"]["scale"]
        rotations, centers, _ = metric_poses(own["extrinsics"][0], extr, final)
        saved[arm] = dict(depth=to_tensor(own["depth"]), native=to_tensor(own["extrinsics"]),
            metric=to_tensor(make_pose(rotations, centers))[None], intr=to_tensor(own["intrinsics"]),
            final=final, initial=receipt["initial_scale"]["scale"], readout_file=folder / "readouts.npz")

    tested = {}
    for arm, donor in (arms, arms[::-1]):
        own, alternate = saved[arm], saved[donor]
        z = own["depth"].float()
        controls = {
            "native": cloud(z, own["native"], own["intr"]),
            "supplied": cloud(z * own["final"], supplied_pose, supplied_intrinsics),
            "shared_s0": cloud(z * own["initial"], supplied_pose, supplied_intrinsics),
        }
        clouds = {
            "supplied_donor_final_scale": cloud(z * alternate["final"], supplied_pose, supplied_intrinsics),
            "donor_cameras_fixed_depth_scale": cloud(z * own["final"], alternate["metric"], alternate["intr"]),
        }
        native_pose, metric_pose = (own[k][0].numpy().astype(np.float64) for k in ("native", "metric"))
        rotation = metric_pose[0, :3, :3].T @ native_pose[0, :3, :3]
        shift = camera_centres(metric_pose).mean(axis=0) - own["final"] * camera_centres(native_pose).mean(axis=0) @ rotation.T
        own_metric = cloud(z * own["final"], own["metric"], own["intr"])
        np.testing.assert_allclose(own_metric, own["final"] * controls["native"] @ rotation.T + shift,
                                   rtol=1e-5, atol=3e-5)
        identities = {"own_metric_matches_native_by_similarity": True}
        with np.load(own["readout_file"], allow_pickle=False) as original:
            for name, generated in controls.items():
                saved_points = original["canonical_" + name]
                np.testing.assert_allclose(generated, saved_points, rtol=1e-5, atol=2e-5)
                identities[name] = dict(cpu_gpu_max_abs_coordinate=float(np.max(np.abs(generated - saved_points))))
            # One original endpoint per scene validates both directed distances at the registered alignment.
            if reference.exists() and arm == arms[0]:
                reproduced = independent_metric(original["canonical_supplied"], images, truth, mask, control["seed"])
                expected = plan["sources"][arm]["errors"]["supplied"]
                delta = max(abs(reproduced[k] - expected[k]) for k in ERRORS)
                require(delta <= .0001, "Surface scorer did not reproduce original supplied geometry")
                identities["supplied"]["archived_error_max_abs_delta_mm"] = delta
        generated = {}
        for name, points in clouds.items():
            require(points.shape == controls["supplied"].shape and np.isfinite(points).all(), "Readout coverage changed")
            generated[name] = dict(point_array_sha256=signature({"points": points}))
            if reference.exists():
                measured = independent_metric(points, images, truth, mask, control["seed"])
                generated[name].update({k: measured[k] for k in (*ERRORS, "valid_points", "emitted_points")})
        tested[arm] = dict(final_multiplier=own["final"], donor_final_multiplier=alternate["final"],
                           identity_checks=identities, alternatives=generated,
                           own_camera_error_mm=plan["sources"][arm]["errors"]["native"])
    seal(Path("/out") / (plan["key"] + ".json"), dict(plan_sha256=sha(plan_file), room=control["room"], seed=control["seed"],
         archived_source_hashes=plan["sources"], results=tested, geometry_only=plan["geometry_only"],
         policy_sha256=plan["policy_sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", choices=BLOCKS)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        if args.room is None:
            parser.error("--room is required")
        launch(args.room, args.geometry_only)
