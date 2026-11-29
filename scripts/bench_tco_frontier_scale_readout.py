"""Register and replay two metric readouts of the same saved Courtyard depth."""
import argparse
from pathlib import Path
import statistics
import subprocess
from uuid import uuid4

import numpy as np

from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


DESIGN = ROOT / "manifests/tco_frontier_courtyard_readout_timing_v1.json"
PUBLIC = ROOT / "results/tco_frontier_v1/scale_choice/readout_benchmark.json"
PRIVATE = ROOT / "reports/tco_frontier_v1/courtyard_readout_timing"
SEEDS = (17, 117, 1017)
ARMS = ("final", "starting")
ROUNDS = 18
OUTPUT = {"final": "canonical_supplied", "starting": "canonical_shared_s0"}


def sequence(round_index):
    """Counterbalance order within seed and rotate the first seed each round."""
    for offset in range(len(SEEDS)):
        i = (round_index + offset) % len(SEEDS)
        yield SEEDS[i], ARMS if (round_index + i) % 2 == 0 else ARMS[::-1]


def from_archive():
    from tco_frontier_stage1_gpu import PACKETS
    from tco_frontier_depth_storage_stage import PRIVATE as storage

    selected = read(ROOT / "results/tco_frontier_v1/scale_choice/choices.json")["rows"]
    selected = [r for r in selected if r["room"] == "courtyard"]
    if sorted(r["seed"] for r in selected) != list(SEEDS):
        raise ValueError("Expected the three signed Courtyard camera choices")
    jobs = read(ROOT / "manifests/tco_frontier_depth_storage_v1.json")["jobs"]
    files = {}
    for row in selected:
        job, = [j for j in jobs if j["id"] == row["id"] and j["arm"] == "PackedStorage10"]
        case_root = storage / "cases" / row["id"]
        model, = [t.parent / "model" for t in sorted(case_root.glob("attempt*/terminal.json"))
                  if read(t)["status"] == "completed" and read(t)["complete_sha256"] == sha(t.parent / "model/complete.json")]
        record = read(model / "complete.json")
        if (record["id"] != row["id"] or record["readouts_sha256"] != row["readouts_sha256"]
                or record["predictions_sha256"] != row["prediction_sha256"] or len(row["frozen_files"]) != 1
                or row["input_sha256"] != job["input_sha256"] or job["input_file_sha256"] != record["input_file_sha256"]):
            raise ValueError("Archived case identity changed")
        frozen_hash, = row["frozen_files"]
        files[row["seed"]] = {
            "input": (PACKETS / "model/courtyard.npz", job["input_file_sha256"]),
            "frozen": (PACKETS.parent / "sources" / (frozen_hash + ".npz"), frozen_hash),
            "prediction": (model / "prediction.npz", row["prediction_sha256"]),
            "readout": (model / "readouts.npz", row["readouts_sha256"]),
            "complete": (model / "complete.json", sha(model / "complete.json")),
        }
    return files


def register():
    from run_tco_two_track_a_local import committed
    pins = [Path(__file__), ROOT / "scripts/run_tco_fixed_camera.py", ROOT / "scripts/tco_fixed_camera_policy.py",
            ROOT / "scripts/tco_one_percent_geometry.py", ROOT / "results/tco_frontier_v1/scale_choice/choices.json",
            ROOT / "manifests/tco_frontier_depth_storage_v1.json"]
    committed(*pins)
    sources = {str(seed): {key: digest for key, (_, digest) in files.items()} for seed, files in from_archive().items()}
    seal(DESIGN, dict(room="courtyard", arm="PackedStorage10", seeds=list(SEEDS), sources=sources, image=IMAGE,
         pins={p.relative_to(ROOT).as_posix(): sha(p) for p in pins}, upstream_geometry_sha256=sha(ROOT / "third_party/TCO/utils/geometry.py"),
         hardware="One local RTX 3080; no overlapping research GPU/CPU job or cloud bootstrap, no checkpoint or reference surface.",
         measure="Use the saved FP32 final depth, supplied intrinsics and W2C, signed final predicted rig, and historical frozen rig checked against the original starting scale. Restore all three cases to CUDA before the timing block. Both paths call the original homogeneous, gauge and cloud functions, including the CPU copy of all world points. No adaptive updates or camera-choice rule is timed.",
         order="One process, four unmeasured branch calls per seed across two balanced warm-up rounds. Then 18 paired rounds per seed (nine final-first and nine starting-first), rotating which seed is first. Synchronize CUDA immediately before and after each wall timer. No per-tick probes or memory resets. Every round is retained.",
         checks="Before and after timing each branch, check the scalar against its signed live-run scalar within 1e-6 absolute + 1e-6 relative and every emitted point coordinate against its signed readout within 2e-6 metres absolute + 2e-6 relative. Record bitwise equality, max absolute error and support; withhold timing interpretation on any failure.",
         summary="Report all 108 raw durations, per-seed medians and IQRs, median paired differences, and each signed historical shared-model time plus its own median branch time. The additive values are estimates from separate runs. Scope is warm readout replay on one scene without resident adaptation model/optimizer; it cannot establish a full-run speedup, memory benefit, or selector overhead.", rental_compute_usd=0))


def load_one(folder, pins, device):
    import torch
    for key, digest in pins.items():
        if sha(folder / key) != digest:
            raise ValueError("Changed signed archive input: " + key)
    with np.load(folder / "input", allow_pickle=False) as f:
        prior = torch.from_numpy(f["extrs"])[None].to(device)
        intr = torch.from_numpy(f["intrs"])[None].to(device)
    with np.load(folder / "frozen", allow_pickle=False) as f:
        starting = torch.from_numpy(f["extrinsics"]).to(device)
    with np.load(folder / "prediction", allow_pickle=False) as f:
        raw = torch.from_numpy(f["depth"]).to(device)
        final = torch.from_numpy(f["extrinsics"]).to(device)
    with np.load(folder / "readout", allow_pickle=False) as f:
        expected = {arm: f[key] for arm, key in OUTPUT.items()}
    record = read(folder / "complete")
    return dict(raw=raw, prior=prior, intr=intr, final=final, starting=starting, expected=expected, record=record)


def make_readout():
    import torch
    from run_tco_fixed_camera import cloud
    from tco_fixed_camera_policy import gauge, homogeneous

    def branch(data, arm):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            rig = homogeneous(data["prior"].float())
            scale, metric = gauge(rig, data[arm])
            z = scale * data["raw"].float() if arm == "final" else data["raw"].float() * scale
            return cloud(z, rig, data["intr"]), metric["scale"]
    return branch


def check_cloud(points, scale, data, arm):
    reference = data["expected"][arm]
    receipt = data["record"]["final_predicted_scale" if arm == "final" else "initial_scale"]
    if points.shape != reference.shape or points.dtype != np.float32 or reference.dtype != np.float32:
        raise ValueError("Output support or dtype changed")
    if not np.isclose(scale, receipt["scale"], rtol=1e-6, atol=1e-6):
        raise ValueError("Recomputed multiplier differs from the signed runtime scalar")
    if not np.allclose(points, reference, rtol=2e-6, atol=2e-6, equal_nan=False):
        raise ValueError("Replay failed signed point-map agreement")
    return dict(scale=scale, signed_scale=receipt["scale"], world_points=int(points.size // 3),
                bitwise=bool(np.array_equal(points.view(np.uint32), reference.view(np.uint32))),
                max_abs_m=float(np.max(np.abs(points - reference))))


def worker():
    import torch
    from run_tco_fixed_camera import clock
    if not (torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3080"
            and torch.__version__ == "2.7.1+cu128" and torch.version.cuda == "12.8"):
        raise RuntimeError("Unexpected worker hardware or runtime")
    design_path = Path("/design.json")
    protocol = read(design_path)
    if sha(ROOT / "third_party/TCO/utils/geometry.py") != protocol["upstream_geometry_sha256"]:
        raise ValueError("Original unprojection code changed")
    cases = {s: load_one(Path("/cases") / str(s), protocol["sources"][str(s)], "cuda") for s in SEEDS}
    branch = make_readout()
    checks = {}
    def validate():
        return {str(seed): {arm: check_cloud(*branch(case, arm), case, arm) for arm in ARMS}
                for seed, case in cases.items()}
    checks["before"] = validate()
    for step in range(2):
        for seed, order in sequence(step):
            for arm in order:
                branch(cases[seed], arm)
    samples = []
    for step in range(ROUNDS):
        for seed, order in sequence(step):
            trial = {}
            for arm in order:
                start = clock()
                points, _ = branch(cases[seed], arm)
                trial[arm] = clock() - start
                del points
            samples.append(dict(seed=seed, round=step + 1, order=list(order), seconds=trial))
    checks["after"] = validate()
    summary = {}
    for seed, case in cases.items():
        pairs = [s["seconds"] for s in samples if s["seed"] == seed]
        shared = case["record"]["shared_model_seconds"]
        result = {}
        for arm in ARMS:
            vals = [p[arm] for p in pairs]
            q25, q50, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
            result[arm] = dict(median_ms=float(q50 * 1000), q25_ms=float(q25 * 1000), q75_ms=float(q75 * 1000),
                               estimated_shared_plus_branch_seconds=shared + q50)
        summary[str(seed)] = dict(branches=result, signed_shared_model_seconds=shared,
              paired_starting_minus_final_median_ms=1000 * statistics.median(p["starting"] - p["final"] for p in pairs))
    seal(Path("/output/measurement.json"), dict(registration_sha256=sha(design_path), samples=samples, summary=summary,
         comparisons=checks, torch=torch.__version__, gpu=torch.cuda.get_device_name(), rental_compute_usd=0))


def run():
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import device, docker_base, mount
    from run_tco_two_track_a_local import committed
    from tco_frontier_projection_factorial_stage import quiet

    protocol = read(DESIGN)
    committed(DESIGN, *(ROOT / p for p in protocol["pins"]))
    if any(sha(ROOT / p) != h for p, h in protocol["pins"].items()):
        raise ValueError("Readout timing dependency changed")
    if PUBLIC.exists():
        if read(PUBLIC)["registration_sha256"] != sha(DESIGN):
            raise ValueError("Existing timing result has different registration")
        return
    with host_lock():
        quiet()
        snapshot = device()
        token = uuid4().hex[:8]
        folder = PRIVATE / token
        folder.mkdir(parents=True)
        cmd = docker_base("tco-frontier-readout-timing-" + token, True)
        cmd[cmd.index("create")] = "run"
        cmd.insert(cmd.index("run") + 1, "--rm")
        cmd += mount(DESIGN, "/design.json") + mount(folder, "/output", True)
        for seed, files in from_archive().items():
            for key, (path, digest) in files.items():
                if protocol["sources"][str(seed)][key] != digest:
                    raise ValueError("Archived source differs from registration")
                cmd += mount(path, f"/cases/{seed}/{key}")
        cmd += [IMAGE, "python", "-B", "/workspace/scripts/bench_tco_frontier_scale_readout.py", "worker"]
        subprocess.run(cmd, check=True)
        output = folder / "measurement.json"
        data = read(output)
        if (data["registration_sha256"] != sha(DESIGN) or len(data["samples"]) != ROUNDS * 3
                or set(data["summary"]) != set(map(str, SEEDS))):
            raise ValueError("Incomplete timing receipt")
        seal(PUBLIC, dict(**data, source_measurement_sha256=sha(output), gpu_before=snapshot,
                          scope=protocol["summary"]))


def test():
    from collections import Counter
    for seed in SEEDS:
        first = Counter(dict(sequence(i))[seed][0] for i in range(ROUNDS))
        assert first == {"final": ROUNDS // 2, "starting": ROUNDS // 2}
        assert sum(list(sequence(i))[0][0] == seed for i in range(ROUNDS)) == ROUNDS // 3
    value = np.arange(30, dtype=np.float32).reshape(2, 5, 3)
    data = dict(expected={"starting": value}, record={"initial_scale": {"scale": 2.0}})
    assert check_cloud(value.copy(), 2.0, data, "starting")["bitwise"]
    noisy = value.copy()
    noisy[0, 0, 0] = 0.5
    try:
        check_cloud(noisy, 2.0, data, "starting")
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong geometry passed")
    print("Balanced seed/branch ordering and signed numerical checks passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["register", "worker", "run", "test"])
    {"register": register, "worker": worker, "run": run, "test": test}[p.parse_args().action]()
