"""Materialize the registered A40 sessions using only Python's standard library."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/tco_robot_latency_v1"
REGISTRATION = ROOT / "manifests/tco_robot_latency_a40_v1.json"
ARMS = ("TCO10", "PackedStorage10")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned_json(relative, expected):
    data = read(SOURCE / relative)
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != expected:
        raise ValueError(f"Registration source changed: {relative}")
    return data


def build(remote_root):
    spec = read(REGISTRATION)
    registry = pinned_json("stage1/inputs.json", spec["input_registry_json_sha256"])
    original = pinned_json("stage2/projection_plans.json", spec["projection_plans_json_sha256"])
    trace = pinned_json("stage2/trace-b.json", spec["projection_trace_json_sha256"])
    plans = {k: {field: row[field] for field in ("plan", "budget_mib", "planned_bytes")}
             for k, row in original.items()}
    retained = {}
    for row in trace["rows"]:
        sizes = {v["key"]: v["bytes"] for v in row["projection_policy"]["candidates"]}
        retained[row["room"]] = {k: sum(sizes[key] for key in v["plan"]) for k, v in plans.items()}
    limits = dict(retained_by_room=retained, workspace_by_raster={},
                  workspace_margin_mib={"256": 128, "512": 640}, physical_margin_mib=128)
    scenes = list(spec["scenes"])
    packets = {}
    sessions = []
    files = {}
    checkpoint = str(remote_root / "assets/checkpoints/VGGT-1B")
    for scene in scenes:
        job = dict(registry[scene]["job"], seed=spec["seed"], steps=spec["steps"],
                   readout="native", profile="clean", raster=spec["scenes"][scene], stimulus=scene)
        packets[scene] = dict(job=job, packet=str(remote_root / "assets/model" / (job["slug"] + ".npz")))

    def add(identifier, profile, stage, arm, mode, rows, *, scope=None, requires=()):
        windows = []
        worker_rows = []
        run_plan = dict(device_profile=profile, checkpoint=checkpoint, resident_patch_embed=True)
        output = f"@RUN@/outputs/{identifier}"
        plan_path = f"@RUN@/plans/{identifier}.json"
        for scene, role, repeat, budget in rows:
            packet = packets[scene]
            block = repeat - 1
            wid = f"w{len(windows):02d}_{scene}_{budget}"
            if stage == "stream":
                phase = "warmup" if role == "warmup" else f"block_{block}"
                wid = f"{phase}/stream_{packet['job']['slug']}"
            windows.append(dict(id=wid, scene=scene, role=role, repeat=repeat, budget_mib=budget))
            if stage == "stream":
                windows[-1]["block"] = block
            job = dict(packet["job"], id=wid, arm=arm, mode=mode, role=role, repeat=repeat)
            worker_rows.append(dict(job=job, packet=packet["packet"], budget_mib=budget,
                                    instrumented=role != "anchor"))
        if stage == "residency":
            run_plan.update(arm=arm, resident=mode == "resident", windows=worker_rows)
            argv = ["python", "scripts/tco_robot_resident_worker.py", "--plan", plan_path, "--out", output]
        elif stage == "stream":
            argv = ["python", "scripts/tco_robot_stream_gpu.py", "--input-registry",
                    "@RUN@/plans/stream-inputs.json", "--device-profile", profile,
                    "--checkpoint", checkpoint, "--arrival-interval", "0", "--out", output]
        else:
            run_plan.update(mode=mode, scope=scope, windows=worker_rows, projection_plans=plans,
                            capacity_gate=limits)
            argv = ["python", "scripts/tco_robot_projection_runner.py", "run", plan_path, output]
        if stage != "stream":
            files[identifier + ".json"] = run_plan
        sessions.append(dict(id=identifier, profile=profile, stage=stage, arm=arm, mode=mode,
                             scope=scope, windows=windows, prerequisites=list(requires), argv=argv))

    def projections(profile, scene, scope, budgets):
        name = f"{profile}-{scene}-{scope}"
        proof = name + "-proof"
        proof_rows = [(scene, "warmup", 0, 0), *((scene, "proof", 1, k) for k in budgets),
                      (scene, "proof", 2, 0)]
        add(proof, profile, "proof", ARMS[1], "verify", proof_rows, scope=scope)
        doses = (0, *budgets)
        rows = [(scene, "warmup", 0, 0)]
        for repeat, sequence in ((1, doses), (2, doses[::-1])):
            rows.extend((scene, "timed", repeat, k) for k in sequence)
        rows.append((scene, "anchor", 0, 0))
        add(name + "-clean", profile, "cache", ARMS[1], "clean", rows, scope=scope, requires=[proof])

    full = spec["primary_profile"]
    for repeat in (1, 2):
        order = ARMS if repeat == 1 else ARMS[::-1]
        for scene in scenes if repeat == 1 else scenes[::-1]:
            for arm in order:
                add(f"full-fresh-{scene}-{arm}-{repeat}", full, "residency", arm, "fresh",
                    [(scene, "timed", repeat, 0)])
        for arm in order:
            seq = ["office", "courtyard", "drive0061"] if repeat == 1 else ["courtyard", "office", "drive0061"]
            rows = [("drive0061", "warmup", 0, 0), *((s, "timed", repeat, 0) for s in seq)]
            add(f"full-resident-{arm}-{repeat}", full, "residency", arm, "resident", rows)
    for scene in scenes:
        add(f"full-trace-{scene}", full, "trace", ARMS[1], "diagnostic",
            [(scene, "diagnostic", 0, 0)], scope="checkpoint")
    for index, scene in enumerate(scenes):
        scopes = ("checkpoint", "projection") if index % 2 == 0 else ("projection", "checkpoint")
        for scope in scopes:
            projections(full, scene, scope, (256, 512))
    stream_rows = [("drive0061", "warmup", 0, 0)]
    for block in range(1, 5):
        stream_rows.extend((scene, "timed", block, 0) for scene in scenes)
    add("full-stream-abba", full, "stream", ARMS[1], "resident", stream_rows)
    files["stream-inputs.json"] = {"windows": [dict(packet=packets[s]["packet"],
        job=dict(packets[s]["job"], arm=ARMS[1], id="stream_" + packets[s]["job"]["slug"])) for s in scenes]}

    capped = spec["optional_profile"]
    for scene in scenes:
        for arm in ARMS:
            rows = [(scene, "warmup", 0, 0), (scene, "timed", 1, 0)]
            add(f"capped-{scene}-{arm}", capped, "residency", arm, "resident", rows)
    projections(capped, spec["optional_cache_scene"], "projection", (spec["optional_cache_budget_mib"],))
    schedule = dict(schema=1, study=spec["study"], remote_root=str(remote_root),
                    registration_sha256=digest(REGISTRATION), sessions=sessions)
    return schedule, files, registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-root", default="/workspace/tco-robot-a40-v1",
                        help="Absolute Linux asset/output root for the later session")
    parser.add_argument("--write", type=Path, metavar="NEW_LOCAL_PLAN_DIRECTORY")
    parser.add_argument("--verify-local-inputs", action="store_true",
                        help="Read and hash the three local model packets and their evaluation references")
    parser.add_argument("--verify-staged-assets", type=Path, metavar="STUDY_ROOT",
                        help="Verify the three staged model packets and both checkpoint files on CPU")
    args = parser.parse_args()
    remote = PurePosixPath(args.remote_root)
    if not remote.is_absolute() or ".." in remote.parts or remote == PurePosixPath("/"):
        parser.error("Use an absolute Linux study directory")
    schedule, files, registry = build(remote)
    if args.verify_local_inputs:
        for scene, row in registry.items():
            for kind in ("model", "reference"):
                if digest(Path(row[kind])) != row[kind + "_sha256"]:
                    raise ValueError(f"{scene}: {kind} packet digest mismatch")
        print("Verified three model packets and three reference packets locally.")
    if args.verify_staged_assets:
        assets = args.verify_staged_assets / "assets"
        registration = read(REGISTRATION)
        expected = {assets / "model" / (row["job"]["slug"] + ".npz"): row["model_sha256"]
                    for row in registry.values()}
        checkpoint = assets / "checkpoints/VGGT-1B"
        expected[checkpoint / "config.json"] = registration["model_config_sha256"]
        expected[checkpoint / "model.safetensors"] = registration["model_safetensors_sha256"]
        for path, checksum in expected.items():
            if digest(path) != checksum:
                raise ValueError(f"Staged asset differs: {path}")
        print("Verified three staged inference packets and the VGGT checkpoint/config.")
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, data in {**files, "schedule.json": schedule}.items():
            (args.write / name).write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    for profile in ("a40-full", "a40-8960mib"):
        selected = [s for s in schedule["sessions"] if s["profile"] == profile]
        counts = Counter()
        for session in selected:
            counts[session["stage"]] += len(session["windows"])
        print(profile, len(selected), "sessions;", sum(counts.values()), "requests;", dict(counts))


if __name__ == "__main__":
    main()
