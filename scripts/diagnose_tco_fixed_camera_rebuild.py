"""Trace archive own-camera rebuild discrepancies through similarity alignment and ICP on CPU."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tco_final_ln_protocol import read, seal, sha


def trace():
    import torch
    from run_experiment import accuracy, completion, evaluate
    from tco_fixed_camera_archive_worker import get_ref

    if torch.cuda.is_available():
        raise RuntimeError("This diagnostic runs on CPU")
    for job in read("/plan.json")["jobs"]:
        group = job["group"]
        folder = Path("/points") / group
        score = read(Path("/scores") / (group + ".json"))
        signature = read(folder / "prediction.json")["scores_input_hashes"]
        data = get_ref(job["slug"], job["reference_file_sha256"], job["reference_sha256"],
                       job["model_file_sha256"], job["input_sha256"])
        mask = data["valid_mask"]
        ref = data["pointclouds"][mask]
        surfaces, similarity, finals, metrics = {}, {}, {}, {}
        for key in ("native", "self"):
            path = folder / (key + ".npy")
            if sha(path) != signature[key] or signature[key] != score["scores"][key]["point_sha256"]:
                raise ValueError("Point file differs from its signed score")
            p = np.load(path, allow_pickle=False)
            with tempfile.TemporaryDirectory() as tmp:
                m = evaluate(p, data, Path(tmp))
            if m["valid_points"] != len(ref):
                raise ValueError("Rebuild support changed")
            for metric in ("accuracy", "completeness"):
                if abs(1000 * m[metric + "_mean_m"] - score["scores"][key][metric + "_mm"]) > .0001:
                    raise ValueError("Rebuild score changed on replay")
            metrics[key] = {k: m[k] for k in ("similarity_scale", "similarity_rotation", "similarity_translation",
                                              "icp_transformation", "accuracy_mean_m", "completeness_mean_m")}
            surfaces[key] = p[mask]
            similarity[key] = (m["similarity_scale"] * np.einsum("nhwj,ij->nhwi", p, m["similarity_rotation"])
                               + np.asarray(m["similarity_translation"]).T)[mask]
            t = np.asarray(m["icp_transformation"])
            finals[key] = similarity[key] @ t[:3, :3].T + t[:3, 3]

        def displacement(clouds, unit_scale):
            norms = unit_scale * np.linalg.norm(clouds["native"] - clouds["self"], axis=1)
            return dict(mean=float(norms.mean()), max=float(norms.max()))

        t = np.asarray(metrics["native"]["icp_transformation"])
        held = similarity["self"] @ t[:3, :3].T + t[:3, 3]
        fixed = dict(accuracy_mm=1000 * float(accuracy(ref, held)[0]),
                     completeness_mm=1000 * float(completion(ref, held)[0]))
        seal(Path("/diag") / (group + ".json"), dict(
            group=group, valid_points=len(ref), point_sha256={k: signature[k] for k in ("native", "self")},
            input_sha256=job["input_sha256"], reference_sha256=job["reference_sha256"], fits=metrics,
            raw_displacement_native_units=displacement(surfaces, 1),
            after_similarity_displacement_mm=displacement(similarity, 1000),
            after_icp_displacement_mm=displacement(finals, 1000), rebuilt_with_native_icp=fixed))


def run():
    from run_profiled_d0_local import DOCKER
    from run_tco_final_ln_local import mount
    from run_tco_fixed_camera_archive import MANIFEST, MIRROR, PACK, PUB, RAW, ROOT, copy_verified
    from tco_final_ln_protocol import IMAGE

    inv = read(PUB / "archive_inventory.json")
    rooms = {r["room"]: r for r in inv["rooms"]}
    slots = defaultdict(list)
    for row in inv["rows"]:
        if row["status"] == "completed":
            slots[row["prediction_group"]].append(row)
    raw = RAW / "rebuild_diagnostic"
    raw.mkdir(exist_ok=True)
    completed = 0
    warnings, jobs = {}, []
    for group, rows in slots.items():
        score = RAW / "primary/scores" / (group + ".json")
        if not score.exists():
            continue
        completed += 1
        data = read(score)["scores"]
        if not any(abs(data["self"][m] - row["prior_native"][m]) > .05 for row in rows for m in row["prior_native"]):
            continue
        warnings[group] = [r["id"] for r in rows]
        if not (raw / (group + ".json")).exists():
            room = rooms[rows[0]["room"]]
            jobs.append(dict(group=group, **{k: room[k] for k in
                ("slug", "input_sha256", "reference_sha256", "model_file_sha256", "reference_file_sha256")}))
    if jobs:
        plan = raw / ("plan_at_" + str(completed) + ".json")
        seal(plan, dict(jobs=jobs))
        args = DOCKER + ["run", "--rm", "--pull", "never", "--network", "none", "--cpus", "2",
                         "-e", "CUDA_VISIBLE_DEVICES=", "-e", "OMP_NUM_THREADS=2", "-e", "OPENBLAS_NUM_THREADS=2",
                         "-e", "MKL_NUM_THREADS=2", "-e", "PYTHONDONTWRITEBYTECODE=1", "-w", "/workspace"]
        for item in ("scripts", "third_party/TCO", "configs"):
            args += mount(ROOT / item, "/workspace/" + item)
        for path, target in [(plan, "/plan.json"), (PACK / "model", "/model"), (PACK / "reference", "/reference"),
                             (RAW / "primary/points", "/points"), (RAW / "primary/scores", "/scores")]:
            args += mount(path, target)
        args += mount(raw, "/diag", True)
        subprocess.run(args + [IMAGE, "python", "-B", "scripts/" + Path(__file__).name, "trace"],
                       check=True, timeout=1800)
    print("Traced", len(warnings), "groups after", completed, "scores")
    if completed == len(slots):
        evidence = [dict(ids=ids, **read(raw / (group + ".json"))) for group, ids in warnings.items()]
        seal(PUB / "archive_rebuild_diagnostic.json", dict(registration_sha256=sha(MANIFEST),
             trigger="Absolute rebuilt-minus-archived-native change over 0.05 mm in either directed error.",
             groups=len(slots), flagged_groups=len(evidence), flagged_slots=sum(len(r["ids"]) for r in evidence),
             rows=evidence, rental_compute_usd=0))
        for f in raw.iterdir():
            copy_verified(f, MIRROR / "rebuild_diagnostic" / f.name, sha(f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("survey", "trace"))
    parser.add_argument("--during-archive", action="store_true", help="Share this study's already locked CPU score window")
    args = parser.parse_args()
    if args.mode == "trace":
        trace()
    elif args.during_archive:
        from run_profiled_d0_local import DOCKER
        names = subprocess.check_output(DOCKER + ["ps", "--format", "{{.Names}}"], text=True).splitlines()
        if not any(n.startswith(("tco-fixed-camera-score-primary-", "tco-fixed-camera-score-independent-")) for n in names):
            raise RuntimeError("No active primary or independent CPU archive phase")
        run()
    else:
        from run_profiled_d1_local import host_lock
        with host_lock():
            run()
