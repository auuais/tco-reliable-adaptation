"""Compare signed step-one tensors with archived diagonal controls on CPU."""

import argparse
from pathlib import Path

import numpy as np

from report_tco_precision_components import (
    CONTROLS, PUBLIC, SCRATCH, SITES, digest, index, prior_records, read, require, write,
)

OLD_SCRATCH = SCRATCH.with_name("tco_precision_independent_scans_v1")
BOUNDARIES = ("target_c2w_step_1", "pose_encoding_step_1", "candidate_c2w_step_1")


def arrays(root, run, name, keys):
    attempt, = [a["attempt"] for a in run["attempts"] if a["status"] == "completed"]
    path = root / "fits" / run["job"]["id"] / attempt / "model" / f"{name}.npz"
    require(digest(path) == run["model"][f"{name}_sha256"], f"Tensor archive differs at {run['job']['id']}/{name}")
    with np.load(path, allow_pickle=False) as source:
        taken = {key: source[key] for key in keys}
    require(all(np.isfinite(a).all() for a in taken.values()), f"Nonfinite tensor in {path.name}")
    return taken


def compare(current, previous):
    require(current.shape == previous.shape and current.dtype == previous.dtype, "Tensor layout differs")
    x, y = current.reshape(-1).astype(np.float64), previous.reshape(-1).astype(np.float64)
    delta = x - y
    length = float(np.linalg.norm(y))
    norm = float(np.linalg.norm(x))
    denominator = norm * length
    return dict(exact=bool(np.array_equal(current, previous)), max_abs_difference=float(np.max(np.abs(delta))),
                relative_l2=float(np.linalg.norm(delta)) / length if length else None,
                cosine=float(np.dot(x, y)) / denominator if denominator else None)


def narrow_bfloat16(value):
    fp32 = np.ascontiguousarray(value, dtype=np.float32)
    bits = fp32.view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def run_checks(evidence, scratch, old_scratch):
    _, historic, repeats, _ = prior_records()
    current = index(evidence["runs"])
    diagonal, crossed, hybrid_saved = [], [], []
    for site in SITES:
        current_targets = {}
        for arm in CONTROLS:
            key = (site, 7, arm)
            model = current[key]
            boundaries = arrays(scratch, model, "pose_boundaries", BOUNDARIES)
            gradient = arrays(scratch, model, "lora_gradients", ("step_1",))["step_1"]
            current_targets[arm] = boundaries["target_c2w_step_1"]
            for label, old_run in (("original", historic[key]), ("prior_repeat", repeats[key])):
                old_boundaries = arrays(old_scratch, old_run, "pose_boundaries", BOUNDARIES)
                old_gradient = arrays(old_scratch, old_run, "lora_gradients", ("step_1",))["step_1"]
                checks = {name: compare(boundaries[name], old_boundaries[name]) for name in BOUNDARIES}
                require(checks["target_c2w_step_1"]["exact"], f"Registered diagonal target drifted at {key}/{label}")
                diagonal.append(dict(site=site, seed=7, arm=arm, archived=label, boundaries=checks,
                                     first_signed_total_gradient=compare(gradient, old_gradient),
                                     current_pose_boundaries_sha256=model["model"]["pose_boundaries_sha256"],
                                     archived_pose_boundaries_sha256=old_run["model"]["pose_boundaries_sha256"],
                                     current_lora_gradients_sha256=model["model"]["lora_gradients_sha256"],
                                     archived_lora_gradients_sha256=old_run["model"]["lora_gradients_sha256"]))
        stable = current[site, 7, "stable"]
        stable_stored = arrays(scratch, stable, "component_boundaries", ("stored_target",))["stored_target"]
        expected_target = narrow_bfloat16(stable_stored)
        for seed in (7, 17, 42):
            for arm, expected in (("target_only", expected_target), ("pose_only", current_targets["stock"])):
                fit = current[site, seed, arm]
                actual = arrays(scratch, fit, "pose_boundaries", ("target_c2w_step_1",))["target_c2w_step_1"]
                check = compare(actual, expected)
                require(check["exact"], f"Hybrid target routing differs at {site}/{seed}/{arm}")
                crossed.append(dict(site=site, seed=seed, arm=arm, consumed_target=check,
                                    boundary_sha256=fit["model"]["pose_boundaries_sha256"]))
                source_arm = "stock" if arm == "target_only" else "stable"
                source_key = (site, seed, source_arm)
                source_run = historic[source_key]
                saved = arrays(scratch, fit, "pose_boundaries", ("pose_encoding_step_1", "candidate_c2w_step_1"))
                archived = arrays(old_scratch, source_run, "pose_boundaries",
                                  ("pose_encoding_step_1", "candidate_c2w_step_1"))
                comparisons = {name: compare(saved[name], archived[name])
                              for name in ("pose_encoding_step_1", "candidate_c2w_step_1")}
                require(all(record["exact"] for record in comparisons.values()),
                        f"Hybrid camera encoding or candidate differs at {site}/{seed}/{arm}")
                hybrid_saved.append(dict(site=site, seed=seed, arm=arm, archived_arm=source_arm,
                                         arrays=comparisons))
    return dict(diagonal=diagonal, crossed=crossed, hybrid_saved=hybrid_saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=PUBLIC / "fits.json")
    parser.add_argument("--output", type=Path, default=PUBLIC / "step_one_boundary_checks.json")
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--old-scratch", type=Path, default=OLD_SCRATCH)
    args = parser.parse_args()
    result = run_checks(read(args.fits), args.scratch, args.old_scratch)
    write(args.output, result)
    print(f"Verified {len(result['diagonal'])} control comparisons and the targets, encodings "
          f"and candidate poses of all {len(result['hybrid_saved'])} hybrid fits")


if __name__ == "__main__":
    main()
