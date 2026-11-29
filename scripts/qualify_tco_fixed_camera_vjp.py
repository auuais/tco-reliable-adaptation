"""Lock and verify a shared, signed renderer-gradient replay after real-run drift."""
import argparse
from pathlib import Path

from lock_tco_fixed_camera import MANIFEST, PUBLIC
from qualify_tco_fixed_camera import SYNTHETIC, similarity
from run_tco_fixed_camera_local import VJP_MANIFEST, WORKER, terminal_rows
from tco_final_ln_protocol import read, seal, sha

INITIAL = PUBLIC / "gpu_qualification_real_initial.json"
PATHS = ("reference", "cache", "deployment")
EVIDENCE = "renderer_signed_gradients.npz"


def register():
    reg, initial = read(MANIFEST), read(INITIAL)
    if initial["passed"] or initial["registration_sha256"] != sha(MANIFEST) or not read(SYNTHETIC)["passed"]:
        raise ValueError("Expected the registered real-run failure and the passing renderer fixture")
    original = [j for j in reg["jobs"] if j["batch"] == "engineering"]
    captured = dict(original[0], batch="vjp", id="eng_office_vjp_capture", gradient_fixture_mode="capture")
    replays = [dict(job, batch="vjp", id=f"eng_office_vjp_{name}", gradient_fixture_mode="replay")
               for job, name in zip(original, PATHS)]
    seal(VJP_MANIFEST, dict(
        registration_sha256=sha(MANIFEST), initial_qualification_sha256=sha(INITIAL), rental_compute_usd=0,
        real_capture_repeats="The uncached head-on capture repeats the identical first Office run.",
        method="Preserve actual signed derivatives to raw depth, confidence and log scale. Reuse them after "
               "recording the real forward render. Compare actual LoRA gradients and optimizer updates.",
        visibility="Require native selected-source policy, matching support topology, and at least one visible "
                   "non-source view per update. Individual nonoverlapping targets may have zero visible pixels.",
        thresholds=dict(max_relative_l2=0.02, min_cosine=0.9998, min_robust_sign_agreement=0.999,
                        max_depth_and_cloud_relative_l2=0.005, all_step_tensors=192),
        jobs=[captured, *replays],
    ))
    print(VJP_MANIFEST)


def completed(job):
    folder, status = terminal_rows(job)[-1]
    if status["status"] != "completed":
        raise ValueError(f"Missing engineering result: {job['id']}")
    model = folder / "model"
    row = read(model / "complete.json")
    files = {"prediction.npz": "predictions_sha256", "fixed_signed_gradients.npz": "fixed_signed_gradients_sha256"}
    if job.get("gradient_fixture_mode") == "capture":
        files[EVIDENCE] = "renderer_signed_gradients_sha256"
    if job.get("gradient_fixture_mode"):
        files["renderer_boundary.npz"] = "renderer_boundary_sha256"
    if any(sha(model / path) != row[key] for path, key in files.items()):
        raise ValueError("Sealed engineering arrays differ")
    return model, row


def signed_compare(ref, alt):
    import numpy as np
    checks = {}
    with np.load(ref / "fixed_signed_gradients.npz", allow_pickle=False) as a, np.load(
            alt / "fixed_signed_gradients.npz", allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError("LoRA derivative coverage differs")
        for token in ("grad/1/", "grad/2/", "final/"):
            keys = [key for key in a.files if key.startswith(token)]
            if len(keys) != 192:
                raise ValueError(f"Expected all 192 signed factors at {token}")
            lhs = np.concatenate([a[key].ravel() for key in keys])
            rhs = np.concatenate([b[key].ravel() for key in keys])
            checks[token] = similarity(lhs, rhs)
    return checks


def visibility(row):
    topology = []
    for order, values in zip(row["view_permutations"], row["per_view_visibility"]):
        supports = [value > 0 for value in values["positive_weight"]]
        if len(supports) != 5 or not any(supports[view] for view in order[1:]):
            raise ValueError("One update has zero cross-view support")
        topology.append(supports)
    if len(topology) != 2:
        raise ValueError("Missing per-view visibility diagnostics")
    return topology


def verify():
    import numpy as np
    plan = read(VJP_MANIFEST)
    if plan["registration_sha256"] != sha(MANIFEST) or plan["initial_qualification_sha256"] != sha(INITIAL):
        raise ValueError("Unexpected signed-VJP registration revision")
    jobs = plan["jobs"]
    (capture_dir, capture), (reference_dir, reference), *alternatives = map(completed, jobs)
    capture_sha = sha(capture_dir / EVIDENCE)
    for folder, row in [(reference_dir, reference), *alternatives]:
        if row["renderer_signed_gradients_sha256"] != capture_sha:
            raise ValueError("Replay received a different signed renderer fixture")
    if (reference["cache"]["builds"] or reference["cache"]["hits"]
            or reference["camera_head_calls"] != 4 or reference["provided_renderer_calls"] != 2):
        raise ValueError("Replay reference differs from the uncached head-on policy")
    repeat_job, = (j for j in read(MANIFEST)["jobs"] if j["id"] == "eng_office_reference")
    repeated_dir, repeated = completed(repeat_job)
    ordinary_repeat = signed_compare(repeated_dir, capture_dir)
    ordinary_scalar = similarity(np.array(repeated["scalar_gradient_trajectory"]),
                                 np.array(capture["scalar_gradient_trajectory"]))
    capture_to_reference = signed_compare(capture_dir, reference_dir)
    checks = []
    settings = plan["thresholds"]
    shared = ("lora_initial_sha256", "view_permutations", "initial_scale", "adam_state_counts", "active_counts")
    expected_shared = [reference[k] for k in shared]
    for folder, row in alternatives:
        derivatives = signed_compare(reference_dir, folder)
        with np.load(reference_dir / "prediction.npz", allow_pickle=False) as a, np.load(
                folder / "prediction.npz", allow_pickle=False) as b:
            depth, cloud = (similarity(a[key], b[key]) for key in ("depth", "canonical"))
        with np.load(reference_dir / "renderer_boundary.npz", allow_pickle=False) as a, np.load(
                folder / "renderer_boundary.npz", allow_pickle=False) as b:
            boundary = {key: similarity(a[key], b[key]) for key in sorted(a.files)
                        if key in b.files and key.rsplit("/", 1)[-1] in ("depth", "depth_conf", "a")}
        if len(boundary) != 6:
            raise ValueError("Missing renderer-boundary predictions")
        scalar = similarity(np.array(reference["scalar_gradient_trajectory"]), np.array(row["scalar_gradient_trajectory"]))
        expected_calls = 1 if row["skip_camera_head"] else 4
        matching_policy = ([row[k] for k in shared] == expected_shared
                           and row["prefix_immutable"] and reference["prefix_immutable"]
                           and row["cache"]["builds"] >= 1 and row["cache"]["hits"] >= 1
                           and row["provided_renderer_calls"] == 2 and visibility(row) == visibility(reference)
                           and row["camera_head_calls"] == expected_calls and row["scalar_adam_updates"] == 2)
        def signed_pass(item):
            return (item["relative_l2"] <= settings["max_relative_l2"] and item["cosine"] >= settings["min_cosine"]
                    and item["robust_sign_agreement"] >= settings["min_robust_sign_agreement"])
        checks.append(dict(id=row["id"], matching_policy=matching_policy, signed=derivatives, scalar=scalar,
            depth=depth, points=cloud, renderer_boundary=boundary, visibility=visibility(row),
            camera_head_calls=row["camera_head_calls"],
            passed=matching_policy and all(signed_pass(d) for d in (*derivatives.values(),scalar)) and max(
                depth["relative_l2"], cloud["relative_l2"], *(d["relative_l2"] for d in boundary.values())
            ) <= settings["max_depth_and_cloud_relative_l2"]))
    fixture_ok = (reference["active_counts"] == [192, 192] and reference["scalar_adam_updates"] == 2
                  and reference["view_permutations"] == capture["view_permutations"]
                  and reference["lora_initial_sha256"] == capture["lora_initial_sha256"]
                  and max(r["relative_l2"] for r in capture_to_reference.values()) <= settings["max_relative_l2"])
    passed = fixture_ok and all(row["passed"] for row in checks) and read(SYNTHETIC)["passed"]
    record = dict(passed=passed, worker_sha256=sha(WORKER), registration_sha256=sha(MANIFEST),
        supplemental_manifest_sha256=sha(VJP_MANIFEST), initial_qualification_sha256=sha(INITIAL),
        fixture_sha256=sha(SYNTHETIC), real_repeat_signed=ordinary_repeat, real_repeat_scalar=ordinary_scalar,
        capture_to_reference=capture_to_reference, fixture_consistency=fixture_ok, checks=checks,
        renderer_signed_gradients_sha256=capture_sha, rental_compute_usd=0)
    seal(PUBLIC / "gpu_qualification.json", record)
    print("Signed-replay qualification", passed, "real repeat VJP differences",
          {name: results["relative_l2"] for name, results in ordinary_repeat.items()})
    if not passed:
        raise ValueError("Signed engineering qualification failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "verify"))
    options = parser.parse_args()
    (register if options.stage == "register" else verify)()
