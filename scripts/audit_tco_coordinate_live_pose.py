"""Corroborate the coordinate audit using sealed first-update camera-head encodings."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from audit_tco_coordinate_invariance import (
    PLAN, ROOT, TCO, TRANSLATION_WEIGHT, ZERO, direct_pose_energy, extrinsics_to_se3,
    grad_metrics, invert_se3, observe_direct, pose_encoding_to_extri_intri, read_json, sha, tco_loss,
)
from tco_coordinate_pose import pose_energy, relative_pose_fp64, shift_w2c, stable_pose_energy


SEED = 7
ENCODING = "pose_encoding_step_1"
TARGET = "target_c2w_step_1"
CANDIDATE = "candidate_c2w_step_1"
ORIGINS = {"original": (0, 0, 0), "plus1": (1, 1, 1)}
ARMS = ("stock", "stable")
MODES = ("fp64", "stock", "fp32_only", "combined")
TERMS = ("rotation", "translation", "sum")
HEAD_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Sealed file changed: {path}")
    return path


def admitted(scratch, row, origin, arm, steps):
    identifier = f"{row['slug']}_{SEED}_{origin}_{arm}"
    successful = []
    for attempt in sorted((scratch / "fits" / identifier).glob("attempt_[0-9][0-9][0-9]")):
        terminal = attempt / "terminal.json"
        if terminal.is_file() and read_json(terminal)["status"] == "completed":
            successful.append((attempt, terminal))
    if len(successful) != 1:
        raise ValueError(f"Expected exactly one sealed successful fit for {identifier}, found {len(successful)}")
    (attempt, terminal), = successful
    terminal_data = read_json(terminal)
    receipt_path = checked(attempt / "model/complete.json", terminal_data["receipt_sha256"])
    receipt = read_json(receipt_path)
    require = dict(id=identifier, slug=row["slug"], seed=SEED, origin=origin, origin_m=list(ORIGINS[origin]),
                   arm=arm, duplicate=False, input_file_sha256=row["input_file_sha256"],
                   input_sha256=row["input_sha256"], completed_adam_updates=steps)
    if any(receipt.get(key) != val for key, val in require.items()):
        raise ValueError(f"Receipt identity changed: {identifier}")
    boundary_path = checked(attempt / "model/pose_boundaries.npz", receipt["pose_boundaries_sha256"])
    with np.load(boundary_path, allow_pickle=False) as packet:
        arrays = {key: packet[key] for key in (ENCODING, TARGET, CANDIDATE)}
    for key, array in arrays.items():
        layout = receipt["pose_boundary_layout"][key]
        if (list(array.shape) != layout["shape"] or str(array.dtype) != layout["saved_dtype"]
                or array.dtype != np.float32 or not np.isfinite(array).all()):
            raise ValueError(f"Invalid pose boundary {identifier}/{key}")
    live_dtype = receipt["pose_boundary_layout"][ENCODING]["live_dtype"]
    if arrays[ENCODING].shape != (1, 5, 9) or live_dtype not in HEAD_DTYPES:
        raise ValueError(f"Invalid first-update encoding {identifier}")
    if live_dtype != receipt["pose_loss_calls"][0]["live_pose_encoding"]:
        raise ValueError(f"Inconsistent live head dtype {identifier}")
    if not np.array_equal(torch.from_numpy(arrays[ENCODING]).to(HEAD_DTYPES[live_dtype]).float().numpy(),
                          arrays[ENCODING]):
        raise ValueError(f"The saved encoding does not round-trip to its live dtype: {identifier}")
    metadata = dict(job=identifier, attempt=attempt.name, terminal_sha256=sha(terminal),
                    receipt_sha256=sha(receipt_path), pose_boundaries_sha256=sha(boundary_path),
                    encoding_sha256=hashlib.sha256(arrays[ENCODING].tobytes()).hexdigest(), live_dtype=live_dtype)
    return arrays, receipt, metadata


def evaluate(world, saved_encoding, live_dtype, mode):
    observed = {}
    mixed = mode == "stock"
    leaf_dtype = torch.float64 if mode == "fp64" else HEAD_DTYPES[live_dtype]
    encoding = torch.tensor(saved_encoding, dtype=leaf_dtype, device="cuda", requires_grad=True)

    def observe(values):
        raw_cosine = (values["trace"].detach() - 1.0) * 0.5
        observed.update(target=values["gt_poses"].detach(),
                        clamps=dict(high=(raw_cosine > 1.0 - 1e-7).sum().item(),
                                    low=(raw_cosine < -1.0 + 1e-7).sum().item()),
                        dtypes={key: str(value.dtype).removeprefix("torch.") for key, value in values.items()})

    with observe_direct(observe), torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        decode_input = encoding.float() if mode in ("combined", "fp32_only") else encoding
        extrinsics, _ = pose_encoding_to_extri_intri(decode_input, build_intrinsics=False)
        predicted = invert_se3(extrinsics_to_se3(extrinsics))
        if mode in ("stock", "fp32_only"):
            def capture(*args, **kwargs):
                observed["terms"] = direct_pose_energy(*args, **kwargs)
                return observed["terms"]

            with patch.object(tco_loss, "direct_pose_energy", capture):
                total, _ = tco_loss.compute_tco_losses(
                    predictions={"camera_poses": predicted}, images=predicted.new_zeros((1,), dtype=torch.float32),
                    gt_extrinsics=world.float().cuda(), pose_rot_loss_type="angle", pose_trans_loss_type="normed_l1",
                    pose_translation_weight=TRANSLATION_WEIGHT)
            rotation, translation = observed["terms"]
        else:
            # Reproduce the CPU target-construction boundary of the actual stable fit.
            target = relative_pose_fp64(world).cuda()
            if mode == "combined":
                rotation, translation = stable_pose_energy(predicted, target.float(), observe)
            else:
                rotation, translation = pose_energy(predicted, target, observe)
            total = rotation + TRANSLATION_WEIGHT * translation

    values, gradients = {}, {}
    for key, term in zip(TERMS, (rotation, translation, total)):
        values[key] = term.detach().item()
        gradient = torch.autograd.grad(term, encoding, retain_graph=key != "sum")[0].detach().double()
        if not torch.isfinite(gradient).all() or torch.count_nonzero(gradient[..., 7:]):
            raise FloatingPointError(f"Invalid encoding gradient for {mode}/{key}")
        gradients[key] = gradient[..., :7]
    return dict(losses=values, gradients=gradients, candidate=predicted.detach(), target=observed["target"],
                dtypes=dict(observed["dtypes"], head_encoding=str(encoding.dtype).removeprefix("torch."),
                            decoder_input=str(decode_input.dtype).removeprefix("torch."),
                            candidate=str(predicted.dtype).removeprefix("torch."), loss_autocast=mixed),
                clamps=observed["clamps"], zero_rotation_quaternion_gradient_views=
                    (gradients["rotation"][..., 3:] == 0).all(dim=-1).sum().item())


def compare(reference, comparison):
    return dict(
        loss_abs_delta={key: abs(comparison["losses"][key] - reference["losses"][key]) for key in TERMS},
        translation_target_max_delta_mm=(comparison["target"][..., :3, 3].double()
                                        - reference["target"][..., :3, 3].double()).norm(dim=-1).max().item() * 1000,
        gradients={key: {
            name: grad_metrics(reference["gradients"][key][..., sl], comparison["gradients"][key][..., sl])
            for name, sl in (("pose_encoding", slice(0, 7)), ("w2c_translation_encoding", slice(0, 3)),
                             ("quaternion_encoding", slice(3, 7)))} for key in TERMS})


def boundary_check(replay, source):
    arrays, receipt, _ = source
    pair = ((replay["candidate"], arrays[CANDIDATE]), (replay["target"], arrays[TARGET]))
    deltas = [(tensor.float().cpu().numpy().astype(np.float64) - expected).ravel() for tensor, expected in pair]
    recorded = receipt["losses"][0]
    return dict(candidate_max_abs_delta=float(np.abs(deltas[0]).max()),
                target_max_abs_delta=float(np.abs(deltas[1]).max()),
                rotation_loss_abs_delta=abs(replay["losses"]["rotation"] - recorded["pose_rot_loss"]),
                translation_loss_abs_delta=abs(replay["losses"]["translation"] - recorded["pose_trans_loss"]))


def probe(row, packet_path, inputs):
    original_arrays, _, original_meta = inputs["original"]["stock"]
    encoding = original_arrays[ENCODING]
    live_dtype = original_meta["live_dtype"]
    check = {}
    for origin, arms in inputs.items():
        check[origin] = {}
        for arm, (arrays, _, meta) in arms.items():
            same = np.array_equal(encoding, arrays[ENCODING]) and live_dtype == meta["live_dtype"]
            check[origin][arm] = dict(meta, encoding_exact_match=same,
                                      encoding_max_abs_delta=float(np.abs(encoding - arrays[ENCODING]).max()))
    with np.load(checked(packet_path, row["input_file_sha256"]), allow_pickle=False) as data:
        extrinsics = data["extrs"]
    if extrinsics.shape != (5, 3, 4) or extrinsics.dtype != np.float32 or not np.isfinite(extrinsics).all():
        raise ValueError(f"Invalid original W2C for {row['slug']}")
    original = torch.from_numpy(extrinsics.copy()).unsqueeze(0)
    replays = {origin: {mode: evaluate(shift_w2c(original, xyz), encoding, live_dtype, mode) for mode in MODES}
               for origin, xyz in ORIGINS.items()}
    ideal = replays["original"]["fp64"]
    results = {}
    for origin, modes in replays.items():
        results[origin] = {}
        for mode, replay in modes.items():
            result = {key: replay[key] for key in ("losses", "dtypes", "clamps", "zero_rotation_quaternion_gradient_views")}
            result["vs_fp64_original"] = compare(ideal, replay)
            result["vs_same_mode_original"] = compare(replays["original"][mode], replay)
            source_arm = {"stock": "stock", "combined": "stable"}.get(mode)
            if source_arm is not None and check[origin][source_arm]["encoding_exact_match"]:
                result["vs_live_capture"] = boundary_check(replay, inputs[origin][source_arm])
            results[origin][mode] = result
    return dict(slug=row["slug"], input_file_sha256=row["input_file_sha256"], input_encodings=check, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="Study scratch root containing fits/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(PLAN)
    roster = read_json(checked(ROOT / plan["source_packets"], plan["source_packets_sha256"]))
    sites = {row["slug"]: row for row in roster["rooms"]}
    sources = {slug: {origin: {arm: admitted(args.scratch, sites[slug], origin, arm, plan["updates"]) for arm in ARMS}
                      for origin in ORIGINS} for slug in plan["model_sites"]}
    if (torch.__version__ != "2.7.1+cu128" or torch.version.cuda != "12.8" or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name() != plan["gpu"]):
        raise RuntimeError("Expected historical local PyTorch 2.7.1 CUDA 12.8 / RTX 3080")
    precisions = {receipt["runtime"]["float32_matmul_precision"] for origins in sources.values()
                  for arms in origins.values() for _, receipt, _ in arms.values()}
    precision, = precisions
    torch.set_float32_matmul_precision(precision)
    rows = [probe(sites[slug], args.packets / (slug + ".npz"), inputs) for slug, inputs in sources.items()]
    source_paths = (Path(__file__), Path(__file__).with_name("audit_tco_coordinate_invariance.py"),
                    Path(__file__).with_name("tco_coordinate_pose.py"), TCO / "tco_loss.py",
                    TCO / "constraints.py", TCO / "utils/geometry.py")
    report = dict(study=plan["study"], scope="Post-registration pose-branch replay at the captured first-update camera-head encoding, without a model forward.",
                  seed=SEED, registration_sha256=sha(PLAN), roster_sha256=plan["source_packets_sha256"],
                  source_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in source_paths},
                  runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                               image=plan["image"], float32_matmul_precision=precision),
                  gradient="Autograd wrt the native 5 by 9 W2C translation, quaternion and FoV encoding. The two zero-gradient FoV components per view are verified and omitted. Mixed and FP32 intervention gradients include the live head-dtype cast at the encoding boundary. The FP64 reference promotes the identical stored input and returns an FP64 gradient.",
                  pose_translation_weight=TRANSLATION_WEIGHT, zero_threshold=ZERO, rows=rows)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified {len(rows)} first-update live pose replays", flush=True)


if __name__ == "__main__":
    main()
