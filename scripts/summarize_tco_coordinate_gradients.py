"""Reduce the sealed, signed LoRA vectors from the coordinate-invariance fits."""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from run_tco_coordinate_queue import MANIFEST, SCRATCH, attempts, registration
from tco_final_ln_protocol import read, seal, sha


CAPTURE_STEPS = {"step_1", "step_3", "step_10"}


def records(scratch, jobs):
    fits, completed = {}, {}
    for job in jobs:
        identifier = job["id"]
        audit, successes = [], []
        for attempt in attempts(scratch, job):
            terminal_path = attempt / "terminal.json"
            if not terminal_path.is_file():
                audit.append(dict(attempt=attempt.name, status="in_progress"))
                continue
            terminal = read(terminal_path)
            status = terminal["status"]
            audit.append(dict(attempt=attempt.name, status=status, terminal_sha256=sha(terminal_path)))
            if status == "completed":
                successes.append((attempt, terminal["receipt_sha256"]))
        if len(successes) > 1:
            raise ValueError(f"Multiple completed model attempts for {identifier}")
        fit = {key: job[key] for key in ("slug", "seed", "arm", "origin", "duplicate", "input_sha256")}
        fits[identifier] = {**fit, "attempts": audit, "completed": bool(successes)}
        if successes:
            (attempt, receipt_sha), = successes
            model = attempt / "model"
            receipt_path = model / "complete.json"
            if sha(receipt_path) != receipt_sha:
                raise ValueError(f"Model receipt changed for {identifier}")
            receipt = read(receipt_path)
            if (any(receipt.get(key) != value for key, value in job.items())
                    or receipt["completed_adam_updates"] != job["steps"]):
                raise ValueError(f"Gradient receipt differs from registration for {identifier}")
            order = receipt["lora_gradient_order"]
            offset = 0
            names = [entry["name"] for entry in order]
            if len(order) != 384 or names != sorted(set(names)):
                raise ValueError(f"Incorrect LoRA tensor inventory for {identifier}")
            for entry in order:
                if entry["offset"] != offset or entry["count"] != math.prod(entry["shape"]):
                    raise ValueError(f"Broken LoRA factor layout for {identifier}")
                offset += entry["count"]
            order_digest = hashlib.sha256(json.dumps(order, sort_keys=True).encode()).hexdigest()
            start = read(attempt / "start.json")
            fits[identifier].update(receipt_sha256=receipt_sha,
                                    lora_gradients_sha256=receipt["lora_gradients_sha256"],
                                    lora_gradient_order_sha256=order_digest,
                                    lora_initial_sha256=receipt["lora_initial_sha256"],
                                    view_schedule_sha256=receipt["view_schedule_sha256"],
                                    worker_sha256=start["source_sha256"])
            completed[identifier] = (model, receipt)
    return fits, completed


def signed_metrics(reference, comparison, reference_meta, comparison_meta):
    a = reference.astype(np.float64)
    b = comparison.astype(np.float64)
    a_l2, b_l2 = (float(np.sqrt(np.sum(value * value))) for value in (a, b))
    delta = b - a
    distance = float(np.sqrt(np.sum(delta * delta)))
    joint_support = (a != 0) & (b != 0)
    sign_count = int(joint_support.sum())
    sign_match = int((joint_support & (np.signbit(a) == np.signbit(b))).sum())
    return dict(signed_cosine=float(np.clip(np.sum(a * b) / (a_l2 * b_l2), -1, 1)) if a_l2 and b_l2 else None,
                reference_relative_l2=distance / a_l2 if a_l2 else None,
                difference_l2=distance, exactly_equal=np.array_equal(reference, comparison),
                reference_applied_l2=a_l2, comparison_applied_l2=b_l2,
                reference_preclip_l2=reference_meta["preclip_norm"], comparison_preclip_l2=comparison_meta["preclip_norm"],
                reference_zero_elements=int((a == 0).sum()), comparison_zero_elements=int((b == 0).sum()),
                joint_nonzero_elements=sign_count, joint_same_sign_elements=sign_match,
                joint_sign_agreement=sign_match / sign_count if sign_count else None,
                reference_vector_sha256=reference_meta["sha256"], comparison_vector_sha256=comparison_meta["sha256"])


def comparisons(plan, jobs, fits, completed):
    cells = {(job["slug"], job["seed"], job["origin"], job["arm"], job["duplicate"]): job["id"] for job in jobs}
    pairs = []

    @lru_cache(maxsize=4)
    def load(identifier):
        model, receipt = completed[identifier]
        path = model / "lora_gradients.npz"
        if sha(path) != receipt["lora_gradients_sha256"]:
            raise ValueError(f"Signed gradient archive changed for {identifier}")
        with np.load(path, allow_pickle=False) as packet:
            if set(packet.files) != CAPTURE_STEPS:
                raise ValueError(f"Signed gradient steps differ for {identifier}")
            arrays = {name: packet[name] for name in packet.files}
        order = receipt["lora_gradient_order"]
        length = order[-1]["offset"] + order[-1]["count"]
        for step, vector in arrays.items():
            record = receipt["lora_gradient_steps"][step]
            preclip = record["preclip_norm"]
            if (vector.shape != (length,) or vector.dtype != np.float32 or not np.isfinite(vector).all()
                    or length != record["count"] or record["dtype"] != "float32"
                    or not math.isfinite(preclip) or preclip < 0
                    or hashlib.sha256(vector.tobytes()).hexdigest() != record["sha256"]):
                raise ValueError(f"Invalid signed gradient vector {identifier}/{step}")
        return arrays

    def add(kind, condition, reference, comparison):
        a, b = cells[reference], cells[comparison]
        present = a in completed and b in completed
        row = dict(kind=kind, condition=condition, site=reference[0], seed=reference[1],
                   reference=a, comparison=b, status="completed" if present else "missing", steps={})
        pairs.append(row)
        if not present:
            return
        _, a_receipt = completed[a]
        _, b_receipt = completed[b]
        fit_keys = ("input_sha256", "lora_gradient_order_sha256", "lora_initial_sha256", "view_schedule_sha256")
        camera_keys = ("rgb", "intrinsics", "original_w2c")
        a_inputs = a_receipt["model_input_array_sha256"]
        b_inputs = b_receipt["model_input_array_sha256"]
        if (any(fits[a][key] != fits[b][key] for key in fit_keys)
                or any(a_inputs[key] != b_inputs[key] for key in camera_keys)
                or a_receipt["view_permutations"] != b_receipt["view_permutations"]):
            raise ValueError(f"Paired initialization, observation, order or RNG differs: {a}, {b}")
        row["reference_npz_sha256"] = fits[a]["lora_gradients_sha256"]
        row["comparison_npz_sha256"] = fits[b]["lora_gradients_sha256"]
        row["lora_gradient_order_sha256"] = fits[a]["lora_gradient_order_sha256"]
        a_vectors, b_vectors = load(a), load(b)
        for step in sorted(CAPTURE_STEPS, key=lambda name: int(name.partition("_")[2])):
            d = signed_metrics(a_vectors[step], b_vectors[step],
                               a_receipt["lora_gradient_steps"][step], b_receipt["lora_gradient_steps"][step])
            for prefix, receipt in (("reference", a_receipt), ("comparison", b_receipt)):
                if not math.isclose(d[f"{prefix}_applied_l2"], receipt["lora_gradient_steps"][step]["applied_norm"],
                                    rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError(f"Reported gradient norm differs for {a}, {b}, {step}")
            row["steps"][step] = d

    for slug in plan["model_sites"]:
        for seed in plan["seeds"]:
            for arm in plan["arms"]:
                add("origin", arm, (slug, seed, "original", arm, False), (slug, seed, "plus1", arm, False))
            for origin in ("original", "plus1"):
                add("arm", origin, (slug, seed, origin, "stock", False), (slug, seed, origin, "stable", False))
            if seed == plan["repeat"]["seed"]:
                for arm in plan["arms"]:
                    add("repeat", arm, (slug, seed, "original", arm, False), (slug, seed, "original", arm, True))
    return pairs


def summaries(pairs):
    rows = []
    for kind, condition in sorted({(row["kind"], row["condition"]) for row in pairs}):
        group = [row for row in pairs if row["kind"] == kind and row["condition"] == condition]
        completed = [row for row in group if row["status"] == "completed"]
        stages = {}
        for name in sorted(CAPTURE_STEPS, key=lambda step: int(step.partition("_")[2])):
            stages[name] = {}
            for stat in ("signed_cosine", "reference_relative_l2", "difference_l2", "joint_sign_agreement"):
                values = [row["steps"][name][stat] for row in completed if row["steps"][name][stat] is not None]
                stages[name][stat] = dict(median=median(values) if values else None, defined_pairs=len(values))
        rows.append(dict(kind=kind, condition=condition, planned_pairs=len(group), completed_pairs=len(completed),
                         steps=stages))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan, _, jobs = registration()
    fits, completed = records(args.scratch, jobs)
    pairs = comparisons(plan, jobs, fits, completed)
    seal(args.out, dict(study=plan["study"], manifest_sha256=sha(MANIFEST),
                        reducer_sha256=sha(Path(__file__)), planned_fits=len(jobs),
                        completed_fits=len(completed), planned_pairs=len(pairs),
                        completed_pairs=sum(row["status"] == "completed" for row in pairs),
                        definitions=dict(
                            norm="Euclidean norm of the single concatenated post-clipping gradient vector",
                            reference_relative_l2="L2(comparison minus reference) divided by L2(reference)",
                            signed_cosine="Dot product divided by both vector norms",
                            joint_sign_agreement="Fraction of equal signs among elements nonzero in both vectors",
                            undefined="Null when a metric's denominator is zero",
                            origin_reference="Original world origin",
                            arm_reference="Stock arithmetic",
                            repeat_reference="Preregistered primary fit under the same condition",
                        ), fits=fits, pairs=pairs, summaries=summaries(pairs)))
    print(f"Reduced {len(completed)}/{len(jobs)} fits and saved {args.out}")


if __name__ == "__main__":
    main()
