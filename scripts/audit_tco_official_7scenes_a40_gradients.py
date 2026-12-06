"""Independently check sealed A40 diagnostic trajectories and first Adam arrays."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_official_7scenes_a40_diagnostic_v1"
INBOX = ROOT / "reports" / STUDY
RESULTS = ROOT / "results" / STUDY
SCENES = ("office/seq-07", "stairs/seq-01")
POSTHOC_SCENE = "office/seq-06"
BASE = "ProjectionFP32_TapeNative"
PROJECTION = "ProjectionBF16_TapeNative"
TAPE = "ProjectionFP32_TapeSource"
BOTH = "ProjectionBF16_TapeSource"
EDGES = (("Projection with native tape", BASE, PROJECTION), ("Projection with source tape", TAPE, BOTH),
         ("Tape with FP32 projection", BASE, TAPE), ("Tape with BF16 projection", PROJECTION, BOTH),
         ("Both interventions", BASE, BOTH))
PRIMARY_IDENTITY = ("frames", "seed", "input_file_sha256", "lora_initial_sha256",
                    "lora_rng_sha256", "view_permutations", "configuration")
HEADS = "depth", "camera_poses", "intrinsics"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sealed_case(root, sequence, arm, artifacts):
    path = root / "cases" / "10" / sequence / arm / "attempt01"
    seal = path / "terminal.json"
    if not seal.exists():
        return None
    terminal = read(seal)
    if terminal["status"] != "completed":
        return None
    receipt = path / "complete.json"
    complete = read(receipt)
    if (digest(receipt) != terminal["complete_sha256"] or complete["sequence"] != sequence
            or complete["arm"] != arm or complete["steps"] != 10 or complete["completed_adam_updates"] != 10
            or complete["optimizer_tensors"] != 384 or complete["seed"] != 42
            or any(digest(path / name) != complete[key] for name, key in artifacts.items())):
        raise ValueError(f"Invalid diagnostic seal at {path}")
    return path, complete


def instrumented(root, sequence, arm):
    case = sealed_case(root, sequence, f"Instrumented_{arm}", {
        "first_adam.npz": "first_adam_sha256", "trajectory.json": "trajectory_sha256",
        "camera_depth.npz": "camera_depth_sha256",
    })
    if case is None:
        return None
    path, receipt = case
    trajectory = read(path / "trajectory.json")
    updates = trajectory["updates"]
    order = trajectory["adam_parameter_order"]
    if (len(order) != 384 or len({entry["name"] for entry in order}) != 384
            or any(int(np.prod(entry["shape"])) != entry["count"] for entry in order)
            or [row["step"] for row in updates] != list(range(1, 11))
            or [row["view_permutation"] for row in updates] != receipt["view_permutations"]
            or any(row["source_view"] != row["view_permutation"][0] for row in updates)
            or not np.isfinite([row["total"] for row in updates]).all()):
        raise ValueError(f"Invalid adapter order or update trace at {path}")
    ends = np.cumsum([entry["count"] for entry in order])
    is_b = [entry["name"].endswith(".lora_B") for entry in order]
    if sum(is_b) != 192 or sum(entry["name"].endswith(".lora_A") for entry in order) != 192:
        raise ValueError(f"Unexpected LoRA factor types at {path}")
    b_mask = np.repeat(is_b, [entry["count"] for entry in order])
    with np.load(path / "first_adam.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in ("gradient_preclip", "gradient", "delta")}
    if (any(array.shape != (ends[-1],) or array.dtype != np.float32
            or not np.isfinite(array).all() for array in arrays.values())
            or hashlib.sha256(arrays["gradient"].tobytes()).hexdigest() != updates[0]["adam_gradient_sha256"]):
        raise ValueError(f"Invalid first Adam vector at {path}")
    b_gradient = arrays["gradient"][b_mask].astype(np.float64)
    b_delta = arrays["delta"][b_mask]
    expected_delta = -0.001 * b_gradient / (np.abs(b_gradient) + 1e-8)
    preclip_norm = float(np.linalg.norm(arrays["gradient_preclip"].astype(np.float64)))
    expected_clipped = arrays["gradient_preclip"] * min(1, 1 / (preclip_norm + 1e-6))
    with np.load(path / "camera_depth.npz", allow_pickle=False) as data:
        initial = {name: hashlib.sha256(data[f"initial_{name}"].tobytes()).hexdigest() for name in HEADS}
    check = dict(
        elements=int(ends[-1]), b_elements=int(b_mask.sum()),
        initial_a_nonzero_preclip=int(np.count_nonzero(arrays["gradient_preclip"][~b_mask])),
        initial_a_nonzero_postclip=int(np.count_nonzero(arrays["gradient"][~b_mask])),
        first_a_moved=int(np.count_nonzero(arrays["delta"][~b_mask])),
        b_max_abs_delta_formula_error=float(np.max(np.abs(expected_delta - b_delta))),
        preclip_l2=preclip_norm,
        max_abs_clipping_formula_error=float(np.max(np.abs(expected_clipped - arrays["gradient"]))),
        initial_head_sha256=initial,
        artifact_sha256=receipt["first_adam_sha256"],
    )
    return receipt, order, updates, b_mask, arrays, check


def vector_difference(first, second):
    a, b = first.astype(np.float64), second.astype(np.float64)
    d = b - a
    first_norm = float(np.linalg.norm(a))
    opposite = (a != 0) & (b != 0) & (np.signbit(a) != np.signbit(b))
    weak = (np.maximum(np.abs(a), np.abs(b)) <= 1e-8) & ((a != 0) | (b != 0))
    return dict(relative_l2=float(np.linalg.norm(d) / first_norm) if first_norm else None,
                max_abs=float(np.abs(d).max()), different=int(np.count_nonzero(d)),
                opposite_sign=int(opposite.sum()), near_epsilon_elements=int(weak.sum()),
                near_epsilon_opposite_sign=int((opposite & weak).sum()))


def first_difference(left, right, extractor):
    return next((a["step"] for a, b in zip(left, right, strict=True) if extractor(a) != extractor(b)), None)


def compare(left, right):
    a, a_order, a_trace, a_b, a_arrays, a_check = left
    b, b_order, b_trace, b_b, b_arrays, b_check = right
    if any(a[key] != b[key] for key in PRIMARY_IDENTITY) or a_order != b_order or np.any(a_b != b_b):
        raise ValueError(f"Diagnostic identity or Adam parameter order changed for {a['arm']} / {b['arm']}")
    first = {
        item: first_difference(a_trace, b_trace, lambda row: row["output_fingerprints"][item])
        for item in HEADS
    }
    first.update(
        loss=first_difference(a_trace, b_trace, lambda row: row["total"]),
        postclip_gradient=first_difference(a_trace, b_trace, lambda row: row["adam_gradient_sha256"]),
        adam_factors=first_difference(a_trace, b_trace, lambda row: row["adam_factors_sha256"]),
    )
    return dict(first_differing_update=first, first_loss_delta=b_trace[0]["total"] - a_trace[0]["total"],
                frozen_head_matches={name: a_check["initial_head_sha256"][name]
                                     == b_check["initial_head_sha256"][name] for name in HEADS},
                b_vectors={key: vector_difference(a_arrays[key][a_b], b_arrays[key][b_b]) for key in a_arrays})


def replay(root):
    case = sealed_case(root, SCENES[0], "ReplayNativeGradient10",
                       {"gradient_replay.json": "gradient_replay_sha256"})
    if case is None:
        return None
    path, receipt = case
    record = read(path / "gradient_replay.json")
    permutation = receipt["view_permutations"][0]
    if record["permutation"] != permutation or record["source_view"] != permutation[0]:
        raise ValueError("Replay source view differs from the native first step")
    branches = {}
    for branch, keys in (("render_gradients", ("depth", "camera_poses", "intrinsics")),
                         ("camera_only_gradients", ("camera_poses", "intrinsics"))):
        entries = record[branch]
        if set(entries) != set(keys):
            raise ValueError("Replay operand coverage differs")
        branches[branch] = {}
        for name, entry in entries.items():
            fingerprints = entry["gradients"]
            comparators = entry["comparisons"]
            if fingerprints == [None, None, None] and not comparators:
                branches[branch][name] = dict(distinct_signed_gradients=0, max_relative_l2=None,
                                              max_opposite_fraction=None)
                continue
            if (len(fingerprints) != 3 or not all(fingerprints)
                    or {(c["first"], c["second"]) for c in comparators} != set(combinations(range(3), 2))
                    or any(a["shape"] != fingerprints[0]["shape"] or a["dtype"] != fingerprints[0]["dtype"]
                           for a in fingerprints)):
                raise ValueError(f"Incomplete replay comparisons for {branch}/{name}")
            distinct = len({a["sha256"] for a in fingerprints})
            for item in comparators:
                same = fingerprints[item["first"]]["sha256"] == fingerprints[item["second"]]["sha256"]
                if same and (item["fraction_unchanged"] != 1 or item["fraction_opposite"] != 0):
                    raise ValueError("Replay array hashes disagree with recorded difference statistics")
            norms = [pair["relative_l2"] for pair in comparators if pair["relative_l2"] is not None]
            branches[branch][name] = dict(distinct_signed_gradients=distinct,
                                         max_relative_l2=max(norms, default=None),
                                         max_opposite_fraction=max(pair["fraction_opposite"] for pair in comparators))
    return dict(sequence=SCENES[0], source_view=record["source_view"],
                permutation=permutation, receipt_sha256=receipt["gradient_replay_sha256"], branches=branches)


def markdown(report):
    out = ["# Signed gradients and first Adam updates on A40", ""]
    out += [
        "The four instrumented configurations share the same recording, checkpoint and view schedule within "
        "each scene. The audit compares signed B-factor derivatives before and after native clipping, and the "
        "first B-factor Adam updates. The sealed tensor order and the post-clip gradient fingerprints were "
        "checked against the saved arrays. Update numbers below start at 1.", "",
        "| Recording | Contrast | Preclip relative L2 | Postclip relative L2 | Adam delta relative L2 | "
        "Opposite B gradient signs, preclip | Frozen heads match | "
        "First different depth / camera / intrinsics | First different gradient / Adam |",
        "|---|---|---:|---:|---:|---:|:---:|---|---|",
    ]
    for scene, contrasts in report["contrasts"].items():
        for label, result in contrasts.items():
            stats = result["b_vectors"]
            steps = result["first_differing_update"]
            def pct(key):
                value = stats[key]["relative_l2"]
                return "—" if value is None else f"{100 * value:.4f}%"
            divergence = " / ".join(str(steps[key]) if steps[key] is not None else "—" for key in HEADS)
            update = " / ".join(str(steps[key]) if steps[key] is not None else "—"
                                for key in ("postclip_gradient", "adam_factors"))
            frozen = "Yes" if all(result["frozen_head_matches"].values()) else "No"
            out.append(f"| {scene} | {label} | {pct('gradient_preclip')} | {pct('gradient')} | "
                       f"{pct('delta')} | {stats['gradient_preclip']['opposite_sign']:,} | "
                       f"{frozen} | {divergence} | {update} |")
    if report["missing"]:
        out.extend(["", f"Completed signed evidence unavailable for {', '.join(report['missing'])}."])
    checks = [case for row in report["per_case"].values() for case in row.values()]
    if checks:
        out.extend(["", "## First-update arithmetic", "",
                    f"Across {len(checks)} instrumented cases, the largest observed count of nonzero "
                    "preclip A derivatives was "
                    f"{max(case['initial_a_nonzero_preclip'] for case in checks):,}. "
                    f"The largest count of updated A coordinates was {max(case['first_a_moved'] for case in checks):,}. "
                    "The largest absolute B-update residual against the bias-corrected first Adam formula was "
                    f"{max(case['b_max_abs_delta_formula_error'] for case in checks):.3g}. "
                    "The JSON records opposite B gradients near Adam’s 10⁻⁸ epsilon."])
    if POSTHOC_SCENE in report["per_case"]:
        out.extend(["", "Office seq-06 was selected after the primary ten-update results as a targeted "
                    "follow-up to the largest observed increase. Its instrumented contrast compares the "
                    "two endpoints of the factorial."])
    if (summary := report["native_replay"]) is not None:
        out.extend(["", "## Repeated backward passes on one fixed native graph", "",
                    f"The {summary['sequence']} replay evaluated the same three VJPs per branch. "
                    "The audit checks the replay’s signed-array fingerprints and reported summary statistics. "
                    "The replay receipt contains fingerprints and differences for the three repetitions.",
                    "",
                    "| Branch | Operand | Distinct gradients out of three | Largest relative L2 |",
                    "|---|---|---:|---:|"])
        for branch, operands in summary["branches"].items():
            for operand, item in operands.items():
                norm = item["max_relative_l2"]
                shown = "—" if norm is None else f"{100 * norm:.3g}%"
                out.append(f"| {branch.replace('_gradients', '').replace('_', ' ')} | {operand} | "
                           f"{item['distinct_signed_gradients']} | {shown} |")
    out.extend(["", "The factorial contrasts compare independently executed model trajectories. "
                "The fixed-graph replay tests renderer-path variability at one state. A paired replay "
                "of an identical signed cotangent through the native and source tapes would isolate "
                "tape arithmetic separately. [Full signed-array summaries](gradient_audit.json)"])
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, default=INBOX)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report = dict(per_case={}, contrasts={}, missing=[], native_replay=replay(args.inbox))
    roster = {scene: (BASE, PROJECTION, TAPE, BOTH) for scene in SCENES}
    registration = args.inbox / "gpu_registration.json"
    if registration.exists() and any(job["sequence"] == POSTHOC_SCENE for job in read(registration)["jobs"]):
        roster[POSTHOC_SCENE] = (BASE, BOTH)
    for scene, arms in roster.items():
        cases = {key: instrumented(args.inbox, scene, key) for key in arms}
        report["missing"].extend(f"{scene}/{key}" for key, case in cases.items() if case is None)
        report["per_case"][scene] = {key: case[-1] for key, case in cases.items() if case is not None}
        report["contrasts"][scene] = {label: compare(cases[a], cases[b]) for label, a, b in EDGES
                                      if cases.get(a) is not None and cases.get(b) is not None}
    if report["native_replay"] is None:
        report["missing"].append(f"{SCENES[0]}/ReplayNativeGradient10")
    if report["missing"] and not args.partial:
        raise RuntimeError("Incomplete sealed diagnostic evidence: " + ", ".join(report["missing"]))
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "gradient_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                    encoding="utf-8", newline="\n")
    (args.results / "gradient_audit.md").write_text(markdown(report), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
