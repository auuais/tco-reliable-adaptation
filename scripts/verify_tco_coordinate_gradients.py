"""Verify the portable signed-gradient report against the public fit ledger."""

import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_coordinate_invariance_v1"
PUBLIC = ROOT / "results" / STUDY
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
STEPS = ("step_1", "step_3", "step_10")
METRICS = ("signed_cosine", "reference_relative_l2", "difference_l2", "joint_sign_agreement")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def hex_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def near(value, expected, tolerance=1e-12):
    if expected is None:
        return value is None
    return type(value) in (int, float) and math.isclose(value, expected, rel_tol=1e-10, abs_tol=tolerance)


def verify_step(data, reference, comparison, step, context):
    a, b, distance = (data[key] for key in ("reference_applied_l2", "comparison_applied_l2", "difference_l2"))
    n = reference["lora_gradient_steps"][step]["count"]
    a_zero, b_zero, support, same = (data[key] for key in ("reference_zero_elements", "comparison_zero_elements",
                                                         "joint_nonzero_elements", "joint_same_sign_elements"))
    require(all(type(count) is int for count in (n, a_zero, b_zero, support, same)) and n > 0
            and 0 <= a_zero <= n and 0 <= b_zero <= n
            and max(0, n - a_zero - b_zero) <= support <= min(n - a_zero, n - b_zero)
            and 0 <= same <= support and near(data["joint_sign_agreement"], same / support if support else None),
            f"{context}: signed element counts")
    require(all(number(value) for value in (a, b, distance)) and (a == 0) == (a_zero == n)
            and (b == 0) == (b_zero == n), f"{context}: invalid gradient norm")
    slack = 1e-13 * max(a, b, distance)
    require(abs(a - b) - slack <= distance <= a + b + slack
            and data["exactly_equal"] is (distance == 0)
            and near(data["reference_relative_l2"], distance / a if a else None),
            f"{context}: difference or relative L2")
    if a and b:
        scale = max(a, b, distance)
        x, y, z = a / scale, b / scale, distance / scale
        cosine = max(-1, min(1, (x * x + y * y - z * z) / (2 * x * y)))
        # Cancellation in the norm identity grows when the norms differ.
        cosine_slack = 8 * sys.float_info.epsilon / (x * y)
        require(near(data["signed_cosine"], cosine, tolerance=max(1e-12, cosine_slack))
                and -1 <= data["signed_cosine"] <= 1, f"{context}: signed cosine")
    else:
        require(data["signed_cosine"] is None, f"{context}: cosine with a zero norm")
    for side, fit, applied in (("reference", reference, a), ("comparison", comparison, b)):
        preclip = data[f"{side}_preclip_l2"]
        vector_sha = data[f"{side}_vector_sha256"]
        recorded = fit["lora_gradient_steps"][step]
        require(number(preclip) and hex_sha(vector_sha) and recorded["sha256"] == vector_sha
                and recorded["count"] == n and recorded["dtype"] == "float32"
                and near(preclip, recorded["preclip_norm"]) and near(applied, recorded["applied_norm"]),
                f"{context}: {side} vector receipt")


def design(manifest):
    names, pairs = {}, {}
    repeat_seed = manifest["repeat"]["seed"]
    for site, seed, origin, arm in product(manifest["model_sites"], manifest["seeds"],
                                           ("original", "plus1"), manifest["arms"]):
        key = (site, seed, origin, arm)
        name = f"{site}_{seed}_{origin}_{arm}"
        names[key + (False,)] = name
        if seed == repeat_seed and origin == "original":
            names[key + (True,)] = name + "_repeat"
    for site, seed in product(manifest["model_sites"], manifest["seeds"]):
        for arm in manifest["arms"]:
            original = names[(site, seed, "original", arm, False)]
            pairs["origin", arm, site, seed] = (original, names[(site, seed, "plus1", arm, False)])
            if seed == repeat_seed:
                pairs["repeat", arm, site, seed] = (original, names[(site, seed, "original", arm, True)])
        for origin in ("original", "plus1"):
            pairs["arm", origin, site, seed] = (names[(site, seed, origin, "stock", False)],
                                                names[(site, seed, origin, "stable", False)])
    return names, pairs


def verify_fits(runs, fits, names, manifest):
    require(set(runs) == set(fits) == set(names.values()), "Registered fit inventory")
    complete = set()
    digest_keys = ("receipt_sha256", "lora_gradients_sha256", "lora_initial_sha256", "view_schedule_sha256")
    for identity, name in names.items():
        fit, run = fits[name], runs[name]
        require(tuple(fit[key] for key in ("slug", "seed", "origin", "arm", "duplicate")) == identity
                and tuple(run[key] for key in ("site", "seed", "origin", "arm", "repeat")) == identity,
                f"{name}: fit identity")
        attempt_keys = ("attempt", "status", "terminal_sha256")
        compact = [{key: row[key] for key in attempt_keys} for row in run["attempts"]]
        require(fit["attempts"] == compact, f"{name}: attempt linkage")
        admitted = [row for row in run["attempts"] if row["status"] == "completed"]
        require(fit["completed"] is (len(admitted) == 1) and len(admitted) <= 1, f"{name}: complete fit tally")
        if admitted:
            complete.add(name)
            require(all(hex_sha(fit[key]) and fit[key] == run[key] for key in digest_keys)
                    and hex_sha(fit["lora_gradient_order_sha256"])
                    and hex_sha(fit["worker_sha256"]) and fit["worker_sha256"] == admitted[0]["model_source_sha256"]
                    and run["completed_adam_updates"] == manifest["updates"]
                    and set(run["lora_gradient_steps"]) == set(STEPS), f"{name}: completed fit linkage")
    return complete


def verify_summaries(summaries, groups):
    signatures = set()
    for summary in summaries:
        key = (summary["kind"], summary["condition"])
        require(key in groups and key not in signatures, f"{key}: summary grouping")
        signatures.add(key)
        rows = groups[key]
        selected = [row["steps"] for row in rows if row["status"] == "completed"]
        require(summary["planned_pairs"] == len(rows) and summary["completed_pairs"] == len(selected)
                and set(summary["steps"]) == set(STEPS), f"{key}: summary coverage")
        for step in STEPS:
            require(set(summary["steps"][step]) == set(METRICS), f"{key} {step}: summary metrics")
            for metric in METRICS:
                values = [row[step][metric] for row in selected if row[step][metric] is not None]
                value = summary["steps"][step][metric]
                require(value["defined_pairs"] == len(values)
                        and near(value["median"], median(values) if values else None),
                        f"{key} {step} {metric}: summary median")
    require(signatures == groups.keys(), "Missing gradient summaries")


def verify(manifest, manifest_sha, ledger, gradient):
    require(ledger["registration_sha256"] == gradient["manifest_sha256"] == manifest_sha
            and ledger["study"] == gradient["study"] == manifest["study"], "Study registration linkage")
    runs, fits = ledger["runs"], gradient["fits"]
    names, expected_pairs = design(manifest)
    complete = verify_fits(runs, fits, names, manifest)
    pair_keys = set()
    finished, groups = 0, {}
    for pair in gradient["pairs"]:
        key = tuple(pair[name] for name in ("kind", "condition", "site", "seed"))
        a, b = pair["reference"], pair["comparison"]
        context = f"{key[0]} {a} / {b}"
        require(key not in pair_keys and expected_pairs.get(key) == (a, b), f"{context}: pair design")
        pair_keys.add(key)
        complete_pair = a in complete and b in complete
        require(pair["status"] == ("completed" if complete_pair else "missing"), f"{context}: pair coverage")
        groups.setdefault(key[:2], []).append(pair)
        if not complete_pair:
            require(not pair["steps"], f"{context}: gradients attached to missing pair")
            continue
        finished += 1
        require(set(pair["steps"]) == set(STEPS)
                and pair["reference_npz_sha256"] == fits[a]["lora_gradients_sha256"]
                and pair["comparison_npz_sha256"] == fits[b]["lora_gradients_sha256"]
                and pair["lora_gradient_order_sha256"] == fits[a]["lora_gradient_order_sha256"]
                == fits[b]["lora_gradient_order_sha256"], f"{context}: pair archive or layout linkage")
        require(all(fits[a][key] == fits[b][key] for key in
                    ("input_sha256", "lora_initial_sha256", "view_schedule_sha256")), f"{context}: fit controls")
        for step in STEPS:
            verify_step(pair["steps"][step], runs[a], runs[b], step, f"{context} {step}")
    require(pair_keys == expected_pairs.keys() and gradient["planned_fits"] == len(names)
            and gradient["completed_fits"] == len(complete) and gradient["planned_pairs"] == len(expected_pairs)
            and gradient["completed_pairs"] == finished, "Fit or pair totals")
    verify_summaries(gradient["summaries"], groups)
    return len(complete), finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--fits", type=Path, default=PUBLIC / "fits.json")
    parser.add_argument("--pairs", type=Path, default=PUBLIC / "lora_gradient_pairs.json")
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    fits, pairs = verify(json.loads(raw), sha256(raw).hexdigest(), json.loads(args.fits.read_bytes()),
                         json.loads(args.pairs.read_bytes()))
    print(f"Verified {pairs} signed-gradient pairs across {fits} completed fits")


if __name__ == "__main__":
    main()
