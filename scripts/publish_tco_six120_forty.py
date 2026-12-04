"""Export sealed forty-step attempt ledgers and verify them using only public data."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_six120_forty_v1"
RESULTS = ROOT / "results" / STUDY
PUBLIC = RESULTS / "public"
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
ARMS = ("PackedStorage40", "NativeTCO40")
STATUS = {"completed", "timeout", "oom", "method_error", "late", "infrastructure_error"}
METRICS = ("cold_seconds", "scene_seconds", "supplied_scene_seconds", "peak_allocated", "peak_reserved",
           "supplied_peak_allocated", "supplied_peak_reserved", "allocation_retries", "oom_count")
FIELDS = ("id", "slug", "deployment", "pass_name", "window_ordinal", "within_block_position", "status",
          "score_status", "steps", "readout_update", "completed_adam_updates", "seed", "occupied_seconds",
          "start_sha256", "terminal_sha256", "receipt_sha256", "score_sha256", "predictions_sha256",
          "readouts_sha256", "failure_stage", "input_file_sha256", "input_sha256", "reference_file_sha256",
          "reference_sha256", "site_group", "recording", "camera_head_calls", "adam_state_counts", "cap_mib",
          "policy_arm", "depth_backward", "direct_parameter_restore", "depth_storage_path_counts", *METRICS)
GEOMETRY = ("accuracy_mm", "completeness_mm", "valid_points", "emitted_points", "protocol")
SCORE_PROTOCOL = "upstream_Umeyama_then_rigid_ICP_0.1m_then_nearest_neighbor"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read(path):
    payload = path.read_bytes()
    return json.loads(payload), sha(payload)


def digest(value):
    return sha(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("ascii"))


def pin(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def cohort(registration, dataset):
    predecessor = registration["predecessor"]["public_registration"]
    prior, original_sha = read(ROOT / predecessor["path"])
    entry = registration["cohort"]["datasets"][dataset]
    original = prior["datasets"][dataset]
    require(original_sha == predecessor["sha256"] and original["manifest_sha256"] == entry["original_shard_sha256"],
            f"Predecessor cohort pin differs for {dataset}")
    identities = []
    fields = registration["cohort"]["window_hash_digest"]["fields"]
    schedule = []
    index = registration["cohort"]["dataset_dispatch_order"].index(dataset)
    for position, (window, _) in enumerate(original["schedule"]):
        identities.append([dict(window, window_ordinal=position + 1)[k] for k in fields])
        schedule.append((window, position + 1, ARMS if (index + position) % 2 == 0 else ARMS[::-1]))
    require(len(schedule) == entry["windows"] == 20 and digest(identities) == entry["ordered_window_hashes_sha256"],
            f"Frozen window identities differ for {dataset}")
    return schedule


def check_pass(record, schedule, phase, dataset, registration):
    require(record["dataset"] == dataset and record["pass"] == phase
            and record["study_sha256"] == registration["full_registration_sha256"]
            and all(pin(record[k]) for k in ("rows_sha256", "predictions_sha256", "dataset_manifest_sha256")),
            f"Seal pins differ for {dataset}/{phase}")
    expected = [(window, ordinal, position, arm) for window, ordinal, order in schedule
                for position, arm in enumerate(order, 1)]
    rows = record["attempts"]
    require(len(rows) == len(expected), f"Wrong attempt count for {dataset}/{phase}")
    permutations = {}
    for row, (window, ordinal, position, arm) in zip(rows, expected, strict=True):
        slug = window["slug"]
        identifier = f"six120forty_{dataset}_{slug}_{arm}_{phase}"
        require(row["id"] == identifier and row["pass_name"] == phase and row["deployment"] == arm
                and row["within_block_position"] == position and row["window_ordinal"] == ordinal,
                f"Attempt order differs for {identifier}")
        for field in ("slug", "site_group", "recording", "input_file_sha256", "input_sha256",
                      "reference_file_sha256", "reference_sha256"):
            require(row.get(field) == window.get(field), f"Wrong {field} for {identifier}")
        require(row["seed"] == registration["optimizer"]["seed"] and row["steps"] == row["readout_update"] == 40,
                f"Wrong seed or scheduled horizon for {identifier}")
        require(row["status"] in STATUS and number(row["occupied_seconds"])
                and all(pin(row[k]) for k in ("start_sha256", "terminal_sha256")), f"Invalid attempt {identifier}")
        if row["status"] != "completed":
            require(row["score_status"] == "prediction_missing" and not any(k in row for k in
                    ("completed_adam_updates", "geometry", "score_sha256", "receipt_sha256")),
                    f"Missing prediction has model or score data for {identifier}")
            continue
        require(row["completed_adam_updates"] == 40 and row["policy_arm"] == "Full10"
                and row["camera_head_calls"] == 42 and row["adam_state_counts"] == {"prefix_40": 192, "suffix_40": 192}
                and row["cap_mib"] == registration["limits"]["allocator_cap_mib"], f"Wrong live model for {identifier}")
        packed = arm == ARMS[0]
        depth_paths = row["depth_storage_path_counts"]
        require(row["direct_parameter_restore"] is packed
                and row["depth_backward"] == ("source_storage" if packed else "ordinary")
                and set(depth_paths) <= {"compressed", "dense_fallback", "zero"}
                and all(type(count) is int and count > 0 for count in depth_paths.values())
                and sum(depth_paths.values()) == (40 if packed else 0), f"Wrong execution mode for {identifier}")
        require(all(pin(row[k]) for k in ("receipt_sha256", "score_sha256", "predictions_sha256", "readouts_sha256",
                                         "source_permutations_sha256")) and all(number(row[k]) for k in METRICS),
                f"Invalid model or metric receipt for {identifier}")
        order_pin = row["source_permutations_sha256"]
        require(permutations.setdefault(slug, order_pin) == order_pin, f"Source permutations differ for {slug}/{phase}")
        if row["score_status"] == "scored":
            require(set(row["geometry"]) == {"native", "supplied"}, f"Missing geometry modes for {identifier}")
            for metrics in row["geometry"].values():
                require(metrics["protocol"] == SCORE_PROTOCOL
                        and metrics["valid_points"] == sum(window["valid_reference_points_per_view"])
                        and all(number(metrics[k]) for k in GEOMETRY if k != "protocol")
                        and metrics["emitted_points"] > 0, f"Incomparable geometry for {identifier}")
        else:
            require(row["score_status"] == "score_error" and "geometry" not in row, f"Invalid score for {identifier}")
    return {row["slug"] for row in rows if row["status"] == "timeout"}


def check_ledger(ledger, registration, registration_sha, dataset, complete=False):
    require(ledger["registration_sha256"] == registration_sha, f"Wrong public registration for {dataset}")
    schedule = cohort(registration, dataset)
    first = ledger["first"]
    timeouts = check_pass(first, schedule, "first", dataset, registration)
    retry = ledger.get("retry")
    if retry is not None:
        require(pin(retry["eligibility_sha256"]), f"Invalid retry eligibility pin for {dataset}")
        scheduled = [(window, ordinal, order[::-1]) for window, ordinal, order in schedule if window["slug"] in timeouts]
        check_pass(retry, scheduled, "retry", dataset, registration)
    require(not complete or retry is not None, f"Retry coverage still pending for {dataset}")
    return len(first["attempts"]), len(retry["attempts"]) if retry else 0


def release_pass(dataset, phase, manifest, manifest_sha):
    directory = RESULTS / dataset if phase == "first" else RESULTS / "retry" / dataset
    private = Path(manifest["private_root"]) / phase
    scoped = MANIFEST.with_suffix("") / phase / f"{dataset}.json"
    return release_sealed_pass(dataset, phase, directory, scoped, private, manifest_sha)


def release_sealed_pass(dataset, phase, directory, scoped, private, manifest_sha):
    score_rows, rows_sha = read(directory / "rows.json")
    predictions, predictions_sha = read(directory / "predictions.json")
    _, scoped_sha = read(scoped)
    require(score_rows["predictions_sha256"] == predictions_sha and all(
        (record["dataset"], record["study_sha256"], record["dataset_manifest_sha256"]) ==
        (dataset, manifest_sha, scoped_sha) for record in (score_rows, predictions)), f"Wrong private seals for {dataset}/{phase}")
    attempts = []
    for row, prediction in zip(score_rows["rows"], predictions["rows"], strict=True):
        identifier = row["id"]
        require(all(row[k] == v for k, v in prediction.items()), f"Prediction/score row differs for {identifier}")
        attempt_path = private / "cases" / dataset / identifier / "attempt01"
        start, start_sha = read(attempt_path / "start.json")
        terminal, terminal_sha = read(attempt_path / "terminal.json")
        require(start["id"] == terminal["id"] == identifier and start["registration_sha256"] == manifest_sha
                and start["dataset_manifest_sha256"] == scoped_sha and start_sha == row["start_sha256"]
                and terminal_sha == row["terminal_sha256"] and terminal["status"] == row["status"]
                and terminal["occupied_seconds"] == row["occupied_seconds"], f"Wrong attempt seal for {identifier}")
        slim = {k: row[k] for k in FIELDS if k in row and row[k] is not None}
        if row["status"] == "completed":
            receipt, receipt_sha = read(attempt_path / "model" / "complete.json")
            score, score_sha = read(private / "scores" / dataset / f"{identifier}.json")
            orders = row["view_permutations"]
            require(receipt_sha == row["receipt_sha256"] == terminal["complete_sha256"] == score["model_receipt_sha256"]
                    and score_sha == row["score_sha256"] and receipt["id"] == score["id"] == identifier
                    and score["status"] == row["score_status"] and score.get("geometry") == row.get("geometry")
                    and orders == receipt["view_permutations"] and len(orders) == 40
                    and all(sorted(order) == list(range(5)) for order in orders), f"Wrong model or score seal for {identifier}")
            slim["source_permutations_sha256"] = digest(orders)
            if row["score_status"] == "scored":
                slim["geometry"] = {mode: {k: values[k] for k in GEOMETRY} for mode, values in row["geometry"].items()}
        attempts.append(slim)
    return dict(dataset=dataset, **{"pass": phase}, study_sha256=manifest_sha, rows_sha256=rows_sha,
                predictions_sha256=predictions_sha, dataset_manifest_sha256=scoped_sha, attempts=attempts)


def publish(registration, registration_sha, dataset):
    manifest, manifest_sha = read(MANIFEST)
    require(manifest_sha == registration["full_registration_sha256"], "Wrong full registration")
    ledger = dict(registration_sha256=registration_sha, first=release_pass(dataset, "first", manifest, manifest_sha))
    if (RESULTS / "retry" / dataset / "rows.json").is_file():
        eligibility, eligibility_sha = read(RESULTS / "retry" / "eligibility.json")
        group = eligibility["groups"][dataset]
        actual = {}
        for row in ledger["first"]["attempts"]:
            if row["status"] == "timeout":
                actual.setdefault(row["slug"], []).append(row["deployment"])
        require(eligibility["study_sha256"] == manifest_sha and group["first_rows"]["sha256"] == ledger["first"]["rows_sha256"]
                and group["timeout_arms"] == actual, f"Wrong private retry eligibility for {dataset}")
        ledger["retry"] = dict(release_pass(dataset, "retry", manifest, manifest_sha), eligibility_sha256=eligibility_sha)
    check_ledger(ledger, registration, registration_sha, dataset)
    path = PUBLIC / f"{dataset}.json"
    if path.exists():
        old, _ = read(path)
        require(all(ledger.get(k) == v for k, v in old.items()), f"Published attempts already differ for {dataset}")
        if ledger == old:
            return
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes((json.dumps(ledger, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "verify"))
    parser.add_argument("datasets", nargs="*", help="Default to all registered datasets")
    parser.add_argument("--complete", action="store_true", help="Require both pass seals for every selected dataset")
    args = parser.parse_args()
    registration, registration_sha = read(PUBLIC / "registration.json")
    order = registration["cohort"]["dataset_dispatch_order"]
    require(set(args.datasets) <= set(order), "Unknown dataset")
    eligibilities = set()
    for dataset in args.datasets or order:
        if args.action == "publish":
            publish(registration, registration_sha, dataset)
        ledger, digest = read(PUBLIC / f"{dataset}.json")
        first, retry = check_ledger(ledger, registration, registration_sha, dataset, args.complete)
        if "retry" in ledger:
            eligibilities.add(ledger["retry"]["eligibility_sha256"])
        print(f"{dataset} {first} first-pass attempts, {retry} retry attempts, SHA-256 {digest}")
    require(len(eligibilities) <= 1, "Selected ledgers use different retry eligibility seals")


if __name__ == "__main__":
    main()
