"""Independently audit official 7-Scenes attempts from model and score receipts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAME = "tco_official_7scenes_v1"
PUBLIC = ROOT / "results" / NAME
PRIVATE = ROOT / "reports" / NAME
FRAMES = ROOT / "manifests/sevenscenes_full_kf200.json"
PACKETS = ROOT / "data/official_7scenes_v1"
HORIZONS = (10, 40)
ARMS = ("TCO", "PackedStorage")
V1 = "attempt01"
V2 = "attempt02"
MIB = 2 ** 20
FIELDS = ("Acc-mean", "Comp-mean", "NC-mean", "scene_seconds", "cold_seconds", "peak_allocated", "peak_reserved")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        hashed = sha256()
        for chunk in iter(lambda: stream.read(4 * MIB), b""):
            hashed.update(chunk)
        return hashed.hexdigest()


def verify_rows(frame_map, pins):
    records = {}
    evidence = {}
    for sequence, ids in frame_map.items():
        model_hash = digest(PACKETS / "model" / f"{sequence}.npz")
        truth_hash = digest(PACKETS / "gt" / f"{sequence}.npz")
        assert (model_hash, truth_hash) == (pins[sequence]["model_sha256"], pins[sequence]["gt_sha256"]), sequence
        for steps in HORIZONS:
            for attempt in (V1, V2):
                for arm in ARMS:
                    key = steps, sequence, attempt, arm
                    case = PRIVATE / "cases" / str(steps) / sequence / f"{arm}{steps}" / attempt
                    terminal_path = case / "terminal.json"
                    if not terminal_path.is_file():
                        continue
                    terminal = read(terminal_path)
                    job = read(case / "job.json")
                    assert (job["steps"], job["sequence"], job["arm"], job["frames"], job["seed"]) == (
                        steps, sequence, f"{arm}{steps}", ids, 42), key
                    assert job["input_file_sha256"] == model_hash and job["id"] == terminal["id"], key
                    assert terminal["stopped"] and terminal["occupied_deadline_seconds"] == 210, key
                    assert terminal["occupied_seconds"] > 0 and terminal["rental_compute_usd"] == 0, key
                    row = records[key] = {"status": terminal["status"]}
                    links = evidence[terminal_path.relative_to(PRIVATE).as_posix()] = {"terminal": digest(terminal_path)}
                    if row["status"] != "completed":
                        assert terminal["complete_sha256"] is None, key
                        continue
                    assert terminal["returncode"] == 0 and terminal["occupied_seconds"] <= 210, key
                    receipt_path = case / "complete.json"
                    assert digest(receipt_path) == terminal["complete_sha256"], key
                    receipt = read(receipt_path)
                    assert all(receipt[field] == value for field, value in job.items()), key
                    assert receipt["completed_adam_updates"] == steps and receipt["optimizer_tensors"] == 384, key
                    assert receipt["raster_shape"] == [len(ids), 3, 392, 518], key
                    assert receipt["pointcloud_shape"] == [len(ids), 392, 518, 3], key
                    assert receipt["retained_taps"] == [4, 11, 17, 23] and receipt["complete_decoder_stages"] == 24, key
                    assert receipt["frozen_patch_embed_released_after_native_extraction"], key
                    assert 0 < receipt["peak_allocated"] <= receipt["peak_reserved"] <= 8960 * MIB == receipt["cap_bytes"], key
                    assert math.isclose(receipt["scene_seconds"], receipt["placement_seconds"] + receipt["inference_seconds"]), key
                    assert 0 < receipt["scene_seconds"] <= receipt["cold_seconds"] <= terminal["occupied_seconds"], key
                    assert receipt["rental_compute_usd"] == 0 and "RTX 3080" in receipt["gpu"], key
                    rng_path = case / "lora_rng.json"
                    assert digest(rng_path) == receipt["lora_rng_sha256"] and read(rng_path)["seed"] == 42, key
                    prediction_hash = digest(case / "prediction.npz")
                    assert prediction_hash == receipt["predictions_sha256"], key
                    orders = receipt["view_permutations"]
                    assert len(orders) == steps and all(sorted(order) == list(range(len(ids))) for order in orders), key
                    tapes = receipt["depth_storage_tapes"]
                    assert len(tapes) == (steps if arm == ARMS[1] else 0), key
                    assert Counter(tape["path"] for tape in tapes) == receipt["depth_storage_path_counts"], key
                    for order, tape in zip(orders, tapes):
                        assert tape["native_views"] == len(ids) and tape["forecast"] in range(len(ids)), key
                        support = tape["actual"]
                        assert support == sorted(set(support)) and set(support) <= set(range(len(ids))), key
                        expected_path = "zero" if not support else "compressed" if support == [tape["forecast"]] else "dense_fallback"
                        assert tape["path"] == expected_path, key
                    row.update(receipt=receipt)
                    links.update(completion=terminal["complete_sha256"], prediction=prediction_hash)
                    prefix = PUBLIC if attempt == V1 else PUBLIC / "retry"
                    score_path = prefix / "scores" / str(steps) / sequence / f"{arm}{steps}.json"
                    if not score_path.is_file():
                        continue
                    score = read(score_path)
                    assert (score["steps"], score["sequence"], score["arm"], score["attempt"], score["frame_ids"]) == (
                        steps, sequence, f"{arm}{steps}", attempt, ids), key
                    assert (score["prediction_sha256"], score["ground_truth_sha256"], score["completion_receipt_sha256"]) == (
                        prediction_hash, truth_hash, terminal["complete_sha256"]), key
                    assert score["distance_unit"] == "m" and score["upstream_revision"] == "65387333877723cf99086f7f29089379dd50c59a", key
                    support = [frame["valid_pixels"] for frame in pins[sequence]["frames"]]
                    assert score["registration"]["gt_support_per_view"] == support and score["registration"]["gt_support_count"] == sum(support), key
                    assert all(math.isfinite(value) for value in score["metrics"].values()), key
                    row["values"] = {**receipt, **score["metrics"]}
                    links["score"] = digest(score_path)
    return records, evidence


def measure(rows):
    sums = {field: math.fsum(row[field] for row in rows) / len(rows) for field in FIELDS} if rows else {}
    for field in ("Acc-mean", "Comp-mean"):
        if field in sums:
            sums[field] *= 1000
    for field in ("peak_allocated", "peak_reserved"):
        if field in sums:
            sums[field] /= MIB
    return sums


def compare(pairs):
    if not pairs:
        return {"n": 0}
    left = {seq: a for seq, _, a, _ in pairs}
    right = {seq: b for seq, _, _, b in pairs}
    means = measure(list(left.values())), measure(list(right.values()))
    errors = {}
    for metric in ("Acc-mean", "Comp-mean"):
        total_baseline = math.fsum(row[metric] for row in left.values())
        changes = {seq: right[seq][metric] - row[metric] for seq, row in left.items()}
        contribution = max(changes, key=lambda seq: abs(changes[seq]))
        relative = max(changes, key=lambda seq: abs(changes[seq] / left[seq][metric]))
        removed = total_baseline - left[contribution][metric]
        errors[metric] = dict(change_percent=100 * math.fsum(changes.values()) / total_baseline,
                              largest_absolute_contribution_sequence=contribution,
                              max_contribution_mm=1000 * changes[contribution],
                              max_contribution_to_aggregate_percentage_points=100 * changes[contribution] / total_baseline,
                              without_largest_contribution_change_percent=100 * math.fsum(
                                  v for seq, v in changes.items() if seq != contribution) / removed if removed > 0 else None,
                              largest_relative_change_sequence=relative,
                              largest_relative_change_percent=100 * changes[relative] / left[relative][metric])
    ratios = {f: math.exp(math.fsum(math.log(right[seq][f]) - math.log(left[seq][f]) for seq in left) / len(left))
              for f in ("scene_seconds", "cold_seconds", "peak_allocated", "peak_reserved")}
    return dict(n=len(pairs), selected_attempt=dict((seq, attempt) for seq, attempt, _, _ in pairs),
                marginal_means=dict(zip(ARMS, means)), error=errors, packed_over_standard_geometric=ratios,
                warm_speedup=1 / ratios["scene_seconds"], allocated_saving_percent=100 * (1 - ratios["peak_allocated"]),
                warm_faster_pairs=sum(right[seq]["scene_seconds"] < left[seq]["scene_seconds"] for seq in left),
                lower_allocated_pairs=sum(right[seq]["peak_allocated"] < left[seq]["peak_allocated"] for seq in left),
                both_errors_within_5_percent=sum(all(right[seq][f] <= 1.05 * left[seq][f] for f in ("Acc-mean", "Comp-mean"))
                                                 for seq in left))


def largest_delivered_errors(rows):
    result = {}
    for metric in ("Acc-mean", "Comp-mean"):
        if rows:
            worst = max(rows, key=lambda row: row[metric])
            total = math.fsum(row[metric] for row in rows)
            result[metric] = dict(sequence=worst["sequence"], error_mm=1000 * worst[metric],
                                  percent_of_summed_error=100 * worst[metric] / total)
    return result


def summarize_horizon(steps, frame_map, records):
    by_attempt = {}
    out = {}
    for attempt in (V1, V2):
        by_attempt[attempt] = pairs = {}
        statuses = {arm: Counter() for arm in ARMS}
        scored = {arm: [] for arm in ARMS}
        packed_paths = Counter()
        forecast_agrees = packed_calls = compressed_source_agrees = 0
        for seq in frame_map:
            values = {}
            for arm in ARMS:
                row = records.get((steps, seq, attempt, arm))
                if row is None:
                    continue
                statuses[arm][row["status"]] += 1
                if "values" in row:
                    values[arm] = row["values"]
                    scored[arm].append(row["values"])
                if arm == ARMS[1] and "receipt" in row:
                    receipt = row["receipt"]
                    for order, tape in zip(receipt["view_permutations"], receipt["depth_storage_tapes"]):
                        packed_calls += 1
                        packed_paths[tape["path"]] += 1
                        forecast_agrees += order[0] == tape["forecast"]
                        compressed_source_agrees += tape["path"] == "compressed" and tape["actual"] == [order[0]]
            if len(values) == 2:
                left, right = (values[arm] for arm in ARMS)
                for field in ("view_permutations", "lora_rng_sha256", "lora_initial_sha256", "input_file_sha256", "frames", "configuration"):
                    assert left[field] == right[field], (steps, seq, attempt, field)
                pairs[seq] = (seq, attempt, left, right)
        out[attempt] = dict(terminal_statuses=statuses, delivered={arm: {"n": len(rows), **measure(rows),
                            "largest_errors": largest_delivered_errors(rows)}
                            for arm, rows in scored.items()}, matched=compare(list(pairs.values())),
                            packed_storage_paths=packed_paths, packed_tape_updates=packed_calls,
                            forecasts_equal_sampled_source=forecast_agrees,
                            compressed_paths_equal_sampled_source=compressed_source_agrees)
    expected_retry = {seq for seq in frame_map for arm in ARMS
                      if records.get((steps, seq, V1, arm), {}).get("status") == "timeout"}
    retry_seen = {seq for horizon, seq, attempt, _ in records if horizon == steps and attempt == V2}
    assert retry_seen <= expected_retry, (steps, retry_seen - expected_retry)
    earliest = {**by_attempt[V2], **by_attempt[V1]}
    out["earliest_scored_same_pass"] = compare([earliest[seq] for seq in frame_map if seq in earliest])
    out["excluded_sequences"] = [seq for seq in frame_map if seq not in earliest]
    out["expected_retry_recordings"] = [seq for seq in frame_map if seq in expected_retry]
    out["pending_terminal_or_score"] = [dict(sequence=seq, arm=arm, attempt=attempt)
        for attempt in (V1, V2) for seq in frame_map if attempt == V1 or seq in expected_retry for arm in ARMS
        if (row := records.get((steps, seq, attempt, arm))) is None or (row["status"] == "completed" and "values" not in row)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Allow interim results and write into private reports.")
    args = parser.parse_args()
    frame_map = read(FRAMES)
    pins = {row["sequence"]: row for row in read(PUBLIC / "input_audit.json")["sequences"]}
    assert set(pins) == set(frame_map) and sum(map(len, frame_map.values())) == 86
    records, evidence = verify_rows(frame_map, pins)
    panels = {str(steps): summarize_horizon(steps, frame_map, records) for steps in HORIZONS}
    final = not any(panel["pending_terminal_or_score"] for panel in panels.values())
    if not args.partial and not final:
        parser.error("Required primary or timeout-retry terminal/score evidence is pending")
    output = (PRIVATE if args.partial else PUBLIC) / "independent_audit.json"
    bundle = json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
    report = dict(status="final_verified" if final else "in_progress", source="raw terminal, model-completion, RNG and scorer receipts",
                  method="Audited the raw file hash chain; used fsum arithmetic means and exponentiated mean log differences for paired resource ratios. Selected only same-attempt scored pairs, prioritizing primary attempts.",
                  mean_units={"Acc-mean": "mm", "Comp-mean": "mm", "NC-mean": "unitless", "peak_allocated": "MiB",
                              "peak_reserved": "MiB", "scene_seconds": "s", "cold_seconds": "s"},
                  terminal_receipts=len(records), evidence_inventory_sha256=sha256(bundle).hexdigest(),
                  matched_input_audit_sha256=digest(PUBLIC / "input_audit.json"), panels=panels)
    temporary = output.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(output)
    print(f"{report['status']}: {len(records)} terminal receipts -> {output}")


if __name__ == "__main__":
    main()
