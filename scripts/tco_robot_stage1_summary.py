"""Publish raw window measurements, reset comparisons and score joins for Stage 1."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from tco_final_ln_protocol import read, sha
from tco_robot_stage1 import PRIVATE, ROOT, STAGE


def receipt(path):
    return read(path) if path.exists() else {}


def collect():
    sessions = []
    for attempt in sorted(PRIVATE.iterdir()):
        if not (attempt/"plan.json").exists() or not (attempt/"start.json").exists():
            continue
        plan = read(attempt/"plan.json")
        start = read(attempt/"start.json")
        terminal = receipt(attempt/"terminal.json")
        cases = {window["id"]: window for window in terminal.get("windows", [])}
        windows = []
        for window in plan["windows"]:
            job = window["job"]
            identifier = job["id"]
            directory = attempt/"windows"/identifier
            output = receipt(directory/"complete.json")
            failed = receipt(directory/"failed.json")
            score_path = STAGE/"scores"/f"{attempt.name}_{identifier}.json"
            row = dict(job, arm=plan["arm"], residency=job["mode"],
                       status=cases.get(identifier, {}).get("status", "running"))
            if output:
                row.update(output, receipt_sha256=sha(directory/"complete.json"),
                           prediction_sha256=sha(directory/"prediction.npz"))
                row["timer_boundary"] = "cpu_map_ready" if "service_through_reset_seconds" in output else "audited_cpu_map_ready"
                if row["timer_boundary"] == "cpu_map_ready" and row["mode"] == "fresh":
                    row["process_model_startup_and_packet_ready_seconds"] = row["init_seconds"]+row["packet_ready_seconds"]
            if failed:
                row.update(failed)
                if failed["error_type"] == "OutOfMemoryError":
                    row["status"] = "oom"
                if failed["error_type"] == "WindowTimeout":
                    row["status"] = "timeout"
            if row["status"] == "no_receipt" and terminal and not directory.exists():
                row["status"] = "unstarted"
            if score_path.exists():
                row["score"] = read(score_path)
            windows.append(row)
        sessions.append(dict(name=attempt.name, plan_sha256=sha(attempt/"plan.json"), start=start,
                             terminal=terminal, windows=windows))
    controls = []
    original = ROOT/".build/tco_robot_probe/model/complete.json"
    if original.exists():
        r = read(original)
        controls.append(dict(label="existing_worker_fresh_probe", complete_sha256=sha(original),
                             receipt=r, score=receipt(STAGE/"scores/original_packed_0061.json")))
    return dict(sessions=sessions, controls=controls)


def archived_comparators():
    register_path = ROOT/"manifests/tco_fixed_camera_cache10_v1.json"
    rows_path = ROOT/"results/tco_fixed_camera_cache10_v1/gpu_rows.json"
    register, scores, registered_inputs = read(register_path), read(rows_path), read(STAGE/"inputs.json")
    if scores["registration_sha256"] != sha(register_path):
        raise ValueError("Archived scores disagree with the locked registration")
    dependency_names = ("configs/7scenes_baseline.yaml", "scripts/tco_frozen_prefix.py",
                        "scripts/tco_two_track_hybrid.py")
    if any(sha(ROOT/name) != register["pins"][name] for name in dependency_names):
        raise ValueError("Archived baseline initialization or objective has changed")
    records = []
    for stimulus, identifier in (("office", "office__seq-02_7_Full10"),
                                 ("courtyard", "courtyard_7_Full10")):
        job = next(j for j in register["jobs"] if j["id"] == identifier)
        score = next(s for s in scores["rows"] if s["id"] == identifier and s["readout"] == "native")
        packet = registered_inputs[stimulus]
        if (packet["model_sha256"] != job["input_file_sha256"] or
                packet["reference_sha256"] != job["reference_file_sha256"] or
                score["input_sha256"] != packet["job"]["input_sha256"] or
                score["reference_sha256"] != job["reference_sha256"] or
                score["seed"] != 7 or score["steps"] != 10):
            raise ValueError("Archived native result differs in registered inputs or arm")
        records.append(dict(stimulus=stimulus, id=identifier, readout="native", seed=7, steps=10,
             accuracy_mm=score["accuracy_mm"], completeness_mm=score["completeness_mm"],
             protocol=score["protocol"], reference_sha256=score["reference_sha256"],
             input_sha256=score["input_sha256"], source="patch_embed_streamed_after_initial_tokens",
             model_receipt_sha256=score["model_receipt_sha256"], report_sha256=sha(rows_path),
             registration_sha256=sha(register_path), model=register["model"],
             runtime=register["runtime"], validated_dependency_pins={n: register["pins"][n] for n in dependency_names}))
    return records


def summarize(raw):
    rows = [w for s in raw["sessions"] for w in s["windows"] if w["status"] == "completed" and w["role"] == "timed"]
    grouped = {}
    for row in rows:
        key = (row["arm"], row["stimulus"], row["mode"])
        grouped.setdefault(key, []).append(row)
    reset = []
    for (arm, stimulus, mode), values in sorted(grouped.items()):
        record = dict(arm=arm, stimulus=stimulus, mode=mode, count=len(values),
                      timings_seconds=[v["seconds"] for v in values],
                      timing_median_seconds=median(v["seconds"] for v in values),
                      timer_boundaries=[v["timer_boundary"] for v in values],
                      peak_allocated_bytes=[v["peak_allocated"] for v in values],
                      peak_reserved_bytes=[v["peak_reserved"] for v in values],
                      initial_factor_hashes=sorted({v["initial_factor_sha256"] for v in values}),
                      initial_optimizer_states=[v["initial_optimizer_states"] for v in values],
                      output_hashes=[v["output_sha256"] for v in values],
                      same_view_schedule=all(v["view_permutations"] == values[0]["view_permutations"] for v in values))
        for field in ("accuracy_mm", "completeness_mm"):
            record[field] = [value["score"]["native"][field] for value in values if "score" in value]
        reset.append(record)

    ratios = []
    for (arm, stimulus, mode), values in sorted(grouped.items()):
        if arm != "PackedStorage10" or (native := grouped.get(("TCO10", stimulus, mode))) is None:
            continue
        if not all("score" in v for v in [*values, *native]):
            continue
        ratios.append(dict(stimulus=stimulus, mode=mode, packed_slots=len(values), native_slots=len(native),
            **{f"{field}_packed_over_native":mean(v["score"]["native"][field] for v in values) /
               mean(v["score"]["native"][field] for v in native) for field in ("accuracy_mm", "completeness_mm")}))
    return dict(groups=reset, geometry_ratios=ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="baseline")
    args = parser.parse_args()
    raw = collect()
    composite = dict(raw, **summarize(raw), archived_native=archived_comparators())
    path = STAGE / (args.name+".json")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(composite, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    main()
