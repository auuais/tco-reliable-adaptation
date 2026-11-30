"""Explain ten-update development outliers from the signed original arm and readout records."""
from collections import Counter
from statistics import median

from report_tco_fixed_camera_cache import ERRORS, require
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha


PUBLIC = ROOT / "results/tco_frontier_v1"
PRIVATE = ROOT / "reports/tco_frontier_v1"
OUTPUT = PUBLIC / "ten_outlier_controls"
STAGES = {
    "stage1_gpu": ("tco_frontier_v1_stage1_gpu.json", ("Full10",)),
    "projection": ("tco_frontier_projection_v1.json", ("PackedDirect10",)),
    "depth_storage": ("tco_frontier_depth_storage_v1.json", ("PackedStorage10", "Storage10")),
}
ARMS = ("Full10", "PackedDirect10", "PackedStorage10")
READOUTS = ("supplied", "shared_s0", "native")
SEEDS = (17, 117, 1017)
IDENTITY = ("dataset", "room", "frames", "steps", "seed", "input_sha256", "reference_sha256")
ARM_MATCH = ("runtime", "cap_mib", "profile", "rank", "alpha", "lora_lr", "active_counts",
             "input_file_sha256", "reference_file_sha256", "view_permutations", "initial_scale")
OFFICE_FILES = (
    "projection/retry_trace_g_office__seq-02_117_Full10.json",
    "projection/retry_trace_g_office__seq-02_1017_Full10.json",
    "adapter_telemetry/g_office__seq-02_117_Full10_20261129T1835410890000.json",
    "adapter_telemetry/replication_office__seq-02_117_PackedDirect10_20261129T1903140850000.json",
    "stage1_gpu/original_stack_samples.json",
)


def evidence():
    sources, cases = {}, {}
    for folder, (manifest, arms) in STAGES.items():
        roster, scores = ROOT / "manifests" / manifest, PUBLIC / folder / "gpu_rows.json"
        committed(roster, scores)
        sources.update({p.relative_to(ROOT).as_posix(): sha(p) for p in (roster, scores)})
        packet = read(scores)
        require(packet["registration_sha256"] == sha(roster), "Rows from another registration")
        jobs = {j["id"]: j for j in read(roster)["jobs"]}
        for row in packet["rows"]:
            if row["arm"] not in arms or row["steps"] != 10 or row["phase"] != "clean":
                continue
            job = jobs[row["id"]]
            require(all(job[k] == row[k] for k in (*IDENTITY, "arm")), "Changed signed job identity")
            key = (row["room"], row["seed"], row["arm"])
            slot = cases.setdefault(key, dict(status=row["status"], rows={}, job=job, folder=folder))
            require(slot["status"] == row["status"] and row["readout"] not in slot["rows"], "Duplicate or changed slot")
            slot["rows"][row["readout"]] = row

    for (room, seed, arm), case in cases.items():
        if case["status"] != "completed":
            continue
        rows, job = case["rows"], case["job"]
        native = rows["native"]
        require(set(rows) == set(READOUTS), "Missing signed readout")
        require(all(all(r[k] == native[k] for k in ("model_receipt_sha256", "predictions_sha256", "readouts_sha256",
                    "valid_points", "emitted_points", "protocol", "view_permutations")) for r in rows.values()),
                "Readout support or prediction differs")
        attempts = PRIVATE / case["folder"] / "cases" / job["id"]
        receipts = [p for p in attempts.glob("attempt*/model/complete.json") if sha(p) == native["model_receipt_sha256"]]
        require(len(receipts) == 1, f"Missing or ambiguous signed model receipt {room} {seed} {arm}")
        receipt = read(receipts[0])
        require(all(receipt[k] == job[k] for k in job) and receipt["view_permutations"] == native["view_permutations"] and
                receipt["completed_adam_updates"] == 10 and receipt["active_counts"] == [384] * 10 and
                receipt["runtime"]["gpu"] == "NVIDIA GeForce RTX 3080" and receipt["cap_mib"] == 8960 and
                receipt["provided_renderer_calls"] == 0 and receipt["camera_head_calls"] == 12,
                "Model receipt does not reproduce ten-update scope")
        case.update(receipt=receipt, receipt_path=receipts[0])
    for room in {key[0] for key in cases}:
        for seed in SEEDS:
            matched = [c for (r, s, _), c in cases.items() if (r, s) == (room, seed) and c["status"] == "completed"]
            if len(matched) < 2:
                continue
            static = ("valid_points", "emitted_points", "protocol")
            require(all(all(c["receipt"][k] == matched[0]["receipt"][k] for k in (*IDENTITY, *ARM_MATCH)) and
                        all(c["rows"]["supplied"][k] == matched[0]["rows"]["supplied"][k] for k in static)
                        for c in matched), f"Unmatched case {room}, seed {seed}")
    return cases, sources


def summaries(cases):
    report = {}
    comparisons = (("PackedDirect10", "Full10"), ("PackedStorage10", "PackedDirect10"),
                   ("PackedStorage10", "Full10"), ("Storage10", "Full10"))
    for room in sorted({key[0] for key in cases}):
        room_cases, readouts = {}, {}
        for seed in SEEDS:
            room_cases[str(seed)] = {}
            for arm in (*ARMS, "Storage10"):
                case = cases.get((room, seed, arm))
                if case and case["status"] == "completed":
                    supplied = case["rows"]["supplied"]
                    room_cases[str(seed)][arm] = dict(id=supplied["id"], status="completed",
                        **{k: supplied[k] for k in ("initial_scale", "scene_seconds", "cold_seconds", "allocation_retries",
                           "peak_allocated_bytes", "peak_reserved_bytes", "model_receipt_sha256", "valid_points", "emitted_points")},
                        final_scale=case["receipt"]["final_predicted_scale"],
                        readouts={ep: {k: row[k] for k in ERRORS} for ep, row in case["rows"].items()})
                elif case:
                    room_cases[str(seed)][arm] = dict(id=case["job"]["id"], status=case["status"])
        for endpoint in READOUTS:
            contrast = {}
            for a, b in comparisons:
                pairs = {seed: [c[arm]["readouts"][endpoint] for arm in (b, a)] for seed, c in room_cases.items()
                         if all(c.get(arm, {}).get("status") == "completed" for arm in (a, b))}
                if not pairs:
                    continue
                values = {}
                for field in ERRORS:
                    control, candidate = (median(row[field] for row in side) for side in zip(*pairs.values()))
                    values[field] = dict(control_mm=control, candidate_mm=candidate, change_pct=100 * (candidate / control - 1),
                                         per_seed_pct={s: 100 * (v[1][field] / v[0][field] - 1) for s, v in pairs.items()})
                contrast[f"{a} vs {b}"] = dict(seeds=[int(s) for s in pairs], **values)
            readouts[endpoint] = contrast
        report[room] = dict(paired_contrasts=readouts, cases=room_cases)
    return report


def office_latency(sources):
    files = [PUBLIC / name for name in OFFICE_FILES]
    committed(*files)
    sources.update({p.relative_to(ROOT).as_posix(): sha(p) for p in files})
    trace_117, trace_1017, full, packed, stacks = map(read, files)
    return dict(timeout_attempts={str(t["seed"]): t["attempts"] for t in (trace_117, trace_1017)},
                sampled_adapter_windows={r["source"]["arm"]: r["window"] for r in (full, packed)},
                original_stack_summaries=stacks["summaries"])


def run():
    cases, sources = evidence()
    rooms = summaries(cases)
    latency = office_latency(sources)
    scope = Counter((case["job"]["arm"], case["status"]) for case in cases.values())
    a = dict(rooms=rooms, office_latency=latency, sources=sources, exposed=True, rental_compute_usd=0,
             scope={"/".join(k): v for k, v in sorted(scope.items())})
    seal(OUTPUT / "audit.json", a)
    print(a["scope"])


if __name__ == "__main__":
    run()
