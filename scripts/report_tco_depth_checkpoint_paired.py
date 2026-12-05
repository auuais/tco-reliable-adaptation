"""Release CPU-only resource and geometry comparisons of checkpointing and storage."""
import argparse
from hashlib import sha256
from json import dumps, loads
from math import isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAME = "tco_frontier_depth_checkpoint_paired_v1"
ORIGINAL = ROOT / "manifests/tco_frontier_depth_checkpoint_control_v1.json"
REGISTRATION = ROOT / f"manifests/{NAME}.json"
HISTORY_REG = ROOT / "manifests/tco_frontier_depth_storage_v1.json"
RESULT = ROOT / "results" / NAME
EVIDENCE = RESULT / "evidence.json"
HISTORY = ROOT / "results/tco_frontier_v1/depth_storage"
CAP = 8960 * 2**20
CHECKPOINT = "PackedDepthCheckpoint10"
STORAGE = "PackedStorage10"
HEADLINES = ("native", "supplied")
IDENTITY = ("room", "dataset", "seed", "frames", "raster", "steps", "input_file_sha256",
            "input_sha256", "reference_file_sha256", "reference_sha256")
METRICS = (
    ("Warm s", "scene_seconds", 1), ("Cold s", "cold_seconds", 1),
    ("Allocated MiB", "peak_allocated_bytes", 2**20), ("Reserved MiB", "peak_reserved_bytes", 2**20),
    ("Accuracy mm", "accuracy_mm", 1), ("Completeness mm", "completeness_mm", 1),
)


def read(path):
    return loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_bytes(value):
    return (dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def same(left, right, keys):
    return all(left[k] == right[k] for k in keys)


def metric_checks(scores, receipt):
    for readout in HEADLINES:
        score = scores[readout]
        check(same(score, receipt, ("id", "room", "seed", "input_sha256", "reference_sha256",
                                    "view_permutations", "completed_adam_updates"))
              and score["model_receipt_sha256"] == receipt["receipt_sha256"], "Wrong score-receipt binding")
        for _, key, _ in METRICS:
            check(isfinite(score[key]) and score[key] > 0, f"Invalid {key} for {score['id']}")
        check(score["peak_allocated_bytes"] <= CAP and score["peak_allocated_bytes"] <= score["peak_reserved_bytes"],
              "Invalid score memory envelope")
        prefix = "supplied_" if readout == "supplied" else ""
        check(score["scene_seconds"] == receipt[prefix + "scene_seconds"]
              and score["peak_allocated_bytes"] == receipt[prefix + "peak_allocated"]
              and score["peak_reserved_bytes"] == receipt[prefix + "peak_reserved"], "Scoring clock or memory differs")
        expected = receipt["cold_seconds"] - receipt["scene_seconds"] + score["scene_seconds"] if prefix else receipt["cold_seconds"]
        check(abs(score["cold_seconds"] - expected) < 1e-9, "Cold score clock differs")


def validate_model(receipt, runtime):
    packed = receipt["packed_projections"]
    check(receipt["status"] == "completed" and receipt["terminal"]["stopped"]
          and receipt["terminal"]["complete_sha256"] == receipt["receipt_sha256"]
          and receipt["terminal"]["occupied_seconds"] == receipt["occupied_seconds"] <= 210
          and receipt["runtime"] == runtime and receipt["rental_compute_usd"] == 0
          and receipt["cap_mib"] == 8960 and receipt["cap_bytes"] == CAP
          and receipt["completed_adam_updates"] == 10 and receipt["active_counts"] == [384] * 10
          and receipt["adam_state_counts"] == {"prefix_10": 192, "suffix_10": 192}
          and (receipt["rank"], receipt["alpha"], receipt["lora_lr"]) == (4, 16, .0003)
          and receipt["camera_head_calls"] == 12
          and len(receipt["view_permutations"]) == 10
          and all(sorted(order) == list(range(5)) for order in receipt["view_permutations"])
          and packed == dict(packed_projection_modules=192, fp32_factors_reinitialized=384,
                             frozen_linear_elements=604422144, persistent_weight_bytes_saved=1208844288),
          f"Fresh scope or packing verification failed for {receipt['id']}")
    if receipt["arm"] == CHECKPOINT:
        scopes = receipt["depth_checkpoint_scopes"]
        check(scopes["depth.recompute[0:5]"] == 10 and all("[0:5]" in name for name in scopes),
              "Expected ten checkpoint replays of a native five-view batch")
    else:
        tapes, orders = receipt["depth_storage_tapes"], receipt["view_permutations"]
        check(len(tapes) == 10 and all(t["native_views"] == 5 for t in tapes)
              and all(t["path"] in ("compressed", "dense_fallback", "zero") for t in tapes)
              and all(t["actual"] == [t["forecast"]] and t["native_unpacks"] > 0
                      for t in tapes if t["path"] == "compressed"), "Unsafe or incomplete storage tape")
        check(receipt["forecasts_matching_renderer"] == sum(t["forecast"] == p[0] for t, p in zip(tapes, orders))
              and receipt["actual_single_source_renderer_matches"] == sum(t["actual"] == [p[0]] for t, p in zip(tapes, orders)),
              "Renderer and tape support receipts differ")


def historical(original, checkpoint):
    gate = read(HISTORY / "pilot_decision.json")
    archive = read(HISTORY / "gpu_rows.json")
    resources = read(HISTORY / "pilot_resource_receipts.json")
    bound = digest(HISTORY_REG)
    check(original["storage_registration_sha256"] == bound
          and all(file["registration_sha256"] == bound for file in (gate, archive, resources)),
          "Historical pilot evidence came from another registration")
    check(gate["methods"][STORAGE]["advance"] and not gate["methods"]["Storage10"]["advance"],
          "Registered comparator gate differs")
    job, = [j for j in read(HISTORY_REG)["jobs"] if j["batch"] == "pilot" and j["arm"] == STORAGE
            and j["room"] == checkpoint["room"]]
    check(same(job, checkpoint, IDENTITY), "Historical input or reference differs")
    resource, = [r["methods"][STORAGE] for r in resources["rooms"] if r["room"] == job["room"]]
    scores = {r["readout"]: r for r in archive["rows"] if r["id"] == job["id"] and r["status"] == "completed"}
    native = scores["native"]
    check(resource["id"] == job["id"] and resource["support_paths"] == {"compressed": 10}
          and resource["forecast_matches_renderer"] == resource["actual_matches_renderer"] == 10
          and native["attempts"][-1]["terminal_sha256"] == resource["terminal_sha256"],
          "Historical storage audit changed")
    receipt = dict(job, **{k: v for k, v in resource.items() if k != "id"},
                   completed_adam_updates=native["completed_adam_updates"],
                   view_permutations=native["view_permutations"], occupied_seconds=native["attempts"][-1]["wall_seconds"])
    metric_checks(scores, receipt)
    return receipt, scores


def comparisons():
    original = read(ORIGINAL)
    registration = read(REGISTRATION)
    public = read(RESULT / "rows.json")
    seal = read(RESULT / "queue_complete.json")
    study = digest(REGISTRATION)
    check(public["complete"] and public["study_sha256"] == seal["study_sha256"] == study
          and seal["rows_sha256"] == digest(RESULT / "rows.json"), "Complete sealed paired release required")
    check(registration["original_registration"]["sha256"] == digest(ORIGINAL)
          and registration["storage_registration"]["sha256"] == digest(HISTORY_REG)
          and registration["runtime"] == original["runtime"]
          and registration["operational_limit_seconds"] == 210 and registration["teardown_reserve_seconds"] == 30
          and registration["historical_watchdog_seconds"] == original["evaluation"]["watchdog_seconds"] == 1200,
          "Comparator registration or operational limits changed")
    jobs = {job["id"]: job for job in registration["jobs"]}
    check(len(jobs) == len(public["rows"]) == 4, "Expected four model jobs")
    check([(job["room"], job["arm"], job["launch_ordinal"]) for job in jobs.values()] == [
        ("courtyard", CHECKPOINT, 1), ("courtyard", STORAGE, 2),
        ("office/seq-02", STORAGE, 3), ("office/seq-02", CHECKPOINT, 4),
    ], "Prospective arm order changed")
    controls = {j["id"]: j for j in original["jobs"] if j["arm"] == CHECKPOINT}
    outcomes = {}
    for receipt in public["rows"]:
        job = jobs[receipt["id"]]
        check(same(job, receipt, IDENTITY + ("arm", "profile")) and receipt["profile"] == "clean",
              "Receipt differs from the same-session schedule")
        validate_model(receipt, original["runtime"]["worker_runtime"])
        if receipt["arm"] == CHECKPOINT:
            check(same(receipt, controls[receipt["id"]], IDENTITY), "Registered checkpoint job changed")
        check(sha256(json_bytes(receipt["terminal"])).hexdigest() == receipt["terminal_sha256"]
              and sha256(json_bytes(dict(rows=receipt["scores"], receipt_sha256=receipt["receipt_sha256"])))
              .hexdigest() == receipt["score_sha256"], "Portable terminal or score contents differ from their seals")
        scores = {score["readout"]: score for score in receipt["scores"]}
        metric_checks(scores, receipt)
        outcomes[receipt["room"], receipt["arm"]] = receipt, scores
    check(len(outcomes) == len(controls)*2, "Same-session room or arm coverage changed")
    panels = []
    for room in ("courtyard", "office/seq-02"):
        checkpoint = outcomes[room, CHECKPOINT]
        fresh = outcomes[room, STORAGE]
        archived = historical(original, checkpoint[0])
        check(all(same(checkpoint[0], item[0], IDENTITY + ("view_permutations",)) for item in (archived, fresh)),
              "Source schedule changed")
        check(all(same(checkpoint[1][readout], item[1][readout], ("valid_points", "emitted_points", "protocol"))
                  for item in (archived, fresh) for readout in HEADLINES), "Geometry score support changed")
        panels.append((room, checkpoint, fresh, archived))
    return panels


def portable():
    panels = []
    for room, control, fresh, historical_storage in comparisons():
        result = {"room": room}
        for label, (receipt, scores) in (("checkpoint", control), ("fresh_storage", fresh),
                                         ("historical_storage", historical_storage)):
            fields = IDENTITY + ("id", "arm", "receipt_sha256", "terminal_sha256", "score_sha256",
                                 "occupied_seconds", "allocation_retries", "oom_count", "view_permutations",
                                 "completed_adam_updates", "active_counts", "adam_state_counts",
                                 "packed_projections", "depth_checkpoint_scopes", "cap_mib", "raster_shape")
            row = {key: receipt[key] for key in fields if key in receipt}
            row["score_sha256"] = receipt.get("score_sha256", scores["native"].get("score_sha256"))
            if label == "fresh_storage":
                row["depth_paths"] = {path: sum(t["path"] == path for t in receipt["depth_storage_tapes"])
                                      for path in sorted({t["path"] for t in receipt["depth_storage_tapes"]})}
            score_fields = tuple(key for _, key, _ in METRICS) + ("valid_points", "emitted_points", "protocol")
            row["scores"] = {readout: {key: scores[readout][key] for key in score_fields}
                             for readout in HEADLINES}
            result[label] = row
        panels.append(result)
    return dict(panels=panels, fresh_registration_sha256=digest(REGISTRATION),
                registered_control_sha256=digest(ORIGINAL), historical_storage_registration_sha256=digest(HISTORY_REG),
                raw_receipt_ledger_sha256=digest(RESULT / "rows.json"), completion_seal_sha256=digest(RESULT / "queue_complete.json"),
                historical_resource_audit_sha256=digest(HISTORY / "pilot_resource_receipts.json"),
                historical_scores_sha256=digest(HISTORY / "gpu_rows.json"))


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def signed(checkpoint, storage, key, divisor):
    a, b = checkpoint[key], storage[key]
    return f"{a/divisor:.2f} → {b/divisor:.2f} ({100 * (b/a - 1):+.2f}%)"


def report(evidence):
    panels = evidence["panels"]
    effects = []
    for panel in panels:
        base = panel["checkpoint"]["scores"]["native"]
        fresh = panel["fresh_storage"]["scores"]["native"]
        percent = [100 * (fresh[key] / base[key] - 1)
                   for key in ("scene_seconds", "peak_allocated_bytes", "peak_reserved_bytes")]
        effects.append(f"{panel['room']} {percent[0]:+.2f}% warm, {percent[1]:+.2f}% allocated, "
                       f"and {percent[2]:+.2f}% reserved")
    office = next(panel for panel in panels if panel["room"] == "office/seq-02")
    office_scores = [office[key]["scores"]["supplied"]["accuracy_mm"]
                     for key in ("checkpoint", "fresh_storage", "historical_storage")]
    native_increases = [100 * (panel["fresh_storage"]["scores"]["native"][key] /
                              panel["checkpoint"]["scores"]["native"][key] - 1)
                        for panel in panels for key in ("accuracy_mm", "completeness_mm")]
    memory_repeated = all(panel[arm]["scores"][readout][key] < panel["checkpoint"]["scores"][readout][key]
                          for panel in panels for arm in ("fresh_storage", "historical_storage")
                          for readout in HEADLINES for key in ("peak_allocated_bytes", "peak_reserved_bytes"))
    check(memory_repeated and min(native_increases) > 5 and office_scores[1] > office_scores[0] > office_scores[2],
          "Geometry or memory verdict changed")
    lines = [
        "# Packed depth checkpointing versus source storage", "",
        "**Same-session native readout.** " + ". ".join(effects) + ".", "",
        "The conditional checkpoint registration enabled only the packed comparator. The two "
        "seed-17, five-view pilots use the same Office and Courtyard inputs and ground-truth references "
        "in both comparisons. Both arms use the pinned RTX 3080 runtime, an 8,960 MiB allocator "
        "cap, and ten full-scope Adam updates with 384 active tensors per update. Fresh receipts "
        "verify 192 packed frozen projections and 384 FP32 adapter factors in each arm, and "
        "one full-five-view checkpoint replay per update in the checkpoint arm. Both arms used "
        "the same source-view orders. [Original registration](../../manifests/tco_frontier_depth_checkpoint_control_v1.json) · "
        "[Same-session schedule](registration.json) · [Portable scored evidence](evidence.json) · "
        "[Independent CPU geometry check](independent_rescore.json)", "",
        "The same-session comparison is the direct performance comparison. Its launch order "
        "was checkpoint first in Courtyard and storage first in Office. The registered cross-session "
        "comparison reuses the original historical PackedStorage pilot and the same new checkpoint "
        "receipt. Cold time includes checkpoint loading. Warm time and peaks use the specified "
        "camera readout. Geometry uses mean directed nearest-neighbor distances against the same "
        "scoring support, from predicted to reference for accuracy and reference to predicted for completeness. "
        "All percentage changes are signed and use checkpointing as the denominator.", "",
        row("Comparison", "Room", "Readout", *(title for title, _, _ in METRICS)),
        row(*(["---"] * 9)),
    ]
    for label, which in (("Same session", "fresh_storage"), ("Registered, historical storage", "historical_storage")):
        for panel in panels:
            room, control, scores = panel["room"], panel["checkpoint"]["scores"], panel[which]["scores"]
            for readout in HEADLINES:
                lines.append(row(label, room, readout, *(signed(control[readout], scores[readout], key, div)
                                                           for _, key, div in METRICS)))
    lines += ["", "**Verdict.** Storage reduced both allocated and reserved peaks in each room in both storage "
              "sessions. The same-session warm-time differences went in opposite directions. All four native "
              f"error comparisons increased by more than 5% ({min(native_increases):.2f}%–{max(native_increases):.2f}%). "
              f"Office supplied-camera accuracy error was {office_scores[0]:.2f} mm with checkpointing, "
              f"{office_scores[1]:.2f} mm with fresh storage, and {office_scores[2]:.2f} mm with historical storage "
              "on the same input and seed. The two exposed rooms establish a memory reduction for these cases, "
              "with speed advantage and quality equivalence unresolved."]
    lines += ["", "## Attempts and depth backward coverage", "",
              row("Room", "Run", "Occupied or attempt wall s", "Allocation retries", "OOMs", "Depth backward"),
              row(*(["---"]*6))]
    for panel in panels:
        for label, which in (("Checkpoint", "checkpoint"), ("Fresh storage", "fresh_storage"),
                             ("Historical storage", "historical_storage")):
            receipt = panel[which]
            if label == "Checkpoint":
                backward = "10 full-batch replays"
            elif label == "Historical storage":
                backward = "10 compressed"
            else:
                backward = ", ".join(f"{n} {path}" for path, n in receipt["depth_paths"].items())
            lines.append(row(panel["room"], label, f"{receipt['occupied_seconds']:.2f}", receipt["allocation_retries"],
                             receipt["oom_count"], backward))
    lines += ["", "The same-session queue allowed one attempt per job and used a 210-second occupied "
              "budget, including 30 seconds reserved for teardown. The original conditional registration "
              "specified a 1,200-second watchdog. Historical timing comes from a separate launch session "
              "and uses its original receipt boundaries. The two exposed pilot rooms provide case-wise "
              "effects. [Historical scores](../tco_frontier_v1/depth_storage/gpu_rows.json) · "
              "[Historical resource audit](../tco_frontier_v1/depth_storage/pilot_resource_receipts.json) · "
              "[Registered pilot decision](../tco_frontier_v1/depth_storage/pilot_decision.json)", "",
              "## Reproduce", "", "The reducer uses the Python standard library and the released JSON.", "",
              "```powershell", "python -X utf8 scripts/report_tco_depth_checkpoint_paired.py --write", "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--refresh-evidence", action="store_true", help="Verify and project the sealed launch ledgers")
    args = parser.parse_args()
    if args.refresh_evidence:
        value = json_bytes(portable())
        if EVIDENCE.exists():
            check(EVIDENCE.read_bytes() == value, "Existing portable evidence differs")
        else:
            EVIDENCE.write_bytes(value)
    output = report(read(EVIDENCE))
    if args.write:
        (RESULT / "README.md").write_text(output, encoding="utf-8", newline="\n")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
