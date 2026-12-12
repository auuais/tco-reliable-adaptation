"""Run the registered fresh 7-Scenes focal study on the local RTX 3080."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import run_tco_spacing_3080 as spacing
from run_tco_spacing_294 import WORKER as SMALL_WORKER
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_six120_protocol import BUDGET_SECONDS, CLEANUP_SECONDS, require, token


STUDY = "tco_fresh_focal_v1"
REGISTER = ROOT / "manifests" / f"{STUDY}.json"
SCRATCH = Path("E:/ResearchData/TCO/runs") / STUDY
PUBLIC = ROOT / "results" / STUDY
RASTERS = {"392x518": [392, 518], "224x294": [224, 294]}
INPUT_MANIFESTS = {key: PUBLIC / f"inputs_{key}.json" for key in RASTERS}
RECORDINGS = ("chess/seq-05", "fire/seq-04", "heads/seq-01", "office/seq-09",
              "redkitchen/seq-14", "stairs/seq-04")
METHODS = {method: spacing.ARMS[method] for method in ("FrozenVGGT", "TCO40")}
WORKERS = {"392x518": {method: spacing.WORKERS[method] for method in METHODS},
           "224x294": dict.fromkeys(METHODS, SMALL_WORKER)}
SEED = 7
PREDICTION_SEAL = SCRATCH / "predictions.json"


def windows_by_block(windows):
    by_block = {}
    for window in windows:
        recording = window["recording"]
        stride = window["stride_frames"]
        center = window["center_frame_id"]
        expected = [center + offset * stride for offset in (-2, -1, 0, 1, 2)]
        early_short = recording in RECORDINGS[::2]
        expected_center = 165 if (stride == 20) == early_short else 335
        require(recording in RECORDINGS and stride in (20, 80) and token(window["id"]) and
                center == expected_center and window["frame_ids"] == expected and (recording, stride) not in by_block,
                f"Invalid fresh focal window: {window['id']}")
        by_block[recording, stride] = window

    require(len(by_block) == len(RECORDINGS) * 2, "Incomplete fresh focal roster")
    require(len({window["id"] for window in windows}) == len(windows), "Duplicate window identifier")
    return by_block


def roster(manifests):
    data = {key: read(path) for key, path in manifests.items()}
    blocks = {key: windows_by_block(value["windows"]) for key, value in data.items()}
    require(data["392x518"]["source_files"] == data["224x294"]["source_files"], "Input sources differ across rasters")
    jobs = []
    for index, recording in enumerate(RECORDINGS):
        strides = (20, 80) if index % 2 == 0 else (80, 20)
        for stride in strides:
            for raster_key, raster in RASTERS.items():
                window = blocks[raster_key][recording, stride]
                slug = window["id"]
                require(slug == blocks["392x518"][recording, stride]["id"], "Window identifier differs across rasters")
                for method, (arm, steps) in METHODS.items():
                    jobs.append(dict(id=f"{STUDY}_{raster_key}_{slug}_{method}", slug=slug,
                                     recording=recording, room=recording, site_group=recording.split("/")[0],
                                     frames=window["frame_ids"], center_frame_id=window["center_frame_id"],
                                     stride_frames=stride, temporal_span_frames=4 * stride,
                                     dataset="7scenes", cohort="7scenes", batch="fresh", profile="clean",
                                     phase="focal", seed=SEED, raster=raster, raster_key=raster_key,
                                     input_sha256=window["input_sha256"], input_file_sha256=window["input_file_sha256"],
                                     deployment=method, method=method, arm=arm, steps=steps, readout_update=steps,
                                     model_worker_sha256=sha(ROOT / WORKERS[raster_key][method])))
    return jobs


def register(protocol):
    require(not (SCRATCH / "cases").exists(), "A GPU case already exists")
    historical = read(spacing.REGISTER)
    prior_small = read(ROOT / "manifests/tco_matched_spacing_294_v1.json")
    require(historical["runtime"] == prior_small["runtime"], "Historical runtimes disagree")
    pins = {name: digest for name, digest in historical["pins"].items()
            if name != historical["input_manifest"] and not name.startswith("scripts/prepare_")}
    pins[SMALL_WORKER] = prior_small["pins"][SMALL_WORKER]
    for path in (*INPUT_MANIFESTS.values(), protocol, Path(__file__).resolve()):
        pins[path.relative_to(ROOT).as_posix()] = sha(path)
    record = {key: historical[key] for key in ("runtime", "allocated_cap_mib", "checkpoint_sha256",
                                               "upstream_tco_commit", "normalized_text_pins")}
    record.update(study=STUDY, input_manifests={key: path.relative_to(ROOT).as_posix() for key, path in INPUT_MANIFESTS.items()},
                  protocol=protocol.relative_to(ROOT).as_posix(), seed=SEED, learning_rate=0.0003,
                  occupied_limit_seconds=BUDGET_SECONDS, teardown_reserve_seconds=CLEANUP_SECONDS,
                  rental_compute_usd=0, pins=pins, jobs=roster(INPUT_MANIFESTS))
    seal(REGISTER, record)


def load_record():
    record = read(REGISTER)
    manifests = {key: ROOT / path for key, path in record["input_manifests"].items()}
    require(record["study"] == STUDY and record["seed"] == SEED and record["learning_rate"] == 0.0003 and
            record["occupied_limit_seconds"] == BUDGET_SECONDS and record["teardown_reserve_seconds"] == CLEANUP_SECONDS
            and record["rental_compute_usd"] == 0 and manifests == INPUT_MANIFESTS and roster(manifests) == record["jobs"],
            "The registered execution contract changed")
    return record


def model_packet_root(job):
    return SCRATCH / "inputs" / job["raster_key"]


def attempt_dir(job, number):
    return SCRATCH / "cases" / job["dataset"] / job["id"] / f"attempt{number:02d}"


def verify_packets(jobs):
    for job in jobs:
        path = model_packet_root(job) / "model" / (job["slug"] + ".npz")
        require(sha(path) == job["input_file_sha256"], f"Changed input file: {path}")


def attempts(job):
    results = []
    with patch.object(spacing, "SCRATCH", SCRATCH):
        for number in (1, 2, 3):
            terminal = spacing.get_terminal(job, number)
            if terminal is None:
                break
            if terminal["status"] == "completed":
                receipt = read(attempt_dir(job, number) / "model" / "complete.json")
                require(receipt["raster_shape"] == [5, 3, *job["raster"]], "Invalid output raster receipt")
                if job["method"] == "TCO40":
                    require(receipt["depth_backward"] == "ordinary" and receipt["camera_head_calls"] == 42 and
                            receipt["adam_state_counts"] == {"prefix_40": 192, "suffix_40": 192},
                            "Invalid conventional TCO40 receipt")
            results.append(dict(terminal, attempt=number,
                                terminal_sha256=sha(attempt_dir(job, number) / "terminal.json")))
    return results


def launch(job, number, runtime, budget):
    require(not PREDICTION_SEAL.exists() and not (SCRATCH / "scores").exists(), "Predictions already sealed")
    with patch.multiple(spacing, STUDY=STUDY, REGISTER=REGISTER, SCRATCH=SCRATCH,
                        PACKETS=model_packet_root(job), WORKERS=WORKERS[job["raster_key"]]), \
            patch.object(spacing.local, "BUDGET_SECONDS", budget):
        return spacing.launch(job, number, INPUT_MANIFESTS[job["raster_key"]], runtime)


def standard_attempts(job):
    return [row for row in attempts(job) if row.get("budget_seconds") in (None, BUDGET_SECONDS)]


def require_published(record, extra=()):
    spacing.require_published(REGISTER, *(ROOT / name for name in record["pins"]), *extra)


def run(record, limit):
    require_published(record)
    with spacing.local.frontier.host_lock(), patch.object(spacing.local.gpu, "MANIFEST", REGISTER):
        spacing.local.frontier.observe_quiet()
        runtime = spacing.verify_runtime(record)
        verify_packets(record["jobs"])
        started = 0
        for job in record["jobs"]:
            previous = standard_attempts(job)
            while not previous or (len(previous) == 1 and previous[-1]["status"] == "infrastructure_error"):
                if (SCRATCH / "PAUSE").exists() or limit is not None and started == limit:
                    return
                launch(job, len(previous) + 1, runtime, BUDGET_SECONDS)
                started += 1
                previous = standard_attempts(job)
            require(previous[-1]["status"] not in ("infrastructure_error", "method_error"),
                    f"Inspect {job['id']} ({previous[-1]['status']}) before continuing")


def retry_policy(path, record):
    policy = read(path)
    require(policy["study"] == STUDY and policy["registration_sha256"] == sha(REGISTER) and
            policy["method"] == "TCO40" and policy["raster"] == RASTERS["392x518"] and
            policy["eligible_standard_status"] == "timeout" and policy["max_attempts"] == 1 and
            policy["rental_compute_usd"] == 0 and policy["occupied_limit_seconds"] > record["occupied_limit_seconds"] and
            isinstance(policy["user_authorization"], str) and bool(policy["user_authorization"].strip()),
            "No valid authorization for a longer full-raster timeout retry")
    return policy["occupied_limit_seconds"]


def eligible(job, first):
    return job["raster_key"] == "392x518" and job["method"] == "TCO40" and first[-1]["status"] == "timeout"


def retry(record, policy_path, limit):
    budget = retry_policy(policy_path, record)
    require_published(record, (policy_path,))
    with spacing.local.frontier.host_lock(), patch.object(spacing.local.gpu, "MANIFEST", REGISTER):
        spacing.local.frontier.observe_quiet()
        runtime = spacing.verify_runtime(record)
        verify_packets(record["jobs"])
        pending = []
        for job in record["jobs"]:
            receipts = attempts(job)
            first = [row for row in receipts if row.get("budget_seconds") in (None, BUDGET_SECONDS)]
            require(first and first[-1]["status"] not in ("infrastructure_error", "method_error"),
                    "Finish the registered standard queue before authorized longer retries")
            if len(receipts) == len(first) and eligible(job, first):
                pending.append((job, len(receipts) + 1))
        for job, number in pending[:limit]:
            if (SCRATCH / "PAUSE").exists():
                return
            launch(job, number, runtime, budget)


def seal_predictions(record, policy_path):
    extra = (policy_path,) if policy_path else ()
    require_published(record, extra)
    budget = retry_policy(policy_path, record) if policy_path else None
    with spacing.local.frontier.host_lock():
        spacing.local.frontier.observe_quiet()
        groups = {key: [] for key in RASTERS}
        for job in record["jobs"]:
            receipts = attempts(job)
            first = [row for row in receipts if row.get("budget_seconds") in (None, BUDGET_SECONDS)]
            require(first and first[-1]["status"] not in ("infrastructure_error", "method_error"),
                    f"No terminal standard outcome: {job['id']}")
            count = len(first) + int(budget is not None and eligible(job, first))
            require(len(receipts) == count and (len(first) == count or receipts[-1]["budget_seconds"] == budget),
                    f"Missing or invalid authorized retry outcome: {job['id']}")
            groups[job["raster_key"]].append(dict(job=job, attempts=receipts, status=receipts[-1]["status"],
                                                  standard_status=first[-1]["status"]))
        registration = sha(REGISTER)
        ledgers = {}
        for raster_key, rows in groups.items():
            output = SCRATCH / f"predictions_{raster_key}.json"
            seal(output, dict(registration_sha256=registration, raster=RASTERS[raster_key], rows=rows))
            ledgers[raster_key] = sha(output)
        seal(PREDICTION_SEAL, dict(registration_sha256=registration, ledgers=ledgers,
                                   retry_policy_sha256=sha(policy_path) if policy_path else None))


def status(jobs):
    counts = Counter()
    for job in jobs:
        directory = attempt_dir(job, 1).parent
        trials = sorted(directory.glob("attempt[0-9][0-9]"))
        last = trials[-1] / "terminal.json" if trials else None
        result = read(last)["status"] if last and last.is_file() else "active" if last else "pending"
        counts[job["raster_key"], job["method"], result] += 1
        if trials:
            print(job["id"], result, trials[-1].name)
    for (raster, method, result), count in sorted(counts.items()):
        print(raster, method, result, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "plan", "precheck", "run", "status", "retry", "seal"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--retry-policy", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "register":
        require(args.protocol, "Provide the published scientific protocol")
        register(args.protocol.resolve())
        return
    record = load_record()
    policy_path = args.retry_policy.resolve() if args.retry_policy else None
    if args.action == "plan":
        print(json.dumps(record["jobs"], indent=2))
    elif args.action == "precheck":
        verify_packets(record["jobs"])
        with patch.object(spacing, "REGISTER", REGISTER):
            spacing.precheck(record)
    elif args.action == "run":
        run(record, args.limit)
    elif args.action == "status":
        status(record["jobs"])
    elif args.action == "retry":
        require(policy_path is not None, "Provide the published user-authorized retry policy")
        retry(record, policy_path, args.limit)
    else:
        seal_predictions(record, policy_path)


if __name__ == "__main__":
    main()
