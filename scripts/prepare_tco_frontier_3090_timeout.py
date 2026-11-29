"""Build a model-only RTX 3090 transfer locally from confirmed registered RTX 3080 timeouts."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import prepare_tco_frontier_portability as prior
import run_tco_frontier_40step as forty
import run_tco_frontier_40step_amended as amended
import tco_frontier_stage1_gpu as ten
from run_tco_frontier_portability import KERNEL
from tco_final_ln_protocol import ROOT, read, seal, sha


OFFICE = ("g_office__seq-02_117_Full10", "g_office__seq-02_1017_Full10")
FIRE = "g_fire__seq-03_117_Full10"
WORKER = ROOT / "scripts/run_tco_frontier_3090_timeout.py"
DEST = ten.PRIVATE.parent / "rtx3090_timeout"


def timeout_case(identifier):
    is_ten = identifier in (*OFFICE, FIRE)
    ledger, private = (ten.LEDGER, ten.PRIVATE) if is_ten else (forty.REGISTER, forty.PRIVATE)
    if is_ten:
        prior.committed(ledger)
        reg = read(ledger)
        seconds = reg["evaluation"]["watchdog_seconds"]
    else:
        reg, policy = amended.verified_policy()
        seconds = policy["local_jobs"].get(identifier)
        if seconds is None:
            raise ValueError("No registered forty-step deadline for " + identifier)
    job, = [j for j in reg["jobs"] if j["id"] == identifier]
    if (job["arm"] not in ("Full10", "Full40", "PackedStorage40") or
            (job["steps"] == 10 and not is_ten) or job["profile"] != "clean"):
        raise ValueError("Requested case is outside the timeout recovery scope")
    attempts = sorted((private / "cases" / identifier).glob("attempt[0-9][0-9]"))
    if len(attempts) != reg["evaluation"]["max_attempts"]:
        raise ValueError("Original registered attempts not exhausted: " + identifier)
    evidence = []
    expected_worker = reg["pins"]["scripts/run_tco_frontier_gpu_model.py"] if is_ten else job["model_worker_sha256"]
    for number, attempt in enumerate(attempts, 1):
        if not (attempt / "terminal.json").is_file():
            raise ValueError("Original attempt has yet to seal: " + identifier)
        terminal, start = read(attempt / "terminal.json"), read(attempt / "start.json")
        if (read(attempt / "job.json") != job or terminal["status"] != "timeout" or
                not terminal["stopped"] or terminal["complete_sha256"] is not None or terminal["id"] != job["id"] or
                start["id"] != identifier or start["registration_sha256"] != sha(ledger) or start["timeout_seconds"] != seconds or
                start["worker_sha256"] != expected_worker or terminal["attempt"] != number or
                start["rental_compute_usd"] != 0 or terminal["rental_compute_usd"] != 0 or
                "NVIDIA GeForce RTX 3080" not in start["device"]):
            raise ValueError("The original attempt is not a signed native timeout: " + identifier)
        evidence.append(dict(attempt=terminal["attempt"], deadline_seconds=start["timeout_seconds"],
                             terminal_sha256=sha(attempt / "terminal.json"), start_sha256=sha(attempt / "start.json")))
    record = dict(job=job, original_registry_sha256=sha(ledger), original_timeout_attempts=evidence)
    if not is_ten:
        record.update(deadline_amendment_sha256=sha(amended.POLICY), effective_watchdog_seconds=seconds)
    return record


def choose_cases(only_forty, explicit, include_fire):
    if any(j in (*OFFICE, FIRE) for j in explicit):
        raise ValueError("--add-forty-timeout accepts only registered forty-update IDs")
    selected = list(explicit)
    if only_forty and not selected:
        reg, _ = amended.verified_policy()
        for job in reg["jobs"]:
            terminal = forty.PRIVATE / "cases" / job["id"] / "attempt01/terminal.json"
            if terminal.is_file() and read(terminal)["status"] == "timeout":
                selected.append(job["id"])
    ids = ([] if only_forty else list(OFFICE)) + selected + ([FIRE] if include_fire else [])
    if not ids:
        raise ValueError("No sealed forty-update timeout is available")
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated case")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add-forty-timeout", action="append", default=[])
    parser.add_argument("--only-forty", action="store_true",
                        help="Skip Office Full10. With no explicit forty-step IDs, select all confirmed 40-step timeouts.")
    parser.add_argument("--include-fire117", action="store_true",
                        help="Append the original Fire Full10 seed 117 timeout as a final, explicit optional case.")
    args = parser.parse_args()
    ids = choose_cases(args.only_forty, args.add_forty_timeout, args.include_fire117)
    cases = [timeout_case(i) for i in ids]
    study = dict(cases=cases, primary_cap_mib=20480, optional_matched_cap_mib=8960,
                 cloud_gpu="NVIDIA GeForce RTX 3090", default_model_watchdog_seconds=300,
                 evaluation="Cloud hardware plus headroom diagnostic, independent of original local availability or budgets.",
                 order="Office117 then Office1017 at 20 GiB before optional sensitivity or confirmed later timeouts.")
    if ids != list(OFFICE):
        study["order"] = "Run listed cases in order at 20 GiB; any explicitly requested original Fire117 control comes last."
    existing = prior.DIR / "bundle"
    old = read(prior.DIR / "transfer.json")["files"]
    members = {}
    for name, expected in old.items():
        if name.startswith(("third_party/TCO/", "configs/")) or name == "gsplat_cuda.so":
            file = existing / name
            if sha(file) != expected:
                raise ValueError("Archived model source or kernel changed: " + name)
            members[name] = file
    if sha(members["gsplat_cuda.so"]) != KERNEL:
        raise ValueError("Different SM86 binary")
    sources = prior.local_imports(WORKER)
    prior.committed(*sources)
    for source in sources:
        members[source.relative_to(ROOT).as_posix()] = source
    for row in cases:
        job = row["job"]
        packet = ten.PACKETS / "model" / (job["slug"] + ".npz")
        if sha(packet) != job["input_file_sha256"]:
            raise ValueError("Different input packet for " + job["id"])
        members["model/" + packet.name] = packet
    def encoded(value):
        return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()

    files = {name: sha(path) for name, path in members.items()}
    case_bytes = encoded(study)
    files["cases.json"] = hashlib.sha256(case_bytes).hexdigest()
    file_bytes = encoded(files)
    tag = hashlib.sha256(file_bytes).hexdigest()[:16]
    dest = DEST / tag
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "model_only.tar.gz"
    if not archive.exists():
        with tarfile.open(archive, "x:gz", compresslevel=2) as out:
            for name, path in sorted(members.items()):
                out.add(path, arcname=name, recursive=False)
            for name, data in (("cases.json", case_bytes), ("files.json", file_bytes)):
                meta = tarfile.TarInfo(name)
                meta.size = len(data)
                out.addfile(meta, io.BytesIO(data))
    with tarfile.open(archive) as test:
        observed = {m.name: hashlib.sha256(test.extractfile(m).read()).hexdigest() for m in test if m.isfile()}
    if observed != dict(files, **{"files.json": hashlib.sha256(file_bytes).hexdigest()}):
        raise ValueError("Reopened transfer bytes differ from the signed sources")
    receipt = dict(cases=ids, exact_model_sha256=read(ten.LEDGER)["runtime"]["checkpoint_sha256"],
                   archive_sha256=sha(archive), bytes=archive.stat().st_size, nfiles=len(observed),
                   files_sha256=observed["files.json"], cases_sha256=files["cases.json"], renderer=KERNEL)
    seal(dest / "transfer.json", receipt)
    print(dest)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
