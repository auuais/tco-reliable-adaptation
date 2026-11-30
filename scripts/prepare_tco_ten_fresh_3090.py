"""Prepare an auditable model-only transfer for the five fresh Full10 timeouts."""

import hashlib
import io
import json
import tarfile

import numpy as np

import prepare_tco_frontier_portability as prior
import run_tco_ten_fresh_fixed as fixed
from operate_tco_frontier_3090_timeout import BOOT_HASH, DEPLOY
from run_tco_frontier_portability import KERNEL, WEIGHTS
from run_tco_ten_fresh_3090 import CAP_MIB, DEADLINE, DEVICE, DEVICE_TI
from tco_final_ln_protocol import ROOT, read, seal, sha


PRIVATE = fixed.PRIVATE / "rtx3090_recovery"
POLICY = ROOT / "manifests/tco_ten_fresh_rtx3090_recovery_v1.json"
POLICY_TI = ROOT / "manifests/tco_ten_fresh_rtx3090ti_recovery_v1.json"
PRIVATE_TI = fixed.PRIVATE / "rtx3090ti_recovery"
POLICY_CUDA = ROOT / "manifests/tco_ten_fresh_cuda_recovery_v1.json"
PRIVATE_CUDA = fixed.PRIVATE / "cuda_recovery"
PRIMARY_SEAL = fixed.PUBLIC / "sealed_model_predictions.json"
WORKER = ROOT / "scripts/run_tco_ten_fresh_3090.py"


def encoded(record):
    return (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def recovery_cases(policy, roster, sealed):
    fixed.old.need(sha(fixed.REGISTER) == policy["primary_registration_sha256"] == sealed["roster_sha256"]
                   and sha(PRIMARY_SEAL) == policy["primary_prediction_seal_sha256"]
                   and len(sealed["cases"]) == sealed["registered"] == len(roster["jobs"]) == 72,
                   "Primary registration or global seal changed")
    out = []
    for job, case in zip(roster["jobs"], sealed["cases"]):
        fixed.old.need(job["id"] == case["id"], "Primary job order changed")
        if case["status"] != "timeout":
            continue
        directory = fixed.PRIVATE / "cases" / case["path"]
        terminal, start = read(directory / "terminal.json"), read(directory / "start.json")
        stamp, = case["attempts"]
        fixed.old.need(job["arm"] == "Full10" and job["steps"] == 10 and job["profile"] == "clean"
                       and read(directory / "job.json") == job and terminal["id"] == start["id"] == job["id"]
                       and terminal["attempt"] == 1 and terminal["status"] == stamp["status"] == "timeout"
                       and not terminal["complete_sha256"] and terminal["stopped"]
                       and start["timeout_seconds"] == 600 and "RTX 3080" in start["device"]
                       and sha(directory / "start.json") == stamp["start_sha256"]
                       and sha(directory / "terminal.json") == stamp["terminal_sha256"],
                       "No signed standard timeout receipt for " + job["id"])
        out.append(dict(job=job, original_registry_sha256=policy["primary_registration_sha256"],
                        primary_prediction_seal_sha256=policy["primary_prediction_seal_sha256"],
                        original_timeout_attempts=[dict(attempt=1, deadline_seconds=600,
                            start_sha256=stamp["start_sha256"], terminal_sha256=stamp["terminal_sha256"])]))
    fixed.old.need(len(out) == 5 and [r["job"]["id"] for r in out] == policy["case_ids"], "Recovery scope changed")
    return out


def prepare_bootstrap(dest, script, archive, gate_test, token):
    with tarfile.open(DEPLOY) as original:
        files = {m.name: original.extractfile(m).read() for m in original if m.isfile() and m.name != "deploy/SHA256SUMS"}
    source = files["deploy/bootstrap.py"]
    gate = b'expected_token={"RTX3090":"3090","A40":"A40"}[sys.argv[2]]\nif not (torch.cuda.get_device_capability()==(8,6) and expected_token in gpu'
    selector = b'choices=["RTX3090","A40"]'
    fixed.old.need(source.count(gate) == source.count(selector) == 1, "Archived bootstrap GPU checks changed")
    key = "deploy/" + script
    files[key] = source.replace(gate, gate_test.encode()).replace(selector, f'choices=["{token}"]'.encode())
    compile(files[key], script, "exec")
    files["deploy/SHA256SUMS"] = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                                      for name, data in sorted(files.items())).encode()
    path = dest / archive
    if not path.exists():
        with tarfile.open(path, "x") as out:
            for name, data in sorted(files.items()):
                member = tarfile.TarInfo(name)
                member.size = len(data)
                out.addfile(member, io.BytesIO(data))
    with tarfile.open(path) as check:
        fixed.old.need({m.name: check.extractfile(m).read() for m in check if m.isfile()} == files,
                       "Changed GPU bootstrap payload")
    return path


def main(policy_path=POLICY, private=PRIVATE, device=DEVICE):
    prior.committed(policy_path, PRIMARY_SEAL, fixed.REGISTER)
    policy, roster = read(policy_path), read(fixed.REGISTER)
    cases = recovery_cases(policy, roster, read(PRIMARY_SEAL))
    capability = policy.get("gpu_profiles", {}).get(device)
    fixed.old.need(policy["cap_mib"] == CAP_MIB and policy["deadline_seconds"] == DEADLINE
                   and (policy.get("gpu") == device or capability in ([8, 6], [8, 9]))
                   and sha(DEPLOY) == BOOT_HASH, "Changed rental configuration or bootstrap")
    members = {}
    for name, digest in read(prior.DIR / "transfer.json")["files"].items():
        if name.startswith(("third_party/TCO/", "configs/")) or name == "gsplat_cuda.so":
            path = prior.DIR / "bundle" / name
            fixed.old.need(sha(path) == digest, "Changed historical portable dependency: " + name)
            members[name] = path
    fixed.old.need(sha(members["gsplat_cuda.so"]) == KERNEL and roster["runtime"]["checkpoint_sha256"] == WEIGHTS,
                   "Changed renderer or checkpoint")
    sources = prior.local_imports(WORKER)
    if capability:
        sources.append(ROOT / "scripts/probe_renderer.py")
    prior.committed(*sources)
    for path in sources:
        name = path.relative_to(ROOT).as_posix()
        if name in roster["pins"]:
            fixed.old.need(sha(path) == roster["pins"][name], "Changed registered model source: " + name)
        members[name] = path
    inputs = {}
    for case in cases:
        job = case["job"]
        packet = fixed.PREP / "model" / (job["slug"] + ".npz")
        with np.load(packet, allow_pickle=False) as arrays:
            fixed.old.need(set(arrays.files) == {"images", "extrs", "intrs"}, "Unexpected model inputs")
        fixed.old.need(sha(packet) == job["input_file_sha256"], "Changed model packet: " + job["id"])
        members["model/" + packet.name] = packet
        inputs[job["id"]] = packet.stat().st_size

    study = dict(cases=cases, primary_cap_mib=CAP_MIB, cloud_gpu=device, default_model_watchdog_seconds=DEADLINE,
                 recovery_policy_sha256=sha(policy_path), primary_prediction_seal_sha256=sha(PRIMARY_SEAL))
    hardware = dict(cloud_gpu=device, gpu_sm=capability) if capability else {}
    study.update(hardware)
    case_bytes = encoded(study)
    hashes = {name: sha(path) for name, path in members.items()}
    hashes["cases.json"] = hashlib.sha256(case_bytes).hexdigest()
    hash_bytes = encoded(hashes)
    hashes["files.json"] = hashlib.sha256(hash_bytes).hexdigest()
    dest = private / hashes["files.json"][:16]
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "model_only.tar.gz"
    if not archive.exists():
        with tarfile.open(archive, "x:gz", compresslevel=2) as out:
            for name, path in sorted(members.items()):
                out.add(path, arcname=name, recursive=False)
            for name, data in (("cases.json", case_bytes), ("files.json", hash_bytes)):
                member = tarfile.TarInfo(name)
                member.size = len(data)
                out.addfile(member, io.BytesIO(data))
    with tarfile.open(archive, "r:gz") as check:
        observed = {m.name: hashlib.sha256(check.extractfile(m).read()).hexdigest() for m in check if m.isfile()}
    fixed.old.need(observed == hashes, "Reopened model transport differs")
    bootstrap = DEPLOY
    if capability:
        gate = f"if not (torch.cuda.get_device_capability()=={tuple(capability)!r} and torch.cuda.get_device_name()=={device!r}"
        bootstrap = prepare_bootstrap(dest, "bootstrap_cuda.py", "bootstrap_cuda.tar", gate, "CUDARECOVERY")
    elif device == DEVICE_TI:
        gate = 'if not (torch.cuda.get_device_capability()==(8,6) and torch.cuda.get_device_name()=="NVIDIA GeForce RTX 3090 Ti"'
        bootstrap = prepare_bootstrap(dest, "bootstrap_ti.py", "bootstrap_ti.tar", gate, "RTX3090TI")
    receipt = dict(cases=policy["case_ids"], exact_model_sha256=WEIGHTS, archive_sha256=sha(archive),
                   bytes=archive.stat().st_size, nfiles=len(hashes), files_sha256=hashes["files.json"],
                   cases_sha256=hashes["cases.json"], renderer=KERNEL, recovery_policy_sha256=sha(policy_path),
                   primary_prediction_seal_sha256=sha(PRIMARY_SEAL), model_packet_bytes=inputs,
                   bootstrap_sha256=sha(bootstrap), bootstrap_bytes=bootstrap.stat().st_size,
                   rental_compute_usd=0, **hardware)
    seal(dest / "transfer.json", receipt)
    print(dest)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
