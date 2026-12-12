"""Stage or collect the six-site A40 supplement without opening a remote session."""
import argparse
from pathlib import Path
import subprocess
import sys
import tarfile

from run_tco_camera_reliability_policy_noise import PUBLIC, ROOT, SCRATCH
from tco_final_ln_protocol import read, seal, sha

SOURCE_FILES = (
    "tco_reliability_policy_noise_a40.py",
    "execute_tco_reliability_policy_noise_a40.py",
    "verify_tco_reliability_policy_a40_sources.py",
    "launch_tco_reliability_policy_a40.py",
)


def archive(path, members):
    if path.exists():
        return
    with tarfile.open(path, "x") as out:
        for file, name in members:
            out.add(file, arcname=name, recursive=False)


def package(destination):
    transfer = SCRATCH / "a40_transfer"
    protocol = PUBLIC / "policy" / "a40_fallback_protocol.json"
    registration = read(protocol)
    queue = transfer / "policy_queue.json"
    entries = read(queue)["cases"]
    if registration["cases"] != [read(transfer/item["job"]) for item in entries]:
        raise ValueError("Six-site queue differs from the published fallback")
    members = [(queue, queue.name), (protocol, protocol.name)]
    for relative in sorted({item[key] for item in entries for key in ("job", "packet")}):
        members.append((transfer/relative, relative))
    for case, item in zip(registration["cases"], entries):
        if sha(transfer/item["packet"]) != case["input_file_sha256"]:
            raise ValueError(f"Altered held-out input {case['id']}")
    destination.mkdir(parents=True, exist_ok=True)
    inputs = destination/"policy_six_a40_inputs.tar"
    sources = destination/"policy_six_a40_sources.tar"
    archive(inputs, members)
    archive(sources, [(ROOT/"scripts"/name, "scripts/"+name) for name in SOURCE_FILES])
    seal(destination/"bundle.json",
         dict(protocol_sha256=sha(protocol), input_tar_sha256=sha(inputs), source_tar_sha256=sha(sources),
              input_bytes=inputs.stat().st_size, source_bytes=sources.stat().st_size,
              planned_model_jobs=len(entries), unique_rgb_camera_packets=len({entry["packet"] for entry in entries}),
              source_files_actual_sha256={name:sha(ROOT/"scripts"/name) for name in SOURCE_FILES}))


def collect(directory):
    script = ROOT/"scripts"/"transfer_tco_reliability_policy_noise_a40.py"
    subprocess.run([sys.executable, str(script), "import", "policy", str(directory)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("package", "collect"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.phase == "package":
        package(args.directory)
    else:
        collect(args.directory)


if __name__ == "__main__":
    main()
