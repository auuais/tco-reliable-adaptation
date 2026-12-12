"""Qualify a byte-identical Docker-local checkpoint mount for the frozen sweep."""

import argparse
from pathlib import Path
import subprocess
from unittest.mock import patch
from uuid import uuid4

import run_tco_camera_reliability_raster as raster
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha
from tco_six120_protocol import require


VOLUME = "tco-camera-vggt-checkpoint-v1"
TARGET = "/data/checkpoints/VGGT-1B"
CONFIG_SHA256 = "a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855"
SUPPLEMENT = ROOT / "manifests/tco_camera_reliability_v1_cached_checkpoint.json"
PROOF = raster.PUBLIC / "resolution" / "checkpoint_parity.json"


def volume_mount():
    return ["--mount", f"type=volume,source={VOLUME},target={TARGET},readonly"]


def sha_on_volume(record):
    local = raster.spacing.local
    name = "tco-camera-checkpoint-id-" + uuid4().hex[:10]
    command = local.docker_base(name)
    index = command.index("create")
    command[index:index + 1] = ["run", "--rm"]
    command += volume_mount()
    command += [IMAGE, "sha256sum", f"{TARGET}/config.json", f"{TARGET}/model.safetensors"]
    text = subprocess.check_output(command, text=True, timeout=120)
    hashes = [line.split()[0] for line in text.splitlines() if line.endswith(("config.json", "model.safetensors"))]
    require(hashes == [CONFIG_SHA256, record["checkpoint_sha256"]], "Cached checkpoint or config differs")


def anchor_entry(record):
    anchor, = (entry for entry in record["resolution"] if entry["job"]["raster"] == [392, 518]
               and entry["job"]["slug"] == "chess_seq-05_c000165_s020")
    return anchor, dict(anchor, job=dict(anchor["job"], id="camrescache_" + anchor["job"]["id"]))


def register(record):
    anchor, candidate = anchor_entry(record)
    require(raster.history(anchor)[1] == "completed" and raster.history(candidate)[1] == "pending",
            "A Windows-bind anchor must precede the cached-volume parity run")
    bench = raster.SCRATCH / "checkpoint_load_benchmark.json"
    require(bench.is_file(), "Complete the independent CPU cold-load comparison")
    sha_on_volume(record)
    seal(SUPPLEMENT, dict(
        base_registration_sha256=sha(raster.REGISTER), loader_sha256=sha(__file__),
        checkpoint_sha256=record["checkpoint_sha256"], config_sha256=CONFIG_SHA256,
        volume=VOLUME, read_only=True, target=TARGET, benchmark=read(bench), benchmark_sha256=sha(bench),
        anchor=anchor["job"], repeated_job=candidate["job"], parity_required="byte-identical decoded predictions",
    ))


def parity(record):
    import numpy as np

    anchor, candidate = anchor_entry(record)
    complete = []
    for entry in (anchor, candidate):
        attempts, status = raster.history(entry)
        require(status == "completed", f"Missing completed parity case {entry['job']['id']}")
        directory = raster.case_dir(entry, attempts[-1]["attempt"])
        path = directory / "model" / "complete.json"
        receipt = read(path)
        require(sha(path) == attempts[-1]["complete_sha256"] and
                all(receipt.get(key) == value for key, value in entry["job"].items()), "Parity receipt changed")
        arrays = {}
        for name, expected in (("prediction", "predictions_sha256"), ("readouts", "readouts_sha256")):
            array_path = directory / "model" / f"{name}.npz"
            require(sha(array_path) == receipt[expected], "Parity prediction hash changed")
            with np.load(array_path, allow_pickle=False) as archive:
                arrays[name] = dict(archive)
        complete.append((receipt, arrays, attempts[-1]))
    results = {}
    for file, reference in complete[0][1].items():
        measured = complete[1][1][file]
        require(set(reference) == set(measured), f"Cached output keys differ: {file}")
        results[file] = {
            key: dict(bitwise_equal=value.shape == measured[key].shape and value.dtype == measured[key].dtype
                      and value.tobytes() == measured[key].tobytes(),
                      max_abs_diff=float(np.max(np.abs(value - measured[key]))))
            for key, value in reference.items()
        }
    proof = dict(
        identical=all(summary["bitwise_equal"] for archive in results.values() for summary in archive.values()),
        arrays=results, supplement_sha256=sha(SUPPLEMENT),
        receipts={row[0]["id"]: {key: row[0][key] for key in
                                  ("scene_seconds", "checkpoint_seconds", "peak_allocated", "peak_reserved")}
                  | {"occupied_seconds": row[2]["occupied_seconds"], "complete_sha256": row[2]["complete_sha256"]}
                  for row in complete},
    )
    seal(PROOF, proof)
    require(proof["identical"], "Cached anchor predictions are not bitwise identical")


def execute(record, mode, limit):
    supplement = read(SUPPLEMENT)
    require(supplement["base_registration_sha256"] == sha(raster.REGISTER) and
            supplement["loader_sha256"] == sha(__file__), "Checkpoint supplement changed")
    sha_on_volume(record)
    if mode == "anchor":
        _, candidate = anchor_entry(record)
        record = dict(record, resolution=[candidate])
    else:
        proof = read(PROOF)
        require(proof["identical"] and proof["supplement_sha256"] == sha(SUPPLEMENT),
                "Cached checkpoint has no exact parity receipt")

    local = raster.spacing.local
    original_mount = local.mount
    original_quiet = raster.observe_gpu_quiet

    def recorded_mount(source, target, writable=False):
        if target == TARGET:
            require(Path(source) == local.gpu.WEIGHTS and not writable, "Unexpected checkpoint mount request")
            return volume_mount()
        return original_mount(source, target, writable)

    def recorded_quiet():
        return dict(original_quiet(), checkpoint_storage="docker_native", checkpoint_volume=VOLUME,
                    checkpoint_supplement_sha256=sha(SUPPLEMENT))

    with patch.object(local, "mount", recorded_mount), patch.object(raster, "observe_gpu_quiet", recorded_quiet):
        raster.run(record, "resolution", limit, False, None)
    if mode == "anchor":
        parity(read(raster.REGISTER))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "anchor", "run"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    record = read(raster.REGISTER)
    if args.action == "register":
        register(record)
    else:
        execute(record, args.action, args.limit)


if __name__ == "__main__":
    main()
