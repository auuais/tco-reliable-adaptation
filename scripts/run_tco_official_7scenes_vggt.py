"""Export both frozen VGGT RGB-only point readouts on the official sparse split."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/tco_official_7scenes_a40_v1"
UPSTREAM = REPO / "third_party/TCO"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def launch_local(args):
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import DOCKER, device, docker_base, mount
    from tco_final_ln_protocol import IMAGE

    cmd = docker_base("tco-official-frozen-" + uuid4().hex[:8], gpu=True)
    cmd[cmd.index("create")] = "run"
    cmd.insert(cmd.index("run") + 1, "--rm")
    args.output.mkdir(parents=True, exist_ok=True)
    cmd += mount(args.output.resolve(), "/predictions", True)
    cmd += mount(args.checkpoint.resolve(), "/checkpoint")
    for relative in ("data/official_7scenes_v1/model",
                     "results/tco_official_7scenes_a40_v1/model_packets.json",
                     "results/tco_official_7scenes_a40_v1/execution.json"):
        cmd += mount(REPO / relative, "/workspace/" + relative)
    cmd += [IMAGE, "python", "-B", "-u", "scripts/" + Path(__file__).name,
            "--checkpoint", "/checkpoint", "--output", "/predictions"]
    with host_lock():
        live = subprocess.check_output(DOCKER + ["ps", "-q"], text=True, timeout=25).splitlines()
        containers = json.loads(subprocess.check_output(
            DOCKER + ["inspect", *live], text=True, timeout=25)) if live else []
        for container in containers:
            name = container["Name"]
            config = container["Config"]
            if container["HostConfig"].get("DeviceRequests"):
                raise RuntimeError(f"GPU already assigned to container {name}")
            if container["State"].get("Paused") or not (
                "tco.study" in (config.get("Labels") or {}) or name.startswith(("/tco-", "/frontier-"))
            ):
                continue
            if not (name.startswith("/tco-six120-frozen-score-")
                    and "CUDA_VISIBLE_DEVICES=" in config["Env"]):
                raise RuntimeError(f"Unexpected active research container {name}")
        print(device(), flush=True)
        subprocess.run(cmd, check=True)


def predict(args):
    import numpy as np
    import torch

    sys.path[:0] = [str(UPSTREAM / "base_models/vggt"), str(UPSTREAM)]
    from vggt.models.vggt import VGGT
    from utils.geometry import pose_encoding_to_extri_intri, unproject_depth_to_world_points_torch

    manifest = STUDY / "model_packets.json"
    execution = json.loads((STUDY / "execution.json").read_text(encoding="utf-8"))
    checkpoint_hash = sha256(args.checkpoint / "model.safetensors")
    if checkpoint_hash != execution["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the A40 TCO study")
    packets = json.loads(manifest.read_text(encoding="utf-8"))["packets"]
    frames_path = UPSTREAM / "datasets/seq-id-maps/7scenes_mv-recon_seq-id-map-kf200.json"
    frame_map = json.loads(frames_path.read_text(encoding="utf-8"))
    if {name: pin["frames"] for name, pin in packets.items()} != frame_map:
        raise ValueError("Frame map differs from the authors' official sparse split")

    model = VGGT.from_pretrained(str(args.checkpoint), enable_track=False).eval().to("cuda")
    torch.backends.cudnn.benchmark = False
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "model": "vggt.models.vggt.VGGT",
        "inputs": ["images"],
        "optimizer_updates": 0,
        "autocast": str(dtype),
        "autocast_cache_enabled": False,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "checkpoint_sha256": checkpoint_hash,
        "packet_manifest_sha256": sha256(manifest),
        "runner_sha256": sha256(Path(__file__)),
        "vggt_source_sha256": sha256(UPSTREAM / "base_models/vggt/vggt/models/vggt.py"),
        "sequences": {},
    }
    for sequence, pin in packets.items():
        source = REPO / pin["path"]
        if sha256(source) != pin["sha256"]:
            raise ValueError(f"Changed official RGB packet: {source}")
        with np.load(source, allow_pickle=False) as packet:
            rgb, frames = packet["images"], packet["ind"]
        if frames.tolist() != pin["frames"] or rgb.shape != (len(frames), 3, 392, 518):
            raise ValueError(f"Unexpected ordered frames or raster: {source}")
        images = torch.from_numpy(rgb).unsqueeze(0).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, cache_enabled=False):
            outputs = model(images)
        with torch.no_grad():
            extrinsics, intrinsics = pose_encoding_to_extri_intri(outputs["pose_enc"], rgb.shape[-2:])
            depth_world = unproject_depth_to_world_points_torch(
                outputs["depth"].float(), extrinsics.float(), intrinsics.float())
            prediction = outputs["world_points"][0].float().cpu().numpy()
            depth_prediction = depth_world[0].float().cpu().numpy()
        seconds = time.perf_counter() - started
        output = args.output / f"{sequence}.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".pending.npz")
        np.savez(temporary, pred_pts=prediction, depth_pred_pts=depth_prediction, ind=frames,
                 input_file_sha256=pin["sha256"])
        temporary.replace(output)
        row = receipt["sequences"][sequence] = {
            "input_file_sha256": pin["sha256"], "prediction_sha256": sha256(output),
            "seconds_two_readouts": seconds, "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        row_receipt = output.with_suffix(".json")
        row_temporary = row_receipt.with_suffix(".pending.json")
        row_temporary.write_text(json.dumps(row) + "\n", encoding="utf-8")
        row_temporary.replace(row_receipt)
        del outputs, depth_world
        print(f"Exported {sequence} ({len(frames)} views) in {seconds:.2f}s", flush=True)
    temporary = args.output / "inference.pending.json"
    temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output / "inference.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local", action="store_true", help="Use the registered local CUDA container")
    args = parser.parse_args()
    if args.local:
        launch_local(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
