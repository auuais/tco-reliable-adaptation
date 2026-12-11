"""Export both registered frozen VGGT readouts from one five-view forward."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from run_profiled_d0 import sha, write_new
from run_tco_courtyard_camera import seed_model
from run_tco_final_ln_model import CAP, inputs, warm_local
from run_tco_fixed_camera import clock, cloud, peaks
from run_tco_frozen_prefix import CHECKPOINT, export, signature
from tco_final_ln_protocol import read
from tco_fixed_camera_policy import gauge, homogeneous
from utils.geometry import extrinsics_to_se3, pose_encoding_to_extri_intri
from vggt.models.vggt import VGGT


def run(job, packet, out):
    if job["method"] != "FrozenVGGT" or job["steps"] != 0:
        raise ValueError("Expected the registered frozen VGGT job")
    fraction = warm_local()
    seed_model(job["seed"])
    data, input_digest = inputs(packet, job["input_file_sha256"], fixed=False)
    if input_digest != job["input_sha256"]:
        raise ValueError("Decoded frozen input differs from registration")

    free_before, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    cold = perf_counter()
    model = VGGT.from_pretrained(CHECKPOINT, enable_track=False).eval()
    loaded = perf_counter()
    model.cuda()
    torch.cuda.manual_seed(job["seed"])
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            prediction = model(data["images"].cuda().unsqueeze(0))
        with torch.autocast("cuda", enabled=False):
            extr, intr = pose_encoding_to_extri_intri(prediction["pose_enc"],
                                                      image_size_hw=data["images"].shape[-2:],
                                                      build_intrinsics=True)
            extr = extrinsics_to_se3(extr)
            depth = prediction["depth"]
        del prediction
        branch = clock()
        shared_peak = peaks()
        torch.cuda.reset_peak_memory_stats()
        native = cloud(depth, extr, intr)
        primary_end = clock()
        allocated, reserved = map(max, zip(shared_peak, peaks()))
        torch.cuda.reset_peak_memory_stats()
        alternative = clock()
        prior = homogeneous(torch.from_numpy(data["extrs"]).float().cuda().unsqueeze(0))
        camera = torch.from_numpy(data["intrs"]).float().cuda().unsqueeze(0)
        scale, scale_report = gauge(prior, extr)
        supplied = cloud(depth.float() * scale, prior, camera)
        supplied_end = clock()
        supplied_allocated, supplied_reserved = map(max, zip(shared_peak, peaks()))

    native_arrays = dict(canonical=native, depth=export(depth), extrinsics=export(extr), intrinsics=export(intr))
    readouts = dict(canonical_native=native, canonical_supplied=supplied)
    if (not all(np.isfinite(array).all() for array in (*native_arrays.values(), supplied))
            or native.shape != (5, *data["images"].shape[-2:], 3) or supplied.shape != native.shape
            or native.dtype != np.float32 or supplied.dtype != np.float32
            or max(allocated, supplied_allocated) > CAP):
        raise ValueError("Invalid frozen geometry or allocator receipt")
    np.savez_compressed(out / "prediction.npz", **native_arrays)
    np.savez_compressed(out / "readouts.npz", **readouts)
    stats = torch.cuda.memory_stats()
    write_new(out / "complete.json", dict(
        job, completed_adam_updates=0, active_counts=[], view_permutations=[],
        predictions_sha256=sha(out / "prediction.npz"), output_sha256=signature(native_arrays),
        readouts_sha256=sha(out / "readouts.npz"), readouts_array_sha256=signature(readouts),
        final_predicted_scale=scale_report, raster_shape=list(data["images"].shape),
        cold_seconds=primary_end-cold, checkpoint_seconds=loaded-cold, scene_seconds=primary_end-loaded,
        shared_model_seconds=branch-loaded, primary_readout_seconds=primary_end-branch,
        supplied_scene_seconds=(branch-loaded)+(supplied_end-alternative),
        supplied_readout_seconds=supplied_end-alternative, peak_allocated=allocated, peak_reserved=reserved,
        supplied_peak_allocated=supplied_allocated, supplied_peak_reserved=supplied_reserved,
        cap_bytes=CAP, cap_mib=8960, cuda_free_before=free_before, cuda_free_after=torch.cuda.mem_get_info()[0],
        cuda_device_total=total, allocation_retries=stats.get("num_alloc_retries"), oom_count=stats.get("num_ooms"),
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                     fraction=fraction), rental_compute_usd=0))
    print(job["id"], "complete", "both frozen readouts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        run(job, args.inputs, args.out)
    except Exception as exc:
        write_new(args.out / "failed.json", dict(id=job["id"], error_type=type(exc).__name__, message=str(exc)))
        raise


if __name__ == "__main__":
    main()
