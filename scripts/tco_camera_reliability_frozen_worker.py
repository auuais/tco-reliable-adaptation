"""Extend the checked frozen-five-view worker to the registered raster sweep."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run_tco_spacing_frozen as frozen
from run_profiled_d0 import sha, write_new
from run_tco_frozen_prefix import signature
from tco_final_ln_protocol import read


RASTERS = ((224, 294), (266, 350), (308, 406), (350, 462), (392, 518))


def run(job, packet, out):
    def sweep_inputs(path, expected, fixed):
        if fixed or sha(path) != expected:
            raise ValueError("Unexpected frozen input or packet hash")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: np.ascontiguousarray(archive[key]) for key in archive.files}
        if set(arrays) != {"images", "extrs", "intrs"}:
            raise ValueError("The input must contain only RGB and camera priors")
        rgb, extr, intr = (arrays[key] for key in ("images", "extrs", "intrs"))
        if (rgb.shape != (5, 3, *job["raster"]) or extr.shape != (5, 3, 4)
                or intr.shape != (5, 3, 3) or rgb.min() < 0 or rgb.max() > 1
                or any(value.dtype != np.float32 or not np.isfinite(value).all() for value in arrays.values())):
            raise ValueError("Invalid five-view sweep packet")
        return dict(images=torch.from_numpy(rgb), extrs=extr, intrs=intr), signature(
            dict(rgb=rgb, poses=extr, intrinsics=intr))

    if tuple(job["raster"]) not in RASTERS or job["model_worker_sha256"] != sha(__file__):
        raise ValueError("Unexpected raster or worker identity")
    with patch.object(frozen, "inputs", sweep_inputs):
        frozen.run(job, packet, out)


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
