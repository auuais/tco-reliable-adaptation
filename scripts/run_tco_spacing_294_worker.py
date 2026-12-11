"""Allow 224×294 input packets through the ordinary five-view spacing workers."""

import argparse
import faulthandler
from pathlib import Path
from unittest.mock import patch

import run_tco_fixed_camera as native
import run_tco_spacing_frozen as frozen
import tco_frontier_40step_worker as forty
from run_profiled_d0 import sha, write_new
from run_tco_final_ln_model import inputs
from tco_final_ln_protocol import read


def smaller_input(path, expected, fixed):
    data, digest = inputs(path, expected, fixed=True)
    if tuple(data["images"].shape) != (5, 3, 224, 294):
        raise ValueError("Expected the registered 224×294 five-view raster")
    return data, digest


def run(job, packet, out):
    if job["raster"] != [224, 294] or job["model_worker_sha256"] != sha(__file__):
        raise ValueError("Unexpected sensitivity job or worker identity")
    method = job["method"]
    if method == "FrozenVGGT":
        with patch.object(frozen, "inputs", smaller_input):
            frozen.run(job, packet, out)
        return
    with patch.object(native, "inputs", smaller_input):
        if method == "TCO10":
            native.run(job, packet, out)
        elif method == "TCO40":
            writer = native.write_new

            def write_receipt(path, value):
                if path.name == "complete.json":
                    value = dict(value, model_worker_sha256=job["model_worker_sha256"],
                                 horizon_worker_sha256=sha(forty.__file__))
                writer(path, value)

            with patch.object(native, "write_new", write_receipt):
                forty.run(dict(job, model_worker_sha256=sha(forty.__file__)), packet, out)
        else:
            raise ValueError(f"Unexpected sensitivity method: {method}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    args.out.mkdir(parents=True, exist_ok=False)
    faulthandler.dump_traceback_later(150, repeat=True)
    try:
        run(job, args.inputs, args.out)
    except Exception as exc:
        write_new(args.out / "failed.json", dict(id=job["id"], error_type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
