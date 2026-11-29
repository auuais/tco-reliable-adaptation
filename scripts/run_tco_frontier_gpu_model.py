"""Run a ten-step TCO or one-stage refresh with the already verified camera-readout worker."""
import argparse
import faulthandler
from pathlib import Path
from unittest.mock import patch

from run_profiled_d0 import write_new
import run_tco_fixed_camera as worker
from tco_final_ln_protocol import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    if job["arm"] not in ("Full10", "Cache10", "Narrow") or job["steps"] != 10 or job["profile"] != "clean":
        raise ValueError("Unregistered TCO path")
    args.out.mkdir(parents=True, exist_ok=False)
    faulthandler.dump_traceback_later(150, repeat=True)
    try:
        # HybridAdamAudit implements Narrow; the earlier study allowed only its own enumerated arms.
        with patch.dict(worker.STEPS, {"Narrow": 10}):
            worker.run(job, args.inputs, args.out)
    except Exception as exc:
        write_new(args.out/"failed.json", dict(id=job["id"], error_type=type(exc).__name__,
                                               message=str(exc), rental_compute_usd=0))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
