"""Deploy the registered two-cycle schedule in the unchanged five-view TCO worker."""
import argparse
from pathlib import Path
from unittest.mock import patch

import run_tco_fixed_camera as worker
from tco_final_ln_protocol import read
from tco_frontier_source_schedule import balanced_renderer, balanced_sources


def run(job, packet, out):
    supported = {"BalancedFull10":"Full10", "BalancedCache10":"Cache10"}
    if job["arm"] not in supported or job["steps"] != 10 or job["profile"] != "clean":
        raise ValueError("Unexpected balanced candidate")
    native_write = worker.write_new

    def record(path, result):
        if path.name == "complete.json":
            sources = [p[0] for p in result["view_permutations"]]
            if sources != balanced_sources(job["seed"]) or len(result["losses"]) != 10:
                raise ValueError("Worker did not record the actual balanced source schedule")
            result = dict(result, arm=job["arm"], renderer_sources=sources)
        return native_write(path, result)

    with balanced_renderer(worker.torch, worker.base.tco_module, job["seed"]), patch.object(worker, "write_new", record):
        worker.run(dict(job, arm=supported[job["arm"]]), packet, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job","inputs","out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        run(read(args.job), args.inputs, args.out)
    except Exception as exc:
        worker.write_new(args.out / "failed.json", dict(error_type=type(exc).__name__, message=str(exc)))
        raise
