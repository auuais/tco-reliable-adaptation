"""Resume the original Cache10/Narrow pairs without launching another team's Full10 controls."""
import argparse
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
from run_profiled_d1_local import host_lock
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, sha
from tco_frontier_stage1_gpu import LEDGER, PACKETS, PINNED, PRIVATE, STUDY, WORKER, validate_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pairs", type=int, help="Yield the device after this many pending room/seed pairs.")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.max_pairs is not None and args.max_pairs < 1:
        parser.error("--max-pairs must be positive")
    registration = read(LEDGER)
    committed(LEDGER, WORKER, Path(__file__), *[ROOT/p for p in PINNED])
    if any(sha(ROOT/p)!=checksum for p,checksum in registration["pins"].items()):
        raise RuntimeError("An original registered worker dependency changed")
    selected = [job for job in registration["jobs"] if job["arm"] in ("Cache10","Narrow")]
    prefix = PRIVATE/"HOLD_CACHED_AT_PAIR"
    groups = [(key,list(jobs)) for key,jobs in groupby(selected,lambda j:(j["room"],j["seed"]))]
    if len(groups)!=15 or any({j["arm"] for j in jobs}!={"Cache10","Narrow"} for _,jobs in groups):
        raise ValueError("Original matched cache pairs are incomplete")
    with patch.multiple(gpu,MANIFEST=LEDGER,PRIVATE=PRIVATE,STUDY=STUDY,PREP=PACKETS,WORKER=WORKER):
        if args.status:
            for (room, seed), jobs in groups:
                state = []
                for job in jobs:
                    attempts = gpu.attempts(job)
                    terminal = attempts[-1]/"terminal.json" if attempts else None
                    state.append(read(terminal)["status"] if terminal and terminal.exists() else "running" if attempts else "pending")
                print(room,seed,*state)
            return
        with host_lock():
            gpu.verify_runtime(registration)
            started = 0
            for (room,seed),jobs in groups:
                prior = [gpu.terminal_rows(j) for j in jobs]
                if all(a and a[-1][1]["status"]=="completed" for a in prior):
                    continue
                if prefix.exists() or (PRIVATE/"PAUSE").exists() or args.max_pairs is not None and started>=args.max_pairs:
                    print("Yielding before",room,seed,flush=True)
                    break
                for job in jobs:
                    status = gpu.launch(job,registration)
                    if status in registration["evaluation"]["retry_statuses"]:
                        status = gpu.launch(job,registration)
                    if status!="completed":
                        raise RuntimeError(f"Inspect {job['id']}: {status}")
                    validate_results(job,gpu.attempts(job)[-1])
                started += 1


if __name__ == "__main__":
    main()
