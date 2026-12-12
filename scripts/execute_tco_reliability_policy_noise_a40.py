"""Execute an exported reliability queue within an authorized A40 session."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from tco_final_ln_protocol import ALLOCATOR, read, seal, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("noise", "policy"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=int, default=1500)
    args = parser.parse_args()
    root = args.directory.resolve()
    queue = read(root/f"{args.panel}_queue.json")
    envir = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=ALLOCATOR, HF_HUB_OFFLINE="1",
                 TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    worker = Path(__file__).with_name("tco_reliability_policy_noise_a40.py")
    tried = 0
    for case in queue["cases"]:
        job_path = root / case["job"]
        output = job_path.parent / "model"
        receipt = output / "complete.json"
        if receipt.exists():
            continue
        if args.limit is not None and tried >= args.limit:
            break
        if (root / "PAUSE").is_file():
            break
        tried += 1
        attempt = output.parent / "attempts"
        attempt.mkdir(exist_ok=True)
        ordinal = len(list(attempt.glob("*.txt"))) + 1
        if output.exists():
            output.rename(attempt / f"model_{ordinal - 1:02d}")
        log = attempt / f"log_{ordinal:02d}.txt"
        start = monotonic()
        command = [sys.executable, "-u", str(worker), str(job_path), str(root/case["packet"]),
                   str(output), str(args.checkpoint)]
        print("Start", case["id"], flush=True)
        try:
            with log.open("xb") as stream:
                result = subprocess.run(command, env=envir, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=args.timeout)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
        complete = code == 0 and receipt.exists()
        seal(attempt / f"terminal_{ordinal:02d}.json",
             dict(id=case["id"], status="completed" if complete else "failed", process_code=code,
                  receipt_sha256=sha(receipt) if complete else None, log_sha256=sha(log),
                  elapsed_seconds=monotonic()-start))
        print(case["id"], "completed" if complete else f"failed {code}", flush=True)


if __name__ == "__main__":
    main()
