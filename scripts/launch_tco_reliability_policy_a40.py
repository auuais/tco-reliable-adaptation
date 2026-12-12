"""Validate and launch the registered six-site queue on an already authorized A40."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staged_inputs", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    sources = Path(__file__).resolve().parent
    working = args.staged_inputs.resolve()
    prereg = working / "a40_fallback_protocol.json"
    subprocess.run([sys.executable, str(sources/"verify_tco_reliability_policy_a40_sources.py"),
                    str(working), str(prereg)], check=True)
    subprocess.run([sys.executable, str(sources/"execute_tco_reliability_policy_noise_a40.py"),
                    "policy", str(working), str(args.checkpoint)], check=True)


if __name__ == "__main__":
    main()
