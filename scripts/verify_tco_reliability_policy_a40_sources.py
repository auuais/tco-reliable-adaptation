"""Validate transferred source bytes against the preregistered A40 policy queue."""
import argparse
import hashlib
from pathlib import Path

from tco_final_ln_protocol import read, seal, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("protocol", type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    queue = read(root / "policy_queue.json")
    registered = read(args.protocol)
    if [read(root / case["job"]) for case in queue["cases"]] != registered["cases"]:
        raise ValueError("A40 policy queue differs from the published fallback registration")
    source_dir = Path(__file__).resolve().parent
    sources = {}
    for name, expected in registered["worker_sources_lf_sha256"].items():
        path = source_dir / name
        normalized = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if normalized != expected:
            raise ValueError(f"Executed wrapper differs from the lock: {name}")
        sources[name] = dict(actual_sha256=sha(path), normalized_sha256=normalized)
    seal(root / "a40_transferred_source_hashes.json",
         dict(protocol_sha256=sha(args.protocol), sources=sources,
              policy_queue_sha256=sha(root / "policy_queue.json")))


if __name__ == "__main__":
    main()
