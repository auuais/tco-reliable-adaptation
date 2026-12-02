"""Recompute the sealed adaptive-stop report from cached CPU scores."""
import json
from unittest.mock import patch

import report_tco_step8_adaptive as study
from tco_final_ln_protocol import read, seal, sha


def verify_cached_scores(tasks, _roster):
    missing = [
        task["job"]["id"]
        for task in tasks
        if not (study.PRIVATE / "scores" / f'{task["job"]["id"]}.json').is_file()
    ]
    if missing:
        raise ValueError("Missing cached CPU scores: " + ", ".join(missing))


def verify_seal(path, record):
    if not path.is_file():
        raise FileNotFoundError(path)
    # Serialized JSON uses lists for the scorer's (site, seed) tuples.
    seal(path, json.loads(json.dumps(record, allow_nan=False)))


def main():
    audit = read(study.PUBLIC / "independent_audit.json")
    expected = audit["output_sha256"]
    for name, digest in expected.items():
        if sha(study.PUBLIC / name) != digest:
            raise ValueError(f"Sealed output digest differs: {name}")
    if sha(study.MANIFEST) != audit["registration_sha256"]:
        raise ValueError("Sealed registration digest differs")
    with patch.multiple(study, launch_scores=verify_cached_scores, seal=verify_seal):
        study.report()
    print(f"Verified {audit['scored_maps']} cached CPU scores and {len(expected)} sealed output hashes.")


if __name__ == "__main__":
    main()
