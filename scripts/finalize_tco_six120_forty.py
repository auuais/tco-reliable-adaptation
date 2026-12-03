"""Wait for this queue's completion seal, then publish and independently audit its report."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import sleep

from report_tco_six120_forty import ROOT, STUDY, require
from tco_final_ln_protocol import read, seal, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests" / f"{STUDY}.json")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / STUDY)
    args = parser.parse_args()
    completion = args.results / "queue_complete.json"
    print(f"Waiting for {completion.name} before running final reporting and independent CPU replay", flush=True)
    while not completion.exists():
        sleep(30)
    first = read(args.manifest)
    eligibility = args.results / "retry" / "eligibility.json"
    queue = read(completion)
    require(queue["study_sha256"] == sha(args.manifest) and queue["eligibility_sha256"] == sha(eligibility)
            and queue["first_attempt_count"] == first["first_attempt_count"]
            and queue["retry_attempt_count"] == 2 * sum(len(group["timeout_arms"])
                                                       for group in read(eligibility)["groups"].values()),
            "Queue completion seal differs from the registered study or eligibility")
    arguments = ["--manifest", str(args.manifest), "--results", str(args.results)]
    for script, extra in (("report_tco_six120_forty.py", []),
                          ("audit_tco_six120_forty.py", ["--first-pair"]),
                          ("audit_tco_six120_forty.py", [])):
        print("Running", script, *extra, flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / script), *arguments, *extra], check=True)
    output = args.results / "public"
    files = ("summary.json", "report.md", "independent_first_scored_pair.json", "independent_final_audit.json")
    seal(output / "complete.json", dict(queue_complete_sha256=sha(completion),
                                        outputs={name: sha(output / name) for name in files}))
    print("Final report and independent audit verified", flush=True)


if __name__ == "__main__":
    main()
