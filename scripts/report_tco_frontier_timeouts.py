"""Publish wall-clock and provenance for each native registration with two timeouts."""
import re

from tco_final_ln_protocol import read, seal, sha
from tco_frontier_stage1_gpu import LEDGER, PRIVATE, PUBLIC


def main():
    roster = read(LEDGER)
    for job in roster["jobs"]:
        attempts = sorted((PRIVATE/"cases"/job["id"]).glob("attempt[0-9][0-9]"))
        if len(attempts)!=roster["evaluation"]["max_attempts"] or not all((p/"terminal.json").exists() for p in attempts):
            continue
        terminals = [read(p/"terminal.json") for p in attempts]
        if not all(t["status"]=="timeout" for t in terminals):
            continue
        evidence = []
        for attempt, terminal in zip(attempts,terminals):
            start = read(attempt/"start.json")
            if (not terminal["stopped"] or terminal["complete_sha256"] is not None
                    or read(attempt/"job.json")!=job or start["registration_sha256"]!=sha(LEDGER)):
                raise ValueError("Timeout provenance mismatch")
            log = attempt/"stdout.log"
            printed = re.findall(r"^\s*(\d+)\s*\|",log.read_text(errors="replace"),re.MULTILINE)
            evidence.append(dict(attempt=terminal["attempt"],status="timeout",stopped=True,
                        wall_seconds=terminal["wall_seconds"],model_deadline_seconds=start["timeout_seconds"],
                        last_printed_zero_based_forward_loss=int(printed[-1]) if printed else None,
                        stdout_sha256=sha(log), start_sha256=sha(attempt/"start.json"),
                        terminal_sha256=sha(attempt/"terminal.json"),rental_compute_usd=0))
        target=PUBLIC/"stage1_gpu"/"exhausted"/(job["id"]+".json")
        seal(target,dict(id=job["id"],room=job["room"],seed=job["seed"],arm=job["arm"],
             input_sha256=job["input_sha256"],reference_sha256=job["reference_sha256"],registration_sha256=sha(LEDGER),
             attempts=evidence,surface_score_available=False,completed_adam_updates_unverified=True))
        print(target)


if __name__=="__main__":
    main()
