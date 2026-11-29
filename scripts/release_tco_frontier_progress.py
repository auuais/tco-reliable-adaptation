"""Release immutable completed cases while a different predeclared GPU case is running."""
from functools import partial
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
import score_tco_fixed_camera as scorer
from score_tco_frontier_low_cpu import launch_low_cpu
from tco_final_ln_protocol import read
from tco_frontier_stage1_gpu import LEDGER, PACKETS, PRIVATE, PUBLIC, STUDY


def release():
    # Freeze the set of completed attempts before CPU rescores start. Later GPU
    # completions enter the next snapshot even when the score queue takes minutes.
    attempts = {}
    with patch.object(gpu,"PRIVATE",PRIVATE):
        for job in read(LEDGER)["jobs"]:
            paths = gpu.attempts(job)
            if paths and not (paths[-1]/"terminal.json").is_file():
                active_job = paths[-1]/"job.json"
                if active_job.is_file() and read(active_job) != job:
                    raise ValueError("Active local attempt differs from the signed case")
                attempts[job["id"]] = [(None,dict(status="running"))]
            else:
                attempts[job["id"]] = gpu.terminal_rows(job)
    low = partial(launch_low_cpu, private=PRIVATE, prepared=PACKETS)
    with patch.multiple(scorer, MANIFEST=LEDGER, PRIVATE=PRIVATE, PUBLIC=PUBLIC/"stage1_gpu",
                        STUDY=STUDY, PREP=PACKETS, launch=low,
                        terminal_rows=lambda job:attempts[job["id"]]):
        scorer.release()


if __name__ == "__main__":
    release()
