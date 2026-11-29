"""Score completed projection outputs with isolated CPU-only workers and two low-priority cores."""
import argparse
from functools import partial
from unittest.mock import patch

import score_tco_fixed_camera as scoring
from score_tco_frontier_low_cpu import launch_low_cpu
from tco_frontier_projection_stage import PRIVATE, PUBLIC, REGISTER, STUDY, gpu, screen
from tco_final_ln_protocol import read


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-only",action="store_true",help="Score newly sealed cases during a queue, without publishing a partial immutable decision.")
    args=parser.parse_args()
    launch=partial(launch_low_cpu,private=PRIVATE,prepared=screen.PACKETS)
    with patch.object(gpu,"PRIVATE",PRIVATE), patch.multiple(scoring, MANIFEST=REGISTER, PRIVATE=PRIVATE,
            PUBLIC=PUBLIC, STUDY=STUDY, PREP=screen.PACKETS, launch=launch):
        if args.ready_only:
            tasks=[]
            for job in read(REGISTER)["jobs"]:
                locations=gpu.attempts(job)
                if job["phase"]=="engineering" or not locations or not (locations[-1]/"terminal.json").is_file():
                    continue
                folder,terminal=gpu.terminal_rows(job)[-1]
                if terminal["status"]=="completed":
                    tasks.append(dict(job=job,path=folder.relative_to(PRIVATE/"cases").as_posix(),
                                      receipt_sha256=terminal["complete_sha256"]))
            launch(tasks,False)
        else:
            scoring.release()
