"""Score completed projection outputs with isolated CPU-only workers and two low-priority cores."""
from functools import partial
from unittest.mock import patch

import score_tco_fixed_camera as scoring
from score_tco_frontier_low_cpu import launch_low_cpu
from tco_frontier_projection_stage import PRIVATE, PUBLIC, REGISTER, STUDY, gpu, screen


if __name__=="__main__":
    launch=partial(launch_low_cpu,private=PRIVATE,prepared=screen.PACKETS)
    with patch.object(gpu,"PRIVATE",PRIVATE), patch.multiple(scoring, MANIFEST=REGISTER, PRIVATE=PRIVATE,
            PUBLIC=PUBLIC, STUDY=STUDY, PREP=screen.PACKETS, launch=launch):
        scoring.release()
