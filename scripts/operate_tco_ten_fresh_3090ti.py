"""Run and return the five standard ten-update cases on a leased RTX 3090 Ti."""

from functools import partial

import operate_tco_frontier_3090_timeout as prior
from operate_tco_ten_fresh_3090 import validate_transfer
from prepare_tco_ten_fresh_3090 import POLICY_TI, PRIVATE_TI, WORKER
from run_tco_ten_fresh_3090 import DEADLINE, DEVICE_TI, DEVICE_NAMESPACES
from tco_final_ln_protocol import read


if __name__ == "__main__":
    budget = read(POLICY_TI)
    prior.main(private=PRIVATE_TI, default=None, worker=WORKER.name, fixed_timeout=DEADLINE,
               validate_transfer=partial(validate_transfer, policy_path=POLICY_TI, private=PRIVATE_TI),
               max_hourly_usd=budget["max_all_in_hourly_usd"], max_session_usd=budget["max_session_usd"],
               max_session_minutes=budget["max_session_minutes_including_stop_margin"],
               device=DEVICE_TI, namespace=DEVICE_NAMESPACES[DEVICE_TI], bootstrap_archive="bootstrap_ti.tar",
               bootstrap_script="bootstrap_ti.py", bootstrap_gpu="RTX3090TI")
