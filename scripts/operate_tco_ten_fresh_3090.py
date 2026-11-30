"""Collect the five fixed fresh Full10 cases from an explicitly approved, already running RTX 3090."""

import operate_tco_frontier_3090_timeout as prior
from prepare_tco_ten_fresh_3090 import POLICY, PRIMARY_SEAL, PRIVATE, WORKER
from run_tco_ten_fresh_3090 import DEADLINE
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import read, sha


def validate_transfer(path, receipt, policy_path=POLICY, private=PRIVATE):
    committed(policy_path, PRIMARY_SEAL)
    policy = read(policy_path)
    if (path.resolve().parent.parent != private.resolve()
            or receipt["recovery_policy_sha256"] != sha(policy_path)
            or receipt["primary_prediction_seal_sha256"] != sha(PRIMARY_SEAL)
            or receipt["cases"] != policy["case_ids"]):
        raise ValueError("Unexpected model-only recovery input")


if __name__ == "__main__":
    budget = read(POLICY)
    prior.main(private=PRIVATE, default=None, worker=WORKER.name, fixed_timeout=DEADLINE,
               validate_transfer=validate_transfer, max_hourly_usd=budget["max_all_in_hourly_usd"],
               max_session_minutes=budget["max_session_minutes_including_stop_margin"])
