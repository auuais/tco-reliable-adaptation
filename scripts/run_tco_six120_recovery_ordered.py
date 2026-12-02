"""Dispatch the frozen supplemental recovery in the original dataset order."""

from pathlib import Path
from unittest.mock import patch

import run_tco_six120_recovery as recovery
from run_tco_six120_queue import ORDER
from tco_final_ln_protocol import read, sha
from tco_six120_protocol import require


AMENDMENT = recovery.STUDY_DIR / "supplemental_recovery_dispatch_amendment.json"


def main():
    amendment = read(AMENDMENT)
    require(amendment["code_sha256"] == sha(Path(__file__))
            and amendment["executor_sha256"] == sha(recovery.EXECUTOR)
            and amendment["protocol_sha256"] == sha(recovery.PROTOCOL)
            and amendment["dataset_dispatch_order"] == list(ORDER), "Recovery dispatch differs from frozen schedule")
    original = recovery.frozen_schedule

    def in_dispatch_order(study):
        groups = original(study)
        require(set(groups) == set(ORDER), "Recovery dispatch datasets differ from study roster")
        return {dataset: groups[dataset] for dataset in ORDER}

    with patch.object(recovery, "frozen_schedule", in_dispatch_order):
        recovery.main()


if __name__ == "__main__":
    main()
