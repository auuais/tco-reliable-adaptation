"""Score the ten remaining Full10 controls, including permanently missing registered outcomes."""
import time

from release_tco_frontier_progress import release
from tco_final_ln_protocol import read
from tco_frontier_stage1_gpu import LEDGER, PRIVATE


def terminal(job, policy):
    locations = sorted((PRIVATE/"cases"/job["id"]).glob("attempt[0-9][0-9]"))
    if not locations:
        return False
    last = locations[-1]/"terminal.json"
    if not last.is_file():
        return False
    status = read(last)["status"]
    return status not in policy["retry_statuses"] or len(locations)>=policy["max_attempts"]


def main():
    roster = read(LEDGER)
    jobs = [j for j in roster["jobs"] if j["arm"]=="Full10" and j["batch"]=="replicate"]
    if len(jobs)!=10:
        raise ValueError("Expected ten ordinary matched replication slots")
    thresholds = (4,5,8,10)
    for count in thresholds:
        while sum(terminal(j,roster["evaluation"]) for j in jobs)<count:
            time.sleep(20)
        release()
        print("Released snapshot covering at least", count, "terminal native replication slots",flush=True)


if __name__ == "__main__":
    main()
