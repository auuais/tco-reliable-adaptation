"""Release each tranche of sealed original cached pairs and verify the final local copies."""
from collections import defaultdict
import time

from archive_tco_frontier_sealed import main as mirror
from release_tco_frontier_progress import release
from report_tco_frontier_stage1 import analyze
from tco_final_ln_protocol import read, seal, sha
from tco_frontier_stage1_gpu import LEDGER, PUBLIC
from watch_tco_frontier_controls import terminal


def main():
    roster = read(LEDGER)
    pairs = defaultdict(list)
    for j in roster["jobs"]:
        if j["arm"] in ("Cache10","Narrow"):
            pairs[j["room"],j["seed"]].append(j)
    if len(pairs)!=15 or any(len(jobs)!=2 for jobs in pairs.values()):
        raise ValueError("Incorrect original cached roster")
    for target in (6,9,12,15):
        while sum(all(terminal(j,roster["evaluation"]) for j in jobs) for jobs in pairs.values())<target:
            time.sleep(15)
        release()
        print("Published original cached pairs:",target,flush=True)
    source = PUBLIC/"stage1_gpu/gpu_rows.json"
    output = analyze(roster,read(source))
    output.update(score_file_sha256=sha(source),registration_sha256=sha(LEDGER))
    seal(PUBLIC/"stage1_gpu/final_original.json",output)
    mirror()


if __name__=="__main__":
    main()
