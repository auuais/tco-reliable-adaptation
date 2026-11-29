"""Verify two local copies of completed stage-one cases while later arms are running."""
import hashlib
from pathlib import Path
from unittest.mock import patch

import archive_tco_fixed_camera as archiving
from tco_final_ln_protocol import read, seal, sha
from tco_frontier_stage1_gpu import LEDGER, PRIVATE, PUBLIC, STUDY


def main():
    mirror = Path("E:/ResearchData/TCO/research_results")/STUDY/"stage1_gpu"
    files, ids = {}, []
    for job in read(LEDGER)["jobs"]:
        parent = PRIVATE/"cases"/job["id"]
        for path in sorted(parent.glob("attempt[0-9][0-9]")):
            terminal = path/"terminal.json"
            if not terminal.is_file():
                continue
            record = read(terminal)
            if not record["stopped"] or record["id"]!=job["id"] or read(path/"job.json")!=job:
                raise ValueError("Attempt receipt differs from registration")
            accepted = record["status"]=="completed"
            if accepted:
                model = path/"model"
                receipt_file = model/"complete.json"
                receipt = read(receipt_file)
                if (sha(receipt_file)!=record["complete_sha256"] or sha(model/"prediction.npz")!=receipt["predictions_sha256"]
                        or sha(model/"readouts.npz")!=receipt["readouts_sha256"]):
                    raise ValueError("Completed model or prediction changed")
                ids.append(job["id"])
            entries = [f for f in path.rglob("*") if f.is_file()]
            if accepted:
                for mode in ("first","independent"):
                    score = PRIVATE/"scores"/mode/(job["id"]+".json")
                    if score.is_file():
                        if read(score)["receipt_sha256"]!=record["complete_sha256"]:
                            raise ValueError("Unmatched score receipt")
                        entries.append(score)
            with patch.object(archiving,"MIRROR",mirror):
                for f in entries:
                    rel = f.relative_to(PRIVATE)
                    digest = sha(f)
                    archiving.mirror_file(f,rel,digest)
                    files[rel.as_posix()] = dict(sha256=digest,bytes=f.stat().st_size)
    if not ids:
        raise RuntimeError("No completed registered cases")
    key = hashlib.sha256(repr(sorted((k,v["sha256"]) for k,v in files.items())).encode()).hexdigest()[:16]
    target = mirror/"snapshots"/f"sealed_{key}.json"
    seal(target, dict(study=STUDY,registration_sha256=sha(LEDGER),files=files,completed=sorted(ids)))
    receipt = dict(registration_sha256=sha(LEDGER),snapshot_sha256=sha(target),verified_disks=["C:","E:"],
                   completed=len(ids),registered=len(read(LEDGER)["jobs"]),files=len(files),
                   bytes=sum(v["bytes"] for v in files.values()),rental_compute_usd=0)
    seal(PUBLIC/"stage1_gpu"/f"sealed_archive_{key}.json",receipt)
    print(receipt)


if __name__=="__main__":
    main()
