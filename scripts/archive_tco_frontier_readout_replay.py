"""Check source-to-score links and mirror the completed CPU camera readout experiments."""
import argparse
from pathlib import Path
from unittest.mock import patch

import archive_tco_fixed_camera as archive
from tco_final_ln_protocol import ROOT, read, seal, sha


def mirror(stage):
    public=ROOT/"results/tco_frontier_v1"
    private=ROOT/"reports/tco_frontier_v1"/stage
    if stage=="camera_components":
        result=public/"camera_component_results.json"
        groups={r["group"] for r in read(result)["rows"]}
        if len(groups)!=30:
            raise ValueError("Incomplete prespecified camera-component screen")
    else:
        result=public/"camera_gauge/pilot_decision.json"
        expected=90 if read(result)["expand"] else 30
        groups={r["group"] for p in (public/stage).glob("*__*.json") for r in read(p)["rows"]}
        if len(groups)!=expected:
            raise ValueError("All promoted gauge rooms must be complete")
    files=set((private/"plans").glob("*.json"))
    for g in groups:
        receipt=private/"points"/g/"prediction.json"
        score=private/"scores"/(g+".json")
        r,s=read(receipt),read(score)
        if s["prediction_receipt_sha256"]!=sha(receipt) or r["group"]!=s["group"] or r["group"]!=g:
            raise ValueError("Unmatched CPU prediction and scoring records")
        files.update((receipt,score))
        for key,digest in r["scores_input_hashes"].items():
            cloud=receipt.parent/(key+".npy")
            if sha(cloud)!=digest or s["scores"][key]["point_sha256"]!=digest:
                raise ValueError("Changed dense reconstruction")
            files.add(cloud)
    dest=Path("E:/ResearchData/TCO/research_results/tco_frontier_v1")/stage
    entries={}
    with patch.object(archive,"MIRROR",dest):
        for path in sorted(files):
            rel=path.relative_to(private)
            digest=sha(path)
            archive.mirror_file(path,rel,digest)
            entries[rel.as_posix()]=dict(sha256=digest,bytes=path.stat().st_size)
    record=dest/"snapshots"/(sha(result)[:16]+".json")
    seal(record,dict(result_sha256=sha(result),files=entries))
    seal(public/stage/"archive_receipt.json",dict(snapshot_sha256=sha(record),result_sha256=sha(result),
         predictions=len(groups),files=len(entries),bytes=sum(v["bytes"] for v in entries.values()),
         verified_disks=["C:","E:"],rental_usd=0))
    print(stage,"verified",len(entries),"files from",len(groups),"outputs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("camera_components","camera_gauge"))
    mirror(p.parse_args().stage)
