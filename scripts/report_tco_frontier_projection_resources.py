"""Record matched local ten-update resource measurements before CPU surface evaluation."""
import argparse

from tco_final_ln_protocol import read, seal, sha
from tco_frontier_projection_stage import PRIVATE, PUBLIC, REGISTER, screen


def completed(root,job):
    completed=[]
    for folder in sorted((root/"cases"/job["id"]).glob("attempt*")):
        terminal=folder/"terminal.json"
        if not terminal.is_file() or read(terminal)["status"]!="completed":
            continue
        path=folder/"model/complete.json"
        receipt=read(path)
        if (sha(path)!=read(terminal)["complete_sha256"] or any(receipt.get(k)!=v for k,v in job.items())
                or receipt["completed_adam_updates"]!=10 or receipt["active_counts"]!=[384]*10):
            raise ValueError("Case, update scope or receipt changed: "+job["id"])
        completed.append((receipt,sha(path)))
    if len(completed)>1:
        raise ValueError("Duplicate successful case")
    return completed[0] if completed else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room",choices=screen.ROOMS,required=True)
    parser.add_argument("--seed",type=int,choices=screen.SEEDS,required=True)
    args=parser.parse_args()
    filters=dict(seed=args.seed,room=args.room)
    controls=[j for j in read(screen.LEDGER)["jobs"] if j["arm"]=="Full10" and all(j[k]==v for k,v in filters.items())]
    control_job,=controls
    base=completed(screen.PRIVATE,control_job)
    if not base:
        raise RuntimeError("Missing ordinary control")
    primary=["supplied_scene_seconds","supplied_peak_allocated","supplied_peak_reserved","allocation_retries",
             "oom_count","placement_seconds","projection_policy"]
    def trim(receipt):
        return {k:receipt[k] for k in primary if k in receipt}
    rows=[]
    for j in read(REGISTER)["jobs"]:
        if j["phase"]!="clean" or any(j[k]!=v for k,v in filters.items()):
            continue
        pair=completed(PRIVATE,j)
        if not pair:
            raise RuntimeError("Missing registered local resource case: "+j["id"])
        r,h=pair
        if any(base[0][k]!=r[k] for k in ("frames","input_sha256","reference_sha256","view_permutations","cap_bytes","raster_shape")):
            raise ValueError("Mismatched scene, schedule or scaling")
        rows.append(dict(arm=j["arm"],id=j["id"],receipt_sha256=h,resources=trim(r),
                         peak_allocated_percent_saved=100*(1-r["supplied_peak_allocated"]/base[0]["supplied_peak_allocated"]),
                         raw_elapsed_ratio=r["supplied_scene_seconds"]/base[0]["supplied_scene_seconds"],
                         retry_free_pair=(r["allocation_retries"]==0 and base[0]["allocation_retries"]==0)))
    target=f'resources_{control_job["slug"]}_{args.seed}.json'
    seal(PUBLIC/target,dict(room=args.room,seed=args.seed,registration_sha256=sha(REGISTER),
         control_registration_sha256=sha(screen.LEDGER),control_receipt_sha256=base[1],control=trim(base[0]),
         candidates=rows, rental_compute_usd=0,scope="Single paired seed and exposed window. Geometry requires independent CPU surface scores."))
    print(target)


if __name__=="__main__":
    main()
