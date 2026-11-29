"""Pair full-scope resident weights with identical ordinary ten-step controls."""
import argparse
from pathlib import Path

from report_tco_fixed_camera_cache import ERRORS, RESOURCES, add, comparison, room_key
from tco_final_ln_protocol import read, seal, sha
from tco_frontier_projection_stage import PUBLIC, REGISTER, screen
from tco_frontier_score_snapshot import snapshot


def analyze(control, candidate, batch):
    if (candidate["registration_sha256"]!=sha(REGISTER)
            or control["registration_sha256"]!=sha(screen.LEDGER)):
        raise ValueError("Score and protocol hashes differ")
    index={}
    for registration,evidence in ((screen.LEDGER,control),(REGISTER,candidate)):
        jobs={j["id"]:j for j in read(registration)["jobs"] if j["phase"]!="engineering"}
        if {r["id"] for r in evidence["rows"]}!=set(jobs):
            raise ValueError("Case coverage differs from the registered ledger")
        for r in evidence["rows"]:
            j=jobs[r["id"]]
            if any(r[k]!=j[k] for k in ("seed","arm","room","dataset","frames","input_sha256","reference_sha256","steps")):
                raise ValueError("Paired case identity changed")
            if r["status"]=="completed" and r["readout"] in ("native","supplied"):
                add(index,r,r["readout"])
    seeds=[17] if batch=="pilot" else list(screen.SEEDS)
    rooms={room_key(j):seeds for j in read(screen.LEDGER)["jobs"]}
    primary = None
    by_arm={}
    for arm in ("Packed10","PackedDirect10"):
        subset = {r:s for r,s in rooms.items() if arm=="PackedDirect10" or
                  (r in ("eth3d/courtyard","7scenes/office/seq-02") and batch=="pilot")}
        if not subset:
            continue
        for r in subset:
            for seed in seeds:
                c = index.get((r,arm+"/supplied",seed))
                f = index.get((r,"Full10/supplied",seed))
                if c and f and c["view_permutations"]!=f["view_permutations"]:
                    raise ValueError("Independent model runs used different source view order")
        group={}
        for endpoint in ("native","supplied"):
            group[endpoint]=comparison(index, subset, arm+"/"+endpoint, "Full10/"+endpoint,
                                       metrics=ERRORS+RESOURCES)
        by_arm[arm]=group
        if arm=="PackedDirect10":
            primary=group["supplied"]
    gates={k:primary["complete_coverage"] and primary["metrics"][k]["ratio"]<=1.05 for k in ERRORS}
    gates.update({k:primary["complete_coverage"] and primary["metrics"][k]["ratio"]<1
                  for k in ("scene_seconds","peak_allocated_bytes")})
    return dict(batch=batch,completed_rooms=primary["complete"],required_rooms=len(rooms),metrics=gates,
                advance=all(gates.values()),by_method=by_arm,rental_compute_usd=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch",choices=("pilot","replication"))
    parser.add_argument("--snapshot",help="Save an immutable intermediate report under this filename.")
    args=parser.parse_args()
    control=screen.PUBLIC/"stage1_gpu/gpu_rows.json"
    candidate=PUBLIC/"gpu_rows.json"
    if args.snapshot:
        if Path(args.snapshot).name!=args.snapshot or not args.snapshot.endswith(".json"):
            parser.error("--snapshot must be a JSON basename")
    target=PUBLIC/(args.snapshot or (args.batch+"_decision.json"))
    prior=read(target) if target.exists() else {}
    c,ch=snapshot(control,prior.get('control_rows_sha256'))
    p,ph=snapshot(candidate,prior.get('candidate_rows_sha256'))
    result=analyze(c,p,args.batch)
    result.update(control_rows_sha256=ch,candidate_rows_sha256=ph,registration_sha256=sha(REGISTER))
    if args.snapshot or result["completed_rooms"]==result["required_rooms"]:
        seal(target,result)
    for r,v in result["by_method"]["PackedDirect10"]["supplied"]["per_room"].items():
        print(r, {k:round(v[k]["ratio"],5) for k in ERRORS+RESOURCES})
    print(result["completed_rooms"],"complete rooms; gates",result["metrics"])


if __name__=="__main__":
    main()
