"""Compare registered depth checkpoint controls with supported storage under matched projection precision."""
from report_tco_fixed_camera_cache import add,comparison,room_key
from tco_frontier_depth_checkpoint_stage import ARMS,PUBLIC,REGISTER,first,read,seal,sha,storage,verify
import tco_frontier_projection_stage as projection


def report():
    reg=verify()
    gatepath=storage.PUBLIC/"pilot_decision.json"
    gate=read(gatepath)
    if gate["registration_sha256"]!=sha(storage.REGISTER):
        raise ValueError("Wrong storage pilot decision")
    if not any(gate["methods"][m]["advance"] for m in ARMS.values()):
        seal(PUBLIC/"pilot_comparisons.json",dict(registration_sha256=sha(REGISTER),gate_sha256=sha(gatepath),scores={},
             arms={a:dict(triggered=False,comparisons={}) for a in ARMS},rental_compute_usd=0))
        return
    index={}
    files={}
    supports={room_key(j):[17] for j in reg["jobs"]}
    for arms,ledger,evidence in ((["Full10"],first.LEDGER,first.PUBLIC/"stage1_gpu/gpu_rows.json"),
            (["PackedDirect10"],projection.REGISTER,projection.PUBLIC/"gpu_rows.json"),
            (ARMS.values(),storage.REGISTER,storage.PUBLIC/"gpu_rows.json"),(ARMS,REGISTER,PUBLIC/"gpu_rows.json")):
        rows=read(evidence)
        if rows["registration_sha256"]!=sha(ledger):
            raise ValueError("Mismatched checkpoint comparison inputs")
        jobs={j["id"]:j for j in read(ledger)["jobs"]}
        for r in rows["rows"]:
            if r["arm"] not in arms or r["status"]!="completed" or r["readout"] not in ("native","supplied"):
                continue
            j=jobs[r["id"]]
            if any(j[k]!=r[k] for k in ("arm","room","seed","steps","input_sha256","reference_sha256","frames")):
                raise ValueError("Source job and score row disagree")
            add(index,r,r["readout"])
        files[evidence.relative_to(first.ROOT).as_posix()]=sha(evidence)
    arms={}
    for arm,method in ARMS.items():
        used=gate["methods"][method]["advance"]
        results={}
        if used:
            vanilla="PackedDirect10" if arm.startswith("Packed") else "Full10"
            for endpoint in ("supplied","native"):
                for left,right in ((method,arm),(arm,vanilla)):
                    for room in supports:
                        a=index.get((room,left+"/"+endpoint,17))
                        b=index.get((room,right+"/"+endpoint,17))
                        if a and b and a["view_permutations"]!=b["view_permutations"]:
                            raise ValueError("Renderer permutations differ")
                    c=comparison(index,supports,left+"/"+endpoint,right+"/"+endpoint,
                                 ("accuracy_mm","completeness_mm","scene_seconds","cold_seconds","peak_allocated_bytes","peak_reserved_bytes"))
                    if not c["complete_coverage"]:
                        raise ValueError("Paired comparator coverage is incomplete: "+arm)
                    results[f"{left}/{right}/{endpoint}"]=c
        arms[arm]=dict(triggered=used,comparisons=results)
    record=dict(registration_sha256=sha(REGISTER),gate_sha256=sha(gatepath),scores=files,arms=arms,rental_compute_usd=0)
    seal(PUBLIC/"pilot_comparisons.json",record)


if __name__=="__main__":
    report()
