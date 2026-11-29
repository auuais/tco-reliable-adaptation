"""Measure two baseline-length scale estimators on the signed archive, with a five-room expansion decision."""
import argparse
from statistics import mean,median
import numpy as np
from tco_final_ln_protocol import ROOT, read, seal, sha
from run_tco_frontier_components import ARCHIVE, PUBLIC, ERRORS, container
from tco_frontier_camera_gauge import solve, verify_math


BASE=ROOT/"results/tco_fixed_camera_cache10_v1"
DESIGN=ROOT/"manifests/tco_frontier_camera_gauge_v1.json"
PRIVATE=ROOT/"reports/tco_frontier_v1/camera_gauge"
PILOT=("office/seq-02","chess/seq-03","fire/seq-03","courtyard","electro")
RESULTS=PUBLIC/"camera_gauge"


def inventory():
    all_rows=read(BASE/"archive_inventory.json")
    old={r["id"]:r for r in read(BASE/"archive_rows.json")["rows"]}
    rooms={(p["dataset"],p["room"]):p for p in all_rows["rooms"]}
    jobs=[]
    for r in all_rows["rows"]:
        if not (r["registry"].startswith("historical") and r["arm"] in ("Full10","Cache10")
                and r["status"]=="completed" and r["steps"]==10):
            continue
        p=rooms[r["dataset"],r["room"]]
        jobs.append(dict(group=r["prediction_group"],slot=r["id"],arm=r["arm"],seed=r["seed"],
                         check_endpoint=r["seed"] in (7,42),source=dict(file_sha256=r["source_file_sha256"],
                         array_sha256=r["source_array_sha256"]),**{k:p[k] for k in ("dataset","room","slug",
                         "input_sha256","reference_sha256","model_file_sha256","reference_file_sha256","valid_points")}))
    if len(jobs)!=90 or len(set(j["group"] for j in jobs))!=90 or any(
            sum((j["dataset"],j["room"])==key for j in jobs)!=6 for key in rooms):
        raise ValueError("Need 90 distinct signed historical controls")
    return jobs,old


def parameters(jobs,old):
    rows=[]
    for j in jobs:
        model=ARCHIVE/"packets/model"/(j["slug"]+".npz")
        source=ARCHIVE/"sources"/(j["source"]["file_sha256"]+".npz")
        if sha(source)!=j["source"]["file_sha256"] or sha(model)!=j["model_file_sha256"]:
            raise ValueError("Gauge input digest changed")
        with np.load(model,allow_pickle=False) as z,np.load(source,allow_pickle=False) as saved:
            stats=solve(saved["extrinsics"][0],z["extrs"])
        scale=old[j["slot"]]["scale_fit"]["scale"]
        if not np.isclose(scale,stats["median"],rtol=1e-5):
            raise ValueError("Incorrect original gauge")
        rows.append(dict(**{k:j[k] for k in ("slot","dataset","room","seed","arm","group")},stats=stats,original=scale))
    seal(RESULTS/"camera_parameters.json",dict(rows=rows,protocol_sha256=sha(DESIGN),rental_usd=0))
    for p in ("l1","l2"):
        changes=[abs(r["stats"][p]/r["original"]-1) for r in rows]
        print(p,"median abs change",round(100*median(changes),3),"max",round(100*max(changes),3))


def summarize(jobs,old,publish):
    areas={}
    rows=[]
    for j in jobs:
        out=PRIVATE/"scores"/(j["group"]+".json")
        if not out.is_file():
            continue
        obs=read(out)
        proof=PRIVATE/"points"/j["group"]/"prediction.json"
        if obs["prediction_receipt_sha256"]!=sha(proof):
            raise ValueError("Readout receipt changed")
        anchor=old[j["slot"]]["scores"]["supplied"]
        if j["check_endpoint"]:
            repeated=obs["scores"]["supplied_check"]
            if not (repeated["point_sha256"]==anchor["point_sha256"] and
                    all(abs(repeated[k]-anchor[k])<=1e-4 for k in ERRORS)):
                raise ValueError("Baseline replay mismatch")
        scores={"ordinary":anchor,**{p:obs["scores"][p] for p in ("l1","l2")}}
        if any((v["valid_points"],v["emitted_points"])!=(anchor["valid_points"],anchor["emitted_points"])
               for v in scores.values()):
            raise ValueError("Gauge changed support")
        rows.append(dict(slot=j["slot"],group=j["group"],source=j["source"],dataset=j["dataset"],room=j["room"],
                         arm=j["arm"],seed=j["seed"],check_endpoint=j["check_endpoint"],score_sha256=sha(out),
                         scores={p:{k:v[k] for k in (*ERRORS,"valid_points","emitted_points","point_sha256")} for p,v in scores.items()}))
    for dataset,room in sorted({(j["dataset"],j["room"]) for j in jobs}):
        rr=[r for r in rows if (r["dataset"],r["room"])==(dataset,room)]
        if len(rr)!=6:
            continue
        table={arm:{p:{k:median(r["scores"][p][k] for r in rr if r["arm"]==arm) for k in ERRORS}
                    for p in ("l1","l2","ordinary")} for arm in ("Full10","Cache10")}
        ratios={}
        for name,a,x,b,y in (("cached_l1_vs_own","Cache10","l1","Cache10","ordinary"),
                ("full_l1_vs_own","Full10","l1","Full10","ordinary"),("matched_l1","Cache10","l1","Full10","l1"),
                ("cached_l1_vs_standard","Cache10","l1","Full10","ordinary"),
                ("matched_l2","Cache10","l2","Full10","l2")):
            ratios[name]={k:table[a][x][k]/table[b][y][k] for k in ERRORS}
        areas[room]=dict(dataset=dataset,room=room,absolute_mm=table,ratios=ratios)
        if publish:
            seal(RESULTS/(dataset+"__"+room.replace("/","__")+".json"),dict(protocol_sha256=sha(DESIGN),
                 results=areas[room],rows=rr,rental_usd=0))
    decision=None
    if all(key in areas for key in PILOT):
        summary={name:{k:mean(areas[room]["ratios"][name][k] for room in PILOT) for k in ERRORS}
                 for name in areas[PILOT[0]]["ratios"]}
        decision=dict(mean_ratios=summary,expand=all(v<1 for v in summary["cached_l1_vs_own"].values())
                      and all(v<=1.05 for v in summary["matched_l1"].values()))
        if publish:
            seal(RESULTS/"pilot_decision.json",dict(protocol_sha256=sha(DESIGN),rooms=list(PILOT),**decision))
    print("Scored",len(rows),"of",len(jobs),"predictions;",len(areas),"complete rooms; expand:",decision)
    return decision


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("parameters","run","status","verify"))
    args=p.parse_args()
    verify_math()
    jobs,old=inventory()
    if args.stage=="parameters":
        parameters(jobs,old)
    elif args.stage=="run":
        def run_room(room):
            entrants=[j for j in jobs if j["room"]==room]
            for stage in ("generate","score"):
                container(stage,entrants[0]["slug"],entrants,private=PRIVATE,policy=DESIGN,study_label="gauge",
                          script="tco_frontier_camera_gauge.py")
            summarize(entrants,old,True)

        for room in PILOT:
            run_room(room)
        decision=summarize(jobs,old,True)
        if decision["expand"]:
            for room in sorted({j["room"] for j in jobs}-set(PILOT)):
                run_room(room)
        summarize(jobs,old,True)
    else:
        summarize(jobs,old,args.stage=="verify")
