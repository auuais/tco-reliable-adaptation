"""Test whether disagreement about camera baselines predicts the need for full TCO adaptation."""
import argparse
from itertools import combinations, product
from math import log
from statistics import mean, median

import numpy as np

from run_tco_frontier_components import ARCHIVE, ERRORS, PUBLIC
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_components import camera_centres


DESIGN = ROOT/"manifests/tco_frontier_rig_routing_v1.json"
BASE = ROOT/"results/tco_fixed_camera_cache10_v1"
RELEASE = PUBLIC/"rig_routing"


def choice(own, supplied):
    i, j = np.triu_indices(5,1)
    def lengths(poses):
        c = camera_centres(poses.astype(float))
        return np.linalg.norm(c[i]-c[j],axis=1)
    b, d = lengths(own), lengths(supplied)
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite supplied motion")
    valid = (d > .02*d.max()) & (b > 1e-6) & np.isfinite(b)
    spread = None
    if valid.sum() >= 5:
        ratios = np.log(d[valid]/b[valid])
        spread = float(np.quantile(np.abs(ratios-np.median(ratios)), .75))
    return dict(arm="Full10" if spread is None or spread>log(1.25) else "Cache10",
                spread=spread, pairs=int(valid.sum()))


def check_math():
    poses = np.tile(np.eye(4),(5,1,1))
    poses[:,:3,3] = [[0,0,0],[1,0,0],[0,3,0],[-2,1,0],[0,1,4]]
    other = poses.copy()
    other[:,:3,3] = 2*other[:,:3,3]+[.3,-2,.1]
    assert choice(poses,other)["arm"]=="Cache10"
    other[:,:3,3] = [[0,0,0],[1,0,0],[0,.02,0],[-30,1,0],[0,.01,15]]
    assert choice(poses,other)["arm"]=="Full10"
    other[:, :3, 3] = 0
    assert choice(poses,other)["pairs"]==0 and choice(poses,other)["arm"]=="Full10"


def inputs():
    inv = read(BASE/"archive_inventory.json")
    rows = []
    for room in inv["rooms"]:
        rr = [r for r in inv["rows"] if r["registry"].startswith("historical") and r["arm"]=="ZERO"
              and (r["dataset"],r["room"])==(room["dataset"],room["room"])]
        if len(rr)!=3 or any(r["steps"]!=0 or r["status"]!="completed" for r in rr):
            raise ValueError("Missing frozen model")
        packet = ARCHIVE/"packets/model"/(room["slug"]+".npz")
        if sha(packet)!=room["model_file_sha256"]:
            raise ValueError("Incorrect supplied calibration")
        with np.load(packet, allow_pickle=False) as data:
            supplied = data["extrs"]
        estimates=[]
        file_hashes=set()
        for r in rr:
            file_hashes.add(r["source_file_sha256"])
        for digest in sorted(file_hashes):
            file = ARCHIVE/"sources"/(digest+".npz")
            if sha(file)!=digest:
                raise ValueError("Unverified unadapted output")
            with np.load(file,allow_pickle=False) as z:
                estimates.append(z["extrinsics"][0])
        if any(not np.array_equal(own,estimates[0]) for own in estimates):
            raise ValueError("Frozen camera rig differs among listed seeds")
        rows.append(dict(dataset=room["dataset"],room=room["room"],input_sha256=room["input_sha256"],
                         model_file_sha256=room["model_file_sha256"],zero_file_hashes=sorted(file_hashes),
                         seeds=sorted(r["seed"] for r in rr),**choice(estimates[0],supplied)))
    if len(rows)!=15 or len({(r["dataset"],r["room"]) for r in rows})!=15:
        raise ValueError("Incorrect distinct exposed sites")
    seal(RELEASE/"choices.json",dict(rows=rows,registration_sha256=sha(DESIGN),input_inventory_sha256=sha(BASE/"archive_inventory.json"),
         dollar_spend=0))
    print("Cached rooms",sum(r["arm"]=="Cache10" for r in rows),"/",len(rows),flush=True)


def replay():
    choices=read(RELEASE/"choices.json")
    if choices["registration_sha256"]!=sha(DESIGN):
        raise ValueError("Input thresholds changed")
    originals=read(BASE/"archive_rows.json")["rows"]
    items=[]
    for room in choices["rows"]:
        mm={}
        for arm in ("Cache10","Full10"):
            matches=[r for r in originals if r["registry"].startswith("historical") and r["arm"]==arm
                     and (r["dataset"],r["room"])==(room["dataset"],room["room"])]
            if (len(matches)!=3 or sorted(r["seed"] for r in matches)!=room["seeds"] or
                    any(r["input_sha256"]!=room["input_sha256"] or r["steps"]!=10 or r["status"]!="completed" for r in matches)):
                raise ValueError("Unmatched adapted output")
            mm[arm]={e:median(r["scores"]["supplied"][e] for r in matches) for e in ERRORS}
        items.append(dict(dataset=room["dataset"],room=room["room"],arm=room["arm"],mm=mm,
                          prospective_ratio={e:mm[room["arm"]][e]/mm["Full10"][e] for e in ERRORS},
                          cache_ratio={e:mm["Cache10"][e]/mm["Full10"][e] for e in ERRORS}))
    def summary(rows, cache_indices):
        cached=set(cache_indices)
        return {e:mean(r["cache_ratio"][e] if i in cached else 1. for i,r in enumerate(rows)) for e in ERRORS}
    groups={}
    for label in ("all","7scenes","eth3d"):
        subset=[r for r in items if label=="all" or r["dataset"]==label]
        chosen=[i for i,r in enumerate(subset) if r["arm"]=="Cache10"]
        groups[label]=dict(count=len(subset),cached=len(chosen),routed=summary(subset,chosen),
             always_cached=summary(subset,range(len(subset))),
             mean_mm={arm:{e:mean(r["mm"][r["arm"] if arm=="routed" else arm][e] for r in subset) for e in ERRORS}
                      for arm in ("Full10","Cache10","routed")})
    alternatives=[]
    for dataset in ("7scenes","eth3d"):
        eligible=[i for i,r in enumerate(items) if r["dataset"]==dataset]
        alternatives.append(list(combinations(eligible,groups[dataset]["cached"])))
    observed=max(groups["all"]["routed"].values())
    risks=[max(summary(items,(*a,*b)).values()) for a,b in product(*alternatives)]
    lower=sum(r<=observed+1e-12 for r in risks)
    g=groups["all"]
    advance=(all(g["routed"][e]<=min(1.05,g["always_cached"][e]) for e in ERRORS) and 2<=g["cached"]<=g["count"]-2
             and any(0<groups[k]["cached"]<groups[k]["count"] for k in ("7scenes","eth3d")))
    seal(RELEASE/"archive_decision.json",dict(choices_sha256=sha(RELEASE/"choices.json"),source_sha256=sha(BASE/"archive_rows.json"),
         registration_sha256=sha(DESIGN),rooms=items,groups=groups,advance=advance,lower_or_equal_risk=lower,
         exact_combinations=len(risks),lower_tail_fraction=lower/len(risks),rental_usd=0,
         caveat="Full-route cases reuse the original outcome; fresh geometry, runtime and peak of any deployable router are untested."))
    print("Routed",g["routed"],"always cached",g["always_cached"],"uniform rank",lower,len(risks),"advance",advance)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("test","inputs","replay"))
    args=p.parse_args()
    check_math()
    if args.stage=="inputs":
        inputs()
    elif args.stage=="replay":
        replay()
