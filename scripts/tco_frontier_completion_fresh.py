"""Alternate uniform 3600-second fresh confirmation isolated from the original fixed-cutoff experiment."""
import argparse
from contextlib import ExitStack,contextmanager
from pathlib import Path
from unittest.mock import patch

import lock_tco_frontier_confirmation as original
import report_tco_frontier_confirmation as reporting
import run_tco_frontier_confirmation as runner
from report_tco_fixed_camera_cache import add
from report_tco_frontier_completion import METRICS,REPORT,report as completion_report
from tco_frontier_completion import (ARMS,FRESH_PROTOCOL,POLICY,PRIVATE as COMPLETION_PRIVATE,REGISTER,ROSTER as TRIPLETS,
                                     ROOT,SOURCES,committed,first,locked as completion_locked,need,read,seal,sha)


STUDY="tco_frontier_completion_fresh_v1"
PRIVATE=COMPLETION_PRIVATE.parent/"completion_fresh"
PUBLIC=first.PUBLIC/"completion_fresh"
ROSTER=ROOT/"manifests/tco_frontier_completion_fresh_jobs_v1.json"
NOMINEE=PUBLIC/"nominee.json"
SEAL=PUBLIC/"sealed_model_predictions.json"
ROWS=PUBLIC/"fresh_rows.json"
WORKERS={**original.WORKERS,"Full10":first.WORKER.relative_to(ROOT).as_posix()}


def untouched(folder):
    return not any((folder/"cases").glob("*/attempt*")) and not (folder/"scores").exists()


def rank_secondary(summary):
    need(summary["triggered_blocks"]>0 and len(summary["cells"])==15 and summary["complete_secondary"],
         "A completed triplet policy with fifteen full blocks is required")
    need(any(c["original"]["Full10"]["terminal"]!="completed" for c in summary["cells"]),
         "Uniform longer-deadline confirmation needs a missing original Full10 surface")
    methods=summary["tables"]["composite"]["comparisons"]
    need(set(methods)==set(ARMS[1:]),"Changed eligible method family")
    accepted={}
    for arm,v in methods.items():
        same=v["supplied/supplied"]
        native=v["supplied/native"]
        good=(same["complete_coverage"] and native["complete_coverage"] and
              all(t["metrics"][m]["ratio"]<=1.05 for t in (same,native) for m in METRICS[:2]) and
              all(same["metrics"][m]["ratio"]<1 for m in METRICS[2:]))
        need(good==v["qualifies_point_limits"],"Secondary candidate gate differs on replay")
        if good:
            accepted[arm+"/supplied"]=[same["metrics"][m]["ratio"] for m in METRICS]
    return original.rank(accepted)


def candidate():
    need(not original.NOMINEE.exists() and not original.ROSTER.exists() and not runner.GLOBAL_SEAL.exists()
         and untouched(original.PRIVATE),"The original fresh route already reserved or used these sites")
    committed(REPORT,TRIPLETS,FRESH_PROTOCOL)
    reg=completion_locked()
    data=read(REPORT)
    need(completion_report(reg)==data,"Longer matched exposed analysis no longer replays")
    front,selected=rank_secondary(data)
    if not selected:
        return dict(selected=None,pareto=front)
    index={}
    for b in data["cells"]:
        cell=b["supplemental"] if b["composite_source"]=="longer_triplet" else b["original"]
        for v in cell.values():
            for endpoint,row in v["readouts"].items():
                add(index,row,endpoint)
    return dict(selected=selected,pareto=front,completion_analysis_sha256=sha(REPORT),
                time_control=original.timing(index,selected,read(original.ARCHIVE)))


def pins():
    vals=original.pins()
    supplemental=read(TRIPLETS)
    for path,h in supplemental["pins"].items():
        need(path not in vals or vals[path]==h,"Conflicting live fresh-worker pins")
        vals[path]=h
    for f in (Path(__file__),POLICY,REGISTER,TRIPLETS,FRESH_PROTOCOL,REPORT,
              ROOT/"scripts/report_tco_frontier_completion.py",ROOT/"scripts/tco_frontier_completion.py"):
        vals[f.relative_to(ROOT).as_posix()]=sha(f)
    return vals


def make_jobs(rooms,selection):
    jobs=original.make_jobs(rooms,selection["selected"],selection["time_control"]["selected_steps"])
    return [dict(j,id="long_"+j["id"]) for j in jobs]


def nominate():
    if NOMINEE.exists() and ROSTER.exists():
        plan=locked()
        print("Existing longer confirmation nominee",plan["selected"])
        return
    need(untouched(PRIVATE) and not SEAL.exists() and not ROWS.exists(),"Longer fresh outcomes already exposed")
    selection=candidate()
    need(selection["selected"],"No eligible secondary candidate")
    deps=pins()
    committed(*[ROOT/p for p in deps])
    rooms={k:read(v)["rooms"] for k,v in original.COHORTS.items()}
    seal(NOMINEE,dict(study=STUDY,selection=selection,pins=deps,fresh_policy_sha256=sha(FRESH_PROTOCOL),rental_compute_usd=0))
    seal(ROSTER,dict(study=STUDY,nominee_sha256=sha(NOMINEE),selected=selection["selected"],pins=deps,rooms=rooms,
         time_control=selection["time_control"]["selected_steps"],jobs=make_jobs(rooms,selection),seeds=list(original.SEEDS),
         evaluation=dict(watchdog_seconds=3600,max_attempts=1,retry_statuses=[]),runtime=read(TRIPLETS)["runtime"],rental_compute_usd=0))


def locked():
    committed(NOMINEE,ROSTER)
    n,r=read(NOMINEE),read(ROSTER)
    need(not original.NOMINEE.exists() and not original.ROSTER.exists() and untouched(original.PRIVATE),"Conflicting original fresh route")
    need(pins()==n["pins"]==r["pins"] and r["nominee_sha256"]==sha(NOMINEE) and n["fresh_policy_sha256"]==sha(FRESH_PROTOCOL) and
         n["selection"]["completion_analysis_sha256"]==sha(REPORT) and n["selection"]["selected"]==r["selected"],"Changed longer confirmation provenance")
    for p,h in r["pins"].items():
        need(sha(ROOT/p)==h,"Changed longer fresh live worker: "+p)
    rooms={k:read(v)["rooms"] for k,v in original.COHORTS.items()}
    need(r["rooms"]==rooms and r["jobs"]==make_jobs(rooms,n["selection"]) and r["runtime"]==read(TRIPLETS)["runtime"] and
         r["evaluation"]==dict(watchdog_seconds=3600,max_attempts=1,retry_statuses=[]),"Changed fresh queue, runtime, or deadline")
    return r


@contextmanager
def workspace():
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(runner,NOMINEE=NOMINEE,ROSTER=ROSTER,PUBLIC=PUBLIC,PRIVATE=PRIVATE,STUDY=STUDY,
                                          WORKERS=WORKERS,GLOBAL_SEAL=SEAL,ROWS=ROWS))
        yield


def publish(reg):
    committed(SEAL,ROWS)
    data=read(ROWS)
    need(data["predictions_sha256"]==sha(SEAL) and data["roster_sha256"]==sha(ROSTER) and data["nominee_sha256"]==sha(NOMINEE),
         "Longer fresh score release detached from its globally sealed predictions")
    result=reporting.analyze(reg,data,read(original.DESIGN)["paired_bootstrap_draws"])
    result.update(study=STUDY,deadline_seconds=3600,allowed_attempts=1,completion_analysis_sha256=sha(REPORT),
                  row_sha256=sha(ROWS),nominee_sha256=sha(NOMINEE),roster_sha256=sha(ROSTER),fresh_policy_sha256=sha(FRESH_PROTOCOL))
    seal(PUBLIC/"fresh_verdict.json",result)
    body=reporting.markdown(result).replace("# Fresh confirmation","# Separate 3600-second fresh confirmation",1)
    text=body+"\nAll fresh methods had one 3,600-second opportunity on the local RTX 3080. The original 1,200-second exposed comparison retains its missing errors. [Occupied wall time by method](attempt_cost.json)\n"
    doc=PUBLIC/"fresh_verdict.md"
    if doc.exists():
        need(doc.read_text(encoding="utf8")==text,"Published fresh long-deadline report differs")
    else:
        doc.write_bytes(text.encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("preview","nominate","verify","run","seal","score","report"))
    p.add_argument("--limit",type=int)
    opt=p.parse_args()
    if opt.action=="preview":
        print(candidate())
    elif opt.action=="nominate":
        nominate()
    else:
        reg=locked()
        with workspace():
            if opt.action=="run":
                runner.run(reg,limit=opt.limit)
            elif opt.action=="seal":
                runner.seal_predictions(reg)
            elif opt.action=="score":
                runner.score(reg)
            elif opt.action=="report":
                publish(reg)
