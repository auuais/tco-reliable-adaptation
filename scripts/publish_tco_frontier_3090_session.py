"""Import, score and publish a completed rental collection in its original evidence namespaces."""
import argparse
from pathlib import Path
import re
import subprocess

from continue_tco_frontier_forty_transfer import publish,run_script
import score_tco_frontier_3090_office as office
import score_tco_frontier_3090_timeout as extra
from tco_final_ln_protocol import ROOT,read,seal,sha


OFFICE_SCRIPT="score_tco_frontier_3090_office.py"
EXTENDED_SCRIPT="score_tco_frontier_3090_timeout.py"


def routes(session,tag):
    ids=session["requested_case_ids"]
    observed=[r["case"] for r in session["collected"]]
    if not ids or len(set(ids))!=len(ids) or len(set(observed))!=len(observed) or not set(observed)<=set(ids):
        raise ValueError("Missing, duplicate or unregistered case in collector session receipt")
    office_ids=[i for i in ids if i in office.IDS]
    remaining=[i for i in ids if i not in office.IDS]
    selected=[]
    if office_ids:
        if set(office_ids)!=set(office.IDS):
            raise ValueError("Office 10-update model transport requires both registered seeds")
        selected.append((OFFICE_SCRIPT,office.PUBLIC/tag,office_ids))
    if remaining:
        selected.append((EXTENDED_SCRIPT,extra.PUBLIC/tag,remaining))
    return selected


def check_return(receipt,script,ids,state,session_sha):
    if receipt["session_sha256"]!=session_sha:
        raise ValueError("This return seal describes another collection")
    if script==OFFICE_SCRIPT:
        statuses=[(r["id"],r["status"]) for r in receipt["cases"]]
    else:
        statuses=[(r["job"]["id"],r["remote"]["status"]) for r in receipt["cases"]]
    expected={i:state.get(i,"no_collected_terminal") for i in ids}
    if len(statuses)!=len(ids) or dict(statuses)!=expected:
        raise ValueError("Imported receipt or case statuses disagree with collector")
    return expected


def check_surface(surface,script,seal_sha,statuses):
    key="returned_sha256" if script==OFFICE_SCRIPT else "return_seal_sha256"
    rows=surface["rows"]
    if surface[key]!=seal_sha or len(rows)!=len(statuses) or {r["id"]:r["status"] for r in rows}!=statuses:
        raise ValueError("Wrong score, stale return seal, or a missing or duplicate score row")
    required={"native","supplied"} if script==OFFICE_SCRIPT else {"native","starting","final"}
    for r in rows:
        if set(r["readouts"])!=(required if r["status"]=="completed" else set()):
            raise ValueError("Incomplete geometry for a delivered endpoint or unexpected score for a missing endpoint")


def main(tag):
    if not re.fullmatch(r"[0-9a-f]{32}",tag):
        raise ValueError("Expected the precise collector session tag")
    session_file=office.PRIVATE/"sessions"/tag/"session.json"
    if not session_file.is_file():
        raise SystemExit("The collector has not yet sealed session.json. No imports, scoring or publication started.")
    session=read(session_file)
    session_sha=sha(session_file)
    spectra=routes(session,tag)
    state={r["case"]:r["terminal"]["status"] for r in session["collected"]}
    # Both importers must finish and validate before either namespace is scored.
    returned=[]
    expected={}
    for script,dest,ids in spectra:
        run_script(script,"import","--session",tag)
        path=dest/"returned.json"
        expected[script]=check_return(read(path),script,ids,state,session_sha)
        returned.append(path)
    publish(returned,"Bind the collected RTX 3090 timeout cases to their original protocols")

    index={}
    score_files=[]
    for script,dest,ids in spectra:
        surface_file=dest/"surface.json"
        if not surface_file.is_file():
            run_script(script,"score","--session",tag)
        surface=read(surface_file)
        seal_sha=sha(dest/"returned.json")
        check_surface(surface,script,seal_sha,expected[script])
        score_files.append(surface_file)
        for row in surface["rows"]:
            index[row["id"]]=dict(status=row["status"],room=row["room"],seed=row["seed"],arm=row["arm"],
                                  readouts_mm={end:{k:v[k] for k in office.ERRORS} for end,v in row["readouts"].items()},
                                  surface_file=surface_file.relative_to(ROOT).as_posix(),surface_sha256=sha(surface_file),
                                  returned_sha256=seal_sha)
    publish(score_files,"Publish the locally evaluated RTX 3090 Office and timeout surfaces")

    comparisons=[]
    for script,dest,ids in spectra:
        if script==OFFICE_SCRIPT:
            run_script(script,"compare","--session",tag)
            comparisons.extend(sorted(dest.glob("comparison_*.json")))
        elif extra.FIRE in ids:
            run_script(script,"compare-fire","--session",tag)
            comparisons.extend(sorted(dest.glob("fire_3080_*.json")))
    # Do not claim a provider billing total or the stopped state from the SSH collector.
    listed=[dict(id=i,**index[i]) for i in session["requested_case_ids"]]
    report=office.PUBLIC/"session_reports"/(tag+".json")
    seal(report,dict(collector_session_sha256=session_sha,model_only_archive_sha256=session["transfer_sha256"],
        cases=listed,scope="Recovery results from one RTX 3090 rental. Original 3080 timeouts retain their status. "
        "The Office ten-update supplied-camera endpoint and the forty-update final endpoint both use the final calibrated scale."))
    publish([*comparisons,report],"Publish the RTX 3090 recovery session index and eligible local comparisons")
    subprocess.run(["git","push","origin","main"],cwd=ROOT,check=True)
    print("Published signed cross-namespace results in",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session",required=True)
    main(p.parse_args().session)
