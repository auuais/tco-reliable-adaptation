"""Compare cold deployment time and reserved GPU memory in the registered supplied-camera runs."""
import argparse
from collections import Counter
import json
import subprocess

from lock_tco_frontier_confirmation import git_snapshot
from report_tco_fixed_camera_cache import add, comparison, room_key
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_completion import SOURCES, first, need
from run_tco_two_track_a_local import committed


FIELDS = ("cold_seconds","scene_seconds","peak_allocated_bytes","peak_reserved_bytes")


def snapshot(path, prior):
    relative = path.relative_to(ROOT).as_posix()
    if prior:
        snap = git_snapshot(relative,prior["sha256"],prior["commit"])
        need(snap == prior,"Changed pinned score snapshot")
    else:
        committed(path)
        snap = git_snapshot(relative,sha(path))
    return json.loads(subprocess.check_output(["git","cat-file","blob",snap["blob"]],cwd=ROOT)), snap


def sources(stage, dest):
    prior = read(dest)["sources"] if dest.exists() else {}
    if stage in ("fresh", "fresh-completion"):
        if stage == "fresh-completion":
            from tco_frontier_completion_fresh import ROSTER, ROWS, SEAL as prediction_seal, locked
        else:
            from lock_tco_frontier_confirmation import ROSTER, locked
            from run_tco_frontier_confirmation import ROWS, GLOBAL_SEAL as prediction_seal
        reg = locked()
        committed(ROWS,prediction_seal,ROWS.parent/"fresh_verdict.json")
        stored, origin = snapshot(ROWS,prior.get("fresh"))
        need(stored["predictions_sha256"] == sha(prediction_seal) and stored["roster_sha256"] == sha(ROSTER),
             "Fresh resource measurements detached from global prediction seal")
        candidate = reg["selected"].split("/")[0]
        return stored["rows"], reg["jobs"], [(candidate,"Full10")], {"fresh":origin}
    pairs = [("PackedStorage10","PackedDirect10")] if stage == "incremental" else [
        ("PackedStorage10","Full10"), ("PackedDirect10","Full10")]
    rows, jobs, origins = [], [], {}
    for arm in sorted({m for pair in pairs for m in pair}):
        ledger, _, public, _ = SOURCES[arm]
        payload, origins[arm] = snapshot(public/"gpu_rows.json",prior.get(arm))
        need(payload["registration_sha256"] == sha(ledger),"Changed exposed scoring registration")
        rows.extend(r for r in payload["rows"] if r["arm"] == arm)
        jobs.extend(j for j in read(ledger)["jobs"] if j["arm"] == arm and j["steps"] == 10 and j["phase"] == "clean")
    return rows,jobs,pairs,origins


def compare(rows, jobs, left, right):
    idx, states, planned = {}, {}, {}
    for j in jobs:
        if j["arm"] in (left,right):
            planned[j["id"]] = j
    for r in rows:
        if r["id"] not in planned:
            continue
        j = planned[r["id"]]
        need(all(r[k] == j[k] for k in ("arm","room","seed","input_sha256","reference_sha256","frames","steps")),
             "Wrong method or registered scene")
        need(r["status"] != "pending" and states.setdefault(r["id"],r["status"]) == r["status"],"Incomplete terminal release")
        if r["status"] == "completed" and r["readout"] == "supplied":
            need(r["cold_seconds"] >= r["scene_seconds"] > 0 and r["peak_reserved_bytes"] >= r["peak_allocated_bytes"] > 0
                 and r["completed_adam_updates"] == 10, "Warm/cold or reserved/live resource measurements inconsistent")
            add(idx,r,"supplied")
    need(set(states) == set(planned),"Missing original or fresh terminal row")
    endpoints = [a+"/supplied" for a in (left,right)]
    slots = sorted({(room_key(j),j["seed"]) for j in planned.values()})
    groups = {}
    for dataset in ["all",*sorted({j["dataset"] for j in planned.values()})]:
        subgroup = [(s,n) for s,n in slots if dataset == "all" or s.split("/")[0] == dataset]
        observed, retry_free, missing = {}, {}, []
        for s, n in subgroup:
            a,b = [idx.get((s,e,n)) for e in endpoints]
            if a is None or b is None:
                missing.append(dict(site=s,seed=n,candidate_completed=a is not None,standard_completed=b is not None))
                continue
            need(a["view_permutations"] == b["view_permutations"] and a["emitted_points"] == b["emitted_points"],
                 "Unmatched resource comparison")
            observed.setdefault(s,[]).append(n)
            if all(r["allocation_retries"]==0 and r["oom_count"]==0 and len(r["attempts"])==1 for r in (a,b)):
                retry_free.setdefault(s,[]).append(n)
        groups[dataset] = dict(registered_pairs=len(subgroup),missing_pairs=missing,
            matched_pairs=sum(map(len,observed.values())),retry_free_pairs=sum(map(len,retry_free.values())),
            available=comparison(idx,observed,*endpoints,FIELDS),retry_free=comparison(idx,retry_free,*endpoints,FIELDS))
    return dict(groups=groups,terminal_status_counts=dict(Counter(states.values())))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("incremental","original","fresh","fresh-completion"))
    stage=parser.parse_args().stage
    dest = first.PUBLIC / ("cold_resources_"+stage+".json")
    rows, jobs, pairs, origins = sources(stage,dest)
    data = {a+" versus "+b:compare(rows,jobs,a,b) for a,b in pairs}
    seal(dest,dict(stage=stage,sources=origins,comparisons=data,rental_compute_usd=0,
         definition="Cold time starts just before checkpoint loading in the process and ends when the supplied-camera cloud is available on CPU. Scene time starts from the CPU-resident model. Container startup, prior renderer warm-up, file export and reference scoring are excluded. Reserved memory measures allocations held by the CUDA caching allocator, including its unused portions; peak live measures bytes allocated to live tensors. Missing endpoints retain their original counts. Comparisons are conditional on both methods delivering; retry-free further requires successful first attempts and zero retries or OOMs in both. Fresh reporting runs only after the separately committed primary verdict. The pooled fresh summary, if present, is descriptive. Each dataset keeps its separate confirmation criterion."))
    for name,v in data.items():
        print(name,[(k,r["matched_pairs"], r["available"]["metrics"].get("cold_seconds",{}).get("ratio")) for k,r in v["groups"].items()])
