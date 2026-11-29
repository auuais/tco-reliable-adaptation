"""Bound the five-room error summary when a registered TCO attempt returns no surface."""
import argparse
import json
import math
from statistics import mean, median
import subprocess

from lock_tco_frontier_confirmation import git_snapshot
from tco_frontier_completion import ARMS, REGISTER, ROOT, SOURCES, committed, first, need, read, seal, sha


METRICS = ("accuracy_mm", "completeness_mm")
OUTPUT = first.PUBLIC / "original_missing_error_bounds.json"


def bounded_median(values):
    """Closure of all possible medians of three nonnegative finite errors."""
    need(len(values) == 3, "Exactly three registered seeds required")
    observed = sorted(x for x in values if x is not None)
    need(all(math.isfinite(x) and x > 0 for x in observed), "Invalid observed surface error")
    if len(observed) == 3:
        mid = median(observed)
        return mid, mid
    if len(observed) == 2:
        return observed[0], observed[1]
    return 0., math.inf


def ratio_bounds(candidate, control):
    a, b = candidate
    c, d = control
    return a / d, b / c if c > 0 else math.inf


def serial(bounds):
    return dict(lower=bounds[0], upper=bounds[1] if math.isfinite(bounds[1]) else None)


def load_original():
    committed(REGISTER)
    slots = read(REGISTER)["original_cases"]
    prior = read(OUTPUT)["score_snapshots"] if OUTPUT.exists() else {}
    snapshots, data = {}, {}
    for arm in ARMS:
        ledger, _, public, _ = SOURCES[arm]
        path = public / "gpu_rows.json"
        if arm in prior:
            origin = prior[arm]
            snap = git_snapshot(path.relative_to(ROOT).as_posix(), origin["sha256"], origin["commit"])
            need(snap == origin, "Archived source release changed")
        else:
            committed(path)
            snap = git_snapshot(path.relative_to(ROOT).as_posix(), sha(path))
        release = json.loads(subprocess.check_output(["git","cat-file","blob",snap["blob"]], cwd=ROOT))
        need(release["registration_sha256"] == sha(ledger), "Wrong original method registry")
        snapshots[arm] = snap
        for block in slots:
            job = block["jobs"][arm]
            rows = [r for r in release["rows"] if r["id"] == job["id"]]
            status = {r["status"] for r in rows}
            need(len(status) == 1 and status <= {"completed","timeout","oom"}, "All original outcomes must be final: "+job["id"])
            need(all(all(r[k] == job[k] for k in ("seed","room","arm","input_sha256","reference_sha256","frames"))
                     for r in rows), "Registered inputs differ")
            values = {}
            if status == {"completed"}:
                for output in ("supplied","native"):
                    r, = [r for r in rows if r["readout"] == output]
                    need(r["completed_adam_updates"] == 10 and len(r["view_permutations"]) == 10, "Wrong actual update count")
                    values[output] = r
            else:
                need(all(r.get("terminal_sha256") and all(r.get(m) is None for m in METRICS) for r in rows),
                     "Missing result must retain its terminal identity without scores")
            data[arm, block["dataset"]+"/"+block["room"], block["seed"]] = values
    return snapshots, data


def report():
    snapshots, data = load_original()
    room_names = sorted({room for _, room, _ in data})
    need(len(room_names) == 5 and len(data) == 45, "Incomplete original roster")
    groups = {}
    for arm in ARMS[1:]:
        for output in ("supplied","native"):
            rooms, across = {}, {m:[] for m in METRICS}
            for room in room_names:
                alternatives = [data[arm,room,s].get("supplied") for s in first.SEEDS]
                controls = [data["Full10",room,s].get(output) for s in first.SEEDS]
                for a,b in zip(alternatives,controls):
                    if a and b:
                        need(all(a[k] == b[k] for k in ("view_permutations","input_sha256","reference_sha256","frames",
                                                        "valid_points","emitted_points","protocol")), "Unpaired inputs or scores")
                estimates = {}
                for metric in METRICS:
                    bounds = [bounded_median([r[metric] if r else None for r in rows]) for rows in (alternatives,controls)]
                    ratio = ratio_bounds(*bounds)
                    across[metric].append(ratio)
                    estimates[metric] = dict(candidate_mm=serial(bounds[0]), standard_mm=serial(bounds[1]), ratio=serial(ratio))
                rooms[room] = dict(missing_candidate=[s for s,r in zip(first.SEEDS,alternatives) if not r],
                                   missing_standard=[s for s,r in zip(first.SEEDS,controls) if not r], metrics=estimates)
            group = {m:serial((mean(a for a,b in values),mean(b for a,b in values))) for m,values in across.items()}
            groups[arm+"/supplied versus Full10/"+output] = dict(rooms=rooms,equal_room_ratio=group)
    return dict(scope="Sensitivity of original three-seed medians to hypothetical finite positive surface errors for timed-out or OOM runs. The closure is sharp using only positivity and the observed errors, separately for each metric. Null upper denotes unbounded. Timeouts retain missing geometry. These are mathematical ranges conditional on eventual output, without sampling uncertainty; they do not qualify a candidate, estimate missing surfaces, or alter the actual fixed-deadline or fresh verdict.",
                comparisons=groups, score_snapshots=snapshots, original_roster_sha256=sha(REGISTER), rental_compute_usd=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    opts = p.parse_args()
    result = report()
    if opts.verify:
        need(read(OUTPUT) == result, "Previously released bounds changed")
    else:
        seal(OUTPUT, result)
    print({k:v["equal_room_ratio"] for k,v in result["comparisons"].items()})
