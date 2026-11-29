"""Replay preliminary paired rows or the complete registered five-room screen."""
import argparse
from collections import Counter
from report_tco_fixed_camera_cache import ERRORS, RESOURCES, add, comparison, room_key
from tco_final_ln_protocol import read, seal, sha
from tco_frontier_stage1_gpu import LEDGER, PUBLIC, SEEDS


def analyze(registration, evidence):
    jobs = {job["id"]: job for job in registration["jobs"]}
    if set(jobs) != {row["id"] for row in evidence["rows"]} or evidence["registration_sha256"] != sha(LEDGER):
        raise ValueError("The score file and registration have different cases")
    index = {}
    for row in evidence["rows"]:
        job = jobs[row["id"]]
        if any(row[key] != job[key] for key in ("arm","seed","room","dataset","frames","steps","input_sha256","reference_sha256")):
            raise ValueError("Signed case mismatch")
        if row["status"] == "completed" and row["readout"] == "supplied":
            add(index, row, "supplied")
    groups = {}
    for group in ("all", "7scenes", "eth3d"):
        rooms = sorted({room_key(j) for j in jobs.values() if group in ("all",j["dataset"])})
        groups[group] = {}
        for candidate in ("Cache10","Narrow"):
            groups[group][candidate] = comparison(index, dict.fromkeys(rooms, list(SEEDS)),
                    candidate+"/supplied","Full10/supplied",metrics=ERRORS + RESOURCES)
    paired = []
    for job in jobs.values():
        if job["arm"] == "Full10":
            continue
        room, seed = room_key(job), job["seed"]
        candidate = index.get((room, job["arm"]+"/supplied",seed))
        control = index.get((room, "Full10/supplied",seed))
        if candidate is None or control is None:
            continue
        if candidate["view_permutations"] != control["view_permutations"]:
            raise ValueError("Source RNG order differs")
        if candidate["valid_points"] != control["valid_points"]:
            raise ValueError("Reference support differs")
        metrics = {key:dict(candidate=candidate[key], control=control[key], ratio=candidate[key]/control[key])
                   for key in ERRORS+RESOURCES}
        paired.append(dict(room=room, seed=seed, arm=job["arm"], metrics=metrics))
    status = {r["id"]:r["status"] for r in evidence["rows"]}
    return dict(registered=len(jobs), status=dict(Counter(status.values())), supplementary_paired_cases=paired,
                preregistered_three_seed_room_analysis=groups, rental_compute_usd=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = PUBLIC / "stage1_gpu/gpu_rows.json"
    result = analyze(read(LEDGER),read(rows))
    result.update(score_file_sha256=sha(rows), registration_sha256=sha(LEDGER))
    seal(PUBLIC / "stage1_gpu" / args.out, result)
    for row in result["supplementary_paired_cases"]:
        m = row["metrics"]
        print(row["room"],row["seed"],row["arm"],
              "accuracy/completeness change %", *(round(100*(m[k]["ratio"]-1),2) for k in ERRORS),
              "speedup", round(1/m["scene_seconds"]["ratio"],3),
              "peak saving %", round(100*(1-m["peak_allocated_bytes"]["ratio"]),2))
