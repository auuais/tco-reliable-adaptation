"""Run and replay the exposed camera-component experiment using signed archive predictions."""
import argparse
from pathlib import Path
from statistics import median
import subprocess

from run_profiled_d0_local import DOCKER
from run_tco_final_ln_local import mount
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


MASTER = ROOT / "manifests/tco_frontier_camera_components_v1.json"
PUBLIC = ROOT / "results/tco_frontier_v1"
PRIVATE = ROOT / "reports/tco_frontier_v1/camera_components"
ARCHIVE = ROOT / "reports/tco_fixed_camera_cache10_v1/archive"
ERRORS = ("accuracy_mm", "completeness_mm")


def inventory():
    study = read(MASTER)
    base = study["baseline_revision"]
    for f in (study["source_inventory"], study["source_rows"]):
        want = subprocess.check_output(["git", "rev-parse", f"{base}:{f}"], cwd=ROOT, text=True).strip()
        got = subprocess.check_output(["git", "hash-object", f], cwd=ROOT, text=True).strip()
        if got != want:
            raise ValueError("Expected the original signed public archive: " + f)
    inv = read(ROOT / study["source_inventory"])
    prior = {r["id"]:r for r in read(ROOT / study["source_rows"])["rows"]}
    rooms = {(r["dataset"], r["room"]): r for r in inv["rooms"]}
    jobs = []
    for dataset, room, full_register, candidate_register, candidate in study["datasets_rooms"]:
        p = rooms[dataset, room]
        seeds = study["paired_seeds"]["development" if "development" in full_register else "transfer"]
        for seed in seeds:
            for arm, register in (("Full10", full_register), (candidate, candidate_register)):
                matches = [r for r in inv["rows"] if (r["dataset"], r["room"], r["arm"], r["registry"], r["seed"]) ==
                           (dataset, room, arm, register, seed) and r["steps"] == 10 and r["status"] == "completed"]
                if len(matches) != 1:
                    raise ValueError(f"Room/arm not unique: {room} {arm} {seed}")
                r = matches[0]
                jobs.append(dict(dataset=dataset, room=room, arm=arm, seed=seed, slot=r["id"], group=r["prediction_group"],
                                 check_endpoint=(seed == seeds[0]), source=dict(file_sha256=r["source_file_sha256"],
                                 array_sha256=r["source_array_sha256"]), **{k:p[k] for k in ("input_sha256", "reference_sha256",
                                 "model_file_sha256", "reference_file_sha256", "slug", "valid_points")}))
    if len(set(j["group"] for j in jobs)) != len(jobs):
        raise ValueError("Duplicate prediction group")
    return study, jobs, prior


def container(stage, room, jobs, *, private=PRIVATE, policy=MASTER, study_label="component", script="tco_frontier_components.py"):
    plan = private / "plans" / (room + "_" + stage + ".json")
    output = private / "points"
    scores = private / "scores"
    output.mkdir(parents=True, exist_ok=True)
    scores.mkdir(parents=True, exist_ok=True)
    # Separate the two jobs' capabilities as well as their inputs.
    fields = (("group", "slug", "input_sha256", "model_file_sha256", "check_endpoint", "source") if stage == "generate"
              else ("group", "slug", "input_sha256", "model_file_sha256", "reference_sha256", "reference_file_sha256",
                    "seed", "valid_points"))
    seal(plan, dict(jobs=[{k:j[k] for k in fields} for j in jobs], protocol_sha256=sha(policy)))
    completed = [(output / j["group"] / "prediction.json" if stage == "generate" else scores / (j["group"] + ".json"))
                 for j in jobs]
    if all(p.is_file() for p in completed):
        return
    args = DOCKER + ["run", "--rm", "--name", "tco-frontier-" + study_label + "-" + stage + "-" + room.replace("_", "-"),
                     "--network", "none", "--pull", "never", "--cpus", "2", "--cpu-shares", "128", "--shm-size", "2g",
                     "-e", "CUDA_VISIBLE_DEVICES=", "-e", "OMP_NUM_THREADS=2", "-e", "MKL_NUM_THREADS=1",
                     "-e", "OPENBLAS_NUM_THREADS=1", "-e", "PYTHONDONTWRITEBYTECODE=1", "-w", "/workspace"]
    for name in ("scripts", "third_party/TCO", "configs"):
        args += mount(ROOT / name, "/workspace/" + name)
    args += mount(plan, "/plan.json") + mount(ARCHIVE / "packets/model", "/model") + mount(output, "/points", stage == "generate")
    if stage == "generate":
        args += mount(ARCHIVE / "sources", "/sources")
    else:
        args += mount(ARCHIVE / "packets/reference", "/reference") + mount(scores, "/scores", True)
    subprocess.run(args + [IMAGE, "python", "-Bu", "scripts/" + script, stage],
                   cwd=ROOT, check=True, timeout=21600)


def release(study, jobs, prior, require_all, publish_rooms=False):
    rows = []
    for j in jobs:
        f = PRIVATE / "scores" / (j["group"] + ".json")
        if not f.is_file():
            if require_all:
                raise ValueError("Unfinished " + j["slot"])
            continue
        score = read(f)
        pred = PRIVATE / "points" / j["group"] / "prediction.json"
        if score["prediction_receipt_sha256"] != sha(pred):
            raise ValueError("Prediction receipt changed")
        previous = prior[j["slot"]]
        original = {key:previous["scores"][key] for key in study["controls"]}
        measured = score["scores"]
        if j["check_endpoint"]:
            check = measured["supplied_check"]
            if (check["point_sha256"] != original["supplied"]["point_sha256"] or
                    max(abs(check[k] - original["supplied"][k]) for k in ERRORS) > 1e-4):
                raise ValueError("Archived supplied endpoint was not reproduced " + j["slot"])
        row = {k:j[k] for k in ("dataset", "room", "arm", "seed", "slot", "group")}
        row.update(valid_points=j["valid_points"], reference_sha256=j["reference_sha256"], input_sha256=j["input_sha256"],
                   projection_receipt_sha256=sha(pred), score_receipt_sha256=sha(f), control_check=j["check_endpoint"])
        row["scores"] = {policy:{k:result[k] for k in (*ERRORS, "point_sha256", "valid_points", "emitted_points")}
                         for policy,result in {**original, **measured}.items()}
        if len({(v["valid_points"], v["emitted_points"]) for v in row["scores"].values()}) != 1:
            raise ValueError("Inconsistent support")
        rows.append(row)
    rooms = {}
    for dataset, room, _, _, arm in study["datasets_rooms"]:
        if sum(r["room"] == room and r["dataset"] == dataset for r in rows) != 6:
            continue
        stats = {}
        for readout in study["controls"] + study["new_readouts"]:
            arms = {a:{k:median(r["scores"][readout][k] for r in rows if
                                (r["dataset"],r["room"],r["arm"])==(dataset,room,a)) for k in ERRORS} for a in (arm,"Full10")}
            arms["error_change_percent"] = {k:100*(arms[arm][k]/arms["Full10"][k]-1) for k in ERRORS}
            stats[readout] = arms
        rooms[dataset + "/" + room] = stats
        if publish_rooms:
            cases = [r for r in rows if (r["dataset"], r["room"]) == (dataset, room)]
            seal(PUBLIC / "camera_components" / (cases[0]["dataset"]+"__"+room.replace("/","__")+".json"),
                 dict(protocol_sha256=sha(MASTER), room=dataset+"/"+room, candidate=arm, statistics=stats,
                      rows=cases, exposed=True, rental_usd=0))
    print(f"{len(rows)}/{len(jobs)} scored predictions. {len(rooms)} complete room comparisons.")
    for room, values in rooms.items():
        print(room, {k:tuple(round(v["error_change_percent"][m], 2) for m in ERRORS) for k,v in values.items()})
    if require_all:
        seal(PUBLIC / "camera_component_results.json", dict(study=study["study"], protocol_sha256=sha(MASTER),
             registered=len(jobs), qualified=len(rows), rooms=rooms, rows=rows, rental_usd=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "status", "publish-rooms", "verify"))
    args = p.parse_args()
    protocol, jobs, prior = inventory()
    if args.action == "run":
        for slug in dict.fromkeys(j["slug"] for j in jobs):
            selected = [j for j in jobs if j["slug"] == slug]
            for stage in ("generate", "score"):
                container(stage, slug, selected)
            release(protocol, selected, prior, False)
    release(protocol, jobs, prior, args.action in ("run","verify"), args.action in ("publish-rooms","run","verify"))
