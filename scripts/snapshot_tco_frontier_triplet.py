"""Release one complete, seed-matched first-pass GPU triplet before later replications."""
import argparse
from collections import Counter
from tco_final_ln_protocol import read, seal, sha
from tco_frontier_stage1_gpu import ARMS, LEDGER, PRIVATE, PUBLIC, ROOMS, SEEDS, validate_results


def snapshot(room, seed, score=False):
    jobs = [j for j in read(LEDGER)["jobs"] if j["room"] == room and j["seed"] == seed]
    if {j["arm"] for j in jobs} != set(ARMS) or len(jobs) != len(ARMS):
        raise ValueError("Incomplete registered triplet")
    if score:
        from score_tco_frontier_low_cpu import launch_low_cpu
        from tco_frontier_stage1_gpu import PACKETS
        tasks = []
        for job in jobs:
            case = PRIVATE/"cases"/job["id"]
            attempt, = [d for d in case.glob("attempt[0-9][0-9]") if read(d/"terminal.json")["status"]=="completed"]
            tasks.append(dict(job=job, path=attempt.relative_to(PRIVATE/"cases").as_posix(),
                              receipt_sha256=read(attempt/"terminal.json")["complete_sha256"]))
        launch_low_cpu(tasks, False, private=PRIVATE, prepared=PACKETS)
    results, orders, masks = {}, [], set()
    for j in jobs:
        base = PRIVATE/"cases"/j["id"]
        attempt, = [p for p in base.glob("attempt[0-9][0-9]") if read(p/"terminal.json")["status"] == "completed"]
        validate_results(j, attempt)
        model = attempt/"model/complete.json"
        model_sha = sha(model)
        source = PRIVATE/"scores/first"/(j["id"]+".json")
        evidence = read(source)
        if evidence["receipt_sha256"] != model_sha or read(attempt/"terminal.json")["complete_sha256"] != model_sha:
            raise ValueError("Unsigned model/scorer pairing")
        r, = [r for r in evidence["rows"] if r["readout"]=="supplied"]
        if any(r[k] != j[k] for k in ("frames","id","room","seed","arm","input_sha256","reference_sha256")):
            raise ValueError("Wrong score file for the case")
        orders.append(r["view_permutations"])
        masks.add((r["valid_points"],r["emitted_points"]))
        receipt = read(model)
        results[j["arm"]] = {key:r[key] for key in ("accuracy_mm","completeness_mm","scene_seconds",
                                                     "peak_allocated_bytes","peak_reserved_bytes","cold_seconds")}
        results[j["arm"]].update(model_receipt_sha256=model_sha,first_scores_sha256=sha(source),
                                 predictions_sha256=r["predictions_sha256"], readouts_sha256=r["readouts_sha256"],
                                 allocation_retries=receipt["allocation_retries"],active_counts=receipt["active_counts"])
    if len(masks) != 1 or any(x != orders[0] for x in orders):
        raise ValueError("Unpaired first-pass surface evidence")
    control = results["Full10"]
    for arm,row in results.items():
        row["compared_with_full10"] = dict(
            accuracy_change_percent=100*(row["accuracy_mm"]/control["accuracy_mm"]-1),
            completeness_change_percent=100*(row["completeness_mm"]/control["completeness_mm"]-1),
            speedup=control["scene_seconds"]/row["scene_seconds"],
            peak_live_saving_percent=100*(1-row["peak_allocated_bytes"]/control["peak_allocated_bytes"]))
    nvalid,nemitted = masks.pop()
    target = PUBLIC/"stage1_gpu"/"first_pass"/f'{jobs[0]["slug"]}_{seed}.json'
    payload = dict(room=room, dataset=jobs[0]["dataset"], seed=seed, matched_seeds=1,
                   scope="One exposed room and seed, supplied-camera readout, preliminary first scoring pass.",
                   registration_sha256=sha(LEDGER), frames=jobs[0]["frames"],
                   source_counts=[Counter(v[0] for v in orders[0])[i] for i in range(5)],
                   valid_points=nvalid, emitted_points=nemitted, rental_compute_usd=0, arms=results)
    seal(target, payload)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room", choices=ROOMS)
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("--score", action="store_true", help="Score the finished triplet using the isolated CPU evaluator.")
    args = parser.parse_args()
    snapshot(args.room,args.seed,args.score)
