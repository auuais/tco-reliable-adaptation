"""Inspect only committed forty-update surface releases and their small, hash-matched training receipts."""
import argparse
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import math
from statistics import mean

from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, seal, sha


PUBLIC = ROOT / "results/tco_frontier_v1/forty_step"
PRIVATE = ROOT / "reports/tco_frontier_v1/forty_step/cases"
REGISTER = ROOT / "manifests/tco_frontier_40step_jobs.json"
ERRORS = ("accuracy_mm", "completeness_mm")
ARMS = ("Full40", "PackedStorage40")
READOUTS = ("native", "supplied", "shared_s0")


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def trace_stats(losses, orders, frames):
    if (len(losses) != 40 or len(orders) != 40 or not all(math.isfinite(v) for v in losses)
            or any(sorted(o) != list(range(5)) for o in orders) or len(frames) != 5):
        raise ValueError("Expected forty finite losses and forty complete five-view permutations")
    src = [o[0] for o in orders]
    windows = {}
    for label, start, stop in (("first10", 0, 10), ("next10", 10, 20), ("third10", 20, 30),
                               ("last10", 30, 40), ("early20", 0, 20), ("late20", 20, 40), ("all40", 0, 40)):
        counts = [src[start:stop].count(v) for v in range(5)]
        windows[label] = dict(view_source_counts=counts, first_three_count=sum(counts[:3]),
                              last_two_count=sum(counts[3:]), mean_loss=mean(losses[start:stop]),
                              mean_loss_by_source_view=[mean(losses[i] for i in range(start, stop) if src[i] == v)
                                                        if counts[v] else None for v in range(5)])
    return dict(windows=windows, source_indices=src, source_frame_ids=[frames[i] for i in src],
                permutation_sha256=digest(orders), losses=losses, initial_loss=losses[0], last_loss=losses[-1],
                ratio_last10_to_first10=windows["last10"]["mean_loss"]/windows["first10"]["mean_loss"])


def outcome_percent(pair, arm, readout):
    v = pair["adapted"][arm]["endpoints"][readout]
    if not v["matched"]:
        raise ValueError("No archived frozen camera/scale-matched geometry")
    return [v["change_percent"][k] for k in ERRORS]


def make_run(rows, pair, arm, receipt_reader):
    clean = pair["adapted"][arm]
    chosen = [r for r in rows if r["id"] == clean["id"]]
    if not chosen or any(r["status"] != clean["status"] for r in chosen):
        raise ValueError("Conflicting paired model status")
    item = dict(id=clean["id"], arm=arm, seed=pair["seed"], room=pair["room"], dataset=pair["dataset"],
                status=clean["status"], frames=chosen[0]["frames"], input_sha256=chosen[0]["input_sha256"],
                reference_sha256=chosen[0]["reference_sha256"])
    if clean["status"] != "completed":
        return dict(item, terminal_sha256=clean["terminal_sha256"])
    by_mode = {r["readout"]:r for r in chosen}
    if len(chosen) != 3 or set(by_mode) != set(READOUTS):
        raise ValueError("Expected three independent output camera options for a finished run")
    public = by_mode["supplied"]
    model_file = PRIVATE / clean["id"] / "attempt01/model/complete.json"
    rec_hash = sha(model_file)
    if any(rec_hash != r["model_receipt_sha256"] for r in chosen):
        raise ValueError("Local training trace differs from its public geometry receipt")
    raw = receipt_reader(model_file)
    if (any(raw[k] != public[k] for k in ("id", "input_sha256", "reference_sha256", "paired_preset_sha256",
                                             "seed", "frames", "room", "arm")) or raw["active_counts"] != [384]*40
            or raw["completed_adam_updates"] != 40 or raw["camera_head_calls"] != 42):
        raise ValueError("Input, optimizer count, arm or camera history differs")
    stats = trace_stats(raw["losses"], raw["view_permutations"], public["frames"])
    if stats["source_indices"] != public["source_order"]:
        raise ValueError("Recovered source trace differs from its public receipt")
    scores = {}
    for mode, r in by_mode.items():
        if any(r[k] != clean["endpoints"][mode]["mm"][k] for k in ERRORS):
            raise ValueError("Frozen report and 40-pair publication disagree")
        scores[mode] = dict(mm=[r[k] for k in ERRORS], versus_frozen_percent=outcome_percent(pair, arm, mode))
    return dict(item, **stats, geometry=scores, model_receipt_sha256=rec_hash, score_sha256=public["score_sha256"],
                lora_initial_sha256=raw["lora_initial_sha256"], initial_camera_scale=raw["initial_scale"],
                final_camera_scale=raw["final_predicted_scale"])


def flag_check(draws):
    """Post hoc ordering check. Pairwise AUC ignores ties at half weight and uses no fitted threshold."""
    result = {}
    for target in ("any_error_over_5pct_vs_frozen", "both_over_50pct_vs_frozen", "any_error_over_5pct_vs_full"):
        active = [r for r in draws if r["outcomes"][target] is not None]
        positive = [r for r in active if r["outcomes"][target]]
        negative = [r for r in active if not r["outcomes"][target]]
        variables = {}
        for key in ("last10_mean_loss", "last10_to_first10_loss_ratio", "all40_last_two_count",
                    "first10_last_two_count", "last10_last_two_count"):
            a,b = [r["potential_flags"][key] for r in positive], [r["potential_flags"][key] for r in negative]
            comparisons = [1.0 if i>j else 0.5 if i==j else 0.0 for i in a for j in b]
            auc = mean(comparisons) if comparisons else None
            variables[key] = dict(positive_range=[min(a),max(a)] if a else None,
                                  negative_range=[min(b),max(b)] if b else None,
                                  auc_higher_score_flags_problem=auc,
                                  auc_lower_score_flags_problem=1-auc if auc is not None else None)
        result[target] = dict(completed=len(active), positives=len(positive), negatives=len(negative), variables=variables)
    return result


def within_room(runs):
    """Hold arm and room fixed; restrict standardized training losses to views seen in both windows."""
    results=[]
    for (room, arm), cases in sorted(group_rooms(runs).items()):
        for a,b in combinations(sorted(cases,key=lambda r:r["seed"]),2):
            av,bv=(r["windows"]["last10"]["mean_loss_by_source_view"] for r in (a,b))
            common=[i for i in range(5) if av[i] is not None and bv[i] is not None]
            delta=[x-y for x,y in zip(b["geometry"]["supplied"]["mm"],a["geometry"]["supplied"]["mm"])]
            delta_loss=b["windows"]["last10"]["mean_loss"]-a["windows"]["last10"]["mean_loss"]
            results.append(dict(room=room,arm=arm,seed_from=a["seed"],seed_to=b["seed"],
                common_sources_late=common,delta_last10_mean_loss=delta_loss,
                delta_last10_mean_loss_equal_common_source=mean(bv[i]-av[i] for i in common) if common else None,
                delta_supplied_final_mm=delta,lower_loss_both_errors_higher=all(diff*delta_loss < 0 for diff in delta),
                delta_last_two_exposure=b["windows"]["all40"]["last_two_count"]-a["windows"]["all40"]["last_two_count"]))
    return results


def group_rooms(runs):
    groups=defaultdict(list)
    for r in runs:
        groups[(r["room"],r["arm"])].append(r)
    return groups


def build(n):
    scores, frozen = PUBLIC/f"pairs_{n:02d}.json", PUBLIC/f"frozen/baselines_{n:02d}.json"
    committed(REGISTER, scores, frozen)
    base = read(frozen)
    rows = read(scores)
    if (base["forty_step_score_sha256"] != sha(scores) or rows["registration_sha256"] != sha(REGISTER)
            or len(base["pairs"]) != n):
        raise ValueError("Release inputs disagree")
    runs, by_seed, inputs, start_rigs = [], defaultdict(set), defaultdict(set), defaultdict(set)
    for pair in base["pairs"]:
        completed = []
        for arm in ARMS:
            r = make_run(rows["rows"], pair, arm, read)
            runs.append(r)
            if r["status"] == "completed":
                completed.append(r)
                by_seed[r["seed"]].add(r["permutation_sha256"])
                inputs[r["room"]].add((r["input_sha256"],r["reference_sha256"]))
                start_rigs[r["room"]].add(digest(r["initial_camera_scale"]))
        if len(completed) == 2:
            full, packed = completed
            if full["initial_loss"] != packed["initial_loss"]:
                raise ValueError("Starting objective differs between the two arms of a matched pair")
            for mode in READOUTS:
                a,b = full["geometry"][mode]["mm"], packed["geometry"][mode]["mm"]
                packed["geometry"][mode]["versus_full_percent"]=[100*(x/y-1) for x,y in zip(b,a)]
    if any(len(v)!=1 for v in (*by_seed.values(), *inputs.values(), *start_rigs.values())):
        raise ValueError("Recorded source permutations diverged within seed or frozen camera/input differed within room; investigate before interpretation")
    matched = [r for r in runs if r["status"] == "completed"]
    for r in matched:
        w=r["windows"]
        r["potential_flags"] = dict(last10_mean_loss=w["last10"]["mean_loss"],
             last10_to_first10_loss_ratio=r["ratio_last10_to_first10"],
             all40_last_two_count=w["all40"]["last_two_count"],first10_last_two_count=w["first10"]["last_two_count"],
             last10_last_two_count=w["last10"]["last_two_count"])
        end = r["geometry"]["supplied"]
        e = end["versus_frozen_percent"]
        r["outcomes"] = dict(any_error_over_5pct_vs_frozen=max(e)>5, both_over_50pct_vs_frozen=min(e)>50,
                            any_error_over_5pct_vs_full=max(end["versus_full_percent"])>5
                            if "versus_full_percent" in end else None)
    seeds = {}
    for seed, hashes in sorted(by_seed.items()):
        r = next(r for r in matched if r["seed"]==seed)
        seeds[str(seed)] = dict(permutation_sha256=next(iter(hashes)), source_indices=r["source_indices"],
                                counts_by_position={k:v["view_source_counts"] for k,v in r["windows"].items()},
                                completed_runs=sum(x["seed"]==seed for x in matched))
    return dict(released_pairs=n, completed=len(matched), total_arms=len(runs), registration_sha256=sha(REGISTER),
         score_release_sha256=sha(scores), frozen_comparisons_sha256=sha(frozen),
         registered_base_checkpoint_sha256=read(REGISTER)["runtime"]["checkpoint_sha256"], schedules=seeds,
         rooms_with_constant_input_reference_and_initial_scale=sorted(inputs), results=runs, flags=flag_check(matched),
         within_room_seed_contrasts=within_room(matched),
         interpretation=[
             "Post hoc descriptive analysis on exposed rooms. Loss is the unsupervised training objective measured before each update. Ground-truth surface scores are evaluated after update 40.",
             "Random source counts refer only to the first entry of each renderer permutation. Remaining views can act as targets. Groups refer to input positions 0–2 and 3–4. Their uniform expected counts are 24 and 16 out of 40, and 6 and 4 out of 10.",
             "For ETH3D, positions map to frames [0,5,10] and [15,20]. Indoor 7-Scenes uses [0,200,400] and [600,800]; the split there only describes order. A shared schedule has different physical meanings in different rooms.",
             "All completed arms use the registered base checkpoint and the same starting camera scale for a given room. Clean runs do not hash the complete initial LoRA tensors or the entire predicted camera matrix. Within a seed both arms use the same name-based LoRA-A initialization recipe, initially zero B and CUDA permutation seed. Across seeds A and view order both change.",
             "AUC counts ordered positive/negative pairs and credits ties halfway. These are descriptive within-sample rankings; shared rooms, seeds and paired arms are dependent. No independent classifier, threshold tuning, or prospective warning system was tested.",
             "A depth-labeled outcome can label this retrospective comparison only. The features use only training losses and source indices. Ordinary timeouts lack a final surface and a complete loss trace."
         ], rental_compute_usd=0)


def fmt(values):
    return " / ".join(f"{x:.2f}" for x in values)


def markdown(d):
    n=d["released_pairs"]
    lines=[f"# Forty-update seed audit across {n} released room/seed pairs", "",
           f"Ground truth and matched frozen VGGT comparisons were available for {d['completed']} of {d['total_arms']} scheduled arms. The signed JSON records every 40-value loss trace, per-view exposure and directional surface errors in millimetres. "
           f"[Source records and training traces](seed_{n:02d}.json) · [All camera-matched frozen comparisons](../frozen/baselines_{n:02d}.md)", "",
           "## Which frames supplied the training signal?", "",
           "Each update draws one source view. The other four positions remain available to the renderer. Group A covers the first three input positions, group B covers the last two. For a uniform source draw the expected split is 24 and 16 across forty updates. Courtyard and Electro use frame groups 0/5/10 and 15/20. The indoor group labels refer only to input order.", "",
           "| Seed | Runs with identical full permutation sequence | Source counts at positions 0–4 | Group A counts in consecutive ten-update windows | Group B counts in the same windows |",
           "|---:|---:|---|---|---|"]
    for seed,s in d["schedules"].items():
        c=s["counts_by_position"]; w=[c[k] for k in ("first10","next10","third10","last10")]
        lines.append(f"| {seed} | {s['completed_runs']} | {', '.join(map(str,c['all40']))} | {', '.join(str(sum(i[:3])) for i in w)} | {', '.join(str(sum(i[3:])) for i in w)} |")
    lines+=["","## Does a lower training loss predict the final geometry?", "",
            "Accuracy / completeness are mean directional surface errors. Supplied-final and supplied-starting use exactly the same supplied camera poses and intrinsics with the indicated depth scale. Native uses predicted camera geometry. Differences against frozen VGGT compare matching readouts. Lower is better for both errors.", "",
            "| Room | Seed | Method | Loss, first / last ten | Predicted cameras (mm) | Supplied, final (mm) | Supplied, starting (mm) | Final vs frozen (%) |",
            "|---|---:|---|---|---|---|---|---|"]
    for r in d["results"]:
        if r["status"] != "completed":
            lines.append(f"| {r['room']} | {r['seed']} | {r['arm']} | {r['status']} | — | — | — | — |")
            continue
        g=r["geometry"]; w=r["windows"]
        lines.append(f"| {r['room']} | {r['seed']} | {r['arm']} | {w['first10']['mean_loss']:.4f} / {w['last10']['mean_loss']:.4f} | "
                     + " | ".join(fmt(g[mode]["mm"]) for mode in READOUTS)+f" | {fmt(g['supplied']['versus_frozen_percent'])} |")
    lines+=["","## What changes within the same room and method?", "",
        "Each difference is the later seed minus the earlier one. The source-adjusted loss gives equal weight to each source view drawn at least once in the last ten updates of both seeds. It removes the difference in the frequency of those source views but retains differences in target order, prior updates and model state.", "",
        "| Room | Method | Seeds | Change in last-ten loss | Source-adjusted loss change | Common source views | Change in supplied errors (mm) |",
        "|---|---|---|---:|---:|---:|---|"]
    for c in d["within_room_seed_contrasts"]:
        common=c["common_sources_late"]
        value=c["delta_last10_mean_loss_equal_common_source"]
        standardized=f"{value:+.4f}" if value is not None else "—"
        lines.append(f"| {c['room']} | {c['arm']} | {c['seed_from']} → {c['seed_to']} | "
                     f"{c['delta_last10_mean_loss']:+.4f} | {standardized} | {len(common)}/5 | {fmt(c['delta_supplied_final_mm'])} |")
    lines+=["","## How separable were the failures?", "",
        "A check uses only the training loss or view counts to rank runs. Each number is the fraction of worse-vs-better pairs in which the feature ranks the worse outcome higher, counting ties halfway. Values of 0.5 give chance ranking, 1.0 gives perfect in-sample ranking, and values close to 0 indicate reversed ranking. Reversing the rule gives one minus the displayed number. Identical observations from the same seed or scene are dependent. This post hoc screen cannot estimate deployment performance.", "",
        "| Error outcome, supplied final | Positive / evaluated | Last-ten mean loss | Last/first loss ratio | Group B all 40 | Group B first 10 | Group B last 10 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    names={"any_error_over_5pct_vs_frozen":"Either error >5% above frozen","both_over_50pct_vs_frozen":"Both errors >50% above frozen","any_error_over_5pct_vs_full":"Packed either error >5% above matched ordinary"}
    for k,rec in d["flags"].items():
        values=[v["auc_higher_score_flags_problem"] for v in rec["variables"].values()]
        lines.append(f"| {names[k]} | {rec['positives']} / {rec['completed']} | "+" | ".join("—" if v is None else f"{v:.3f}" for v in values)+" |")
    by={(r["room"],r["seed"],r["arm"]):r for r in d["results"] if r["status"]=="completed"}
    if all(k in by for k in (("courtyard",17,ARMS[1]),("courtyard",117,ARMS[1]),("electro",17,ARMS[1]))):
        a,b,c=(by[k] for k in (("courtyard",17,ARMS[1]),("courtyard",117,ARMS[1]),("electro",17,ARMS[1])))
        lines+=["",f"Courtyard packed seed 17 ended with **lower** last-ten loss ({a['potential_flags']['last10_mean_loss']:.4f}) than seed 117 ({b['potential_flags']['last10_mean_loss']:.4f}), but supplied-final errors were {fmt(a['geometry']['supplied']['mm'])} mm versus {fmt(b['geometry']['supplied']['mm'])} mm. The final ten updates used the last two views exactly {a['windows']['last10']['last_two_count']} and {b['windows']['last10']['last_two_count']} times. Electro used the same complete seed-17 permutation order and its packed errors changed by {fmt(c['geometry']['supplied']['versus_frozen_percent'])}% against its own frozen surface. The order or aggregate count alone does not identify a general failure."]
    lines+=["","All rooms used the registered frozen checkpoint. The original predicted-camera scale, input and reference match across released seeds within a room. The clean production runs did not record a hash of each initial LoRA parameter or the full initial predicted camera matrices. Each seed controls both the random LoRA-A initialization and renderer permutation. These records establish an association with seed. Isolating the mechanism requires holding the adapter initialization fixed while changing only source order, then reversing that experiment.", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs",type=int,required=True)
    n=parser.parse_args().pairs
    data=build(n)
    target=PUBLIC/"seed_audit"/f"seed_{n:02d}.json"
    seal(target,data)
    path=target.with_suffix(".md"); body=markdown(data).encode("utf-8")
    if path.exists() and path.read_bytes()!=body:
        raise ValueError("Existing immutable report differs")
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(body)
    print(f"{n} terminal pairs, {data['completed']} independently linked complete model traces.")


if __name__=="__main__":
    main()
