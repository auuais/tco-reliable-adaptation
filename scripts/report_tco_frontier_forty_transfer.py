"""Compare optimization ratios at 10 and 40 updates using matched signed public rows."""
from collections import defaultdict

import numpy as np

from report_tco_fixed_camera_cache import add, comparison, signature
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT, read, sha
from tco_frontier_score_snapshot import snapshot


PUBLIC = ROOT / "results/tco_frontier_v1"
FORTY = PUBLIC / "forty_step"
REGISTER = ROOT / "manifests/tco_frontier_40step_jobs.json"
TEN_ANCHOR = PUBLIC / "four_arm_pareto/comparison.json"
PROTOCOL = ROOT / "docs/TCO_FRONTIER_FORTY_STEP_TRANSFER.md"
DEADLINES = ROOT / "manifests/tco_frontier_40step_deadline_amendment_v1.json"
FIELDS = ("accuracy_mm", "completeness_mm", "scene_seconds", "peak_allocated_bytes")
OUTPUTS = ("supplied", "native")
ARMS = {10: ("Full10", "PackedStorage10"), 40: ("Full40", "PackedStorage40")}
NAMES = {"7scenes/chess/seq-03": "Chess", "7scenes/fire/seq-03": "Fire", "7scenes/office/seq-02": "Office",
         "eth3d/courtyard": "Courtyard", "eth3d/electro": "Electro"}
STAGES = {1:"First pair", 2:"Two-room pilot", 5:"Five-room pilot", 15:"Three-seed replication"}
DRAWS = 10000


def group(cells):
    by_room = defaultdict(list)
    for room, seed in cells:
        by_room[room].append(seed)
    return {r: sorted(s) for r, s in sorted(by_room.items())}


def index_rows(releases):
    index = {}
    for source, allowed in releases:
        for r in source["rows"]:
            if r["arm"] in allowed and r["status"] == "completed" and r["readout"] in OUTPUTS:
                if r["steps"] not in ARMS or r["arm"] not in ARMS[r["steps"]] or r["completed_adam_updates"] != r["steps"]:
                    raise ValueError("Step count differs from the signed arm name")
                add(index, r, r["readout"])
    return index


def both(index, cell, step):
    room, seed = cell
    return all((room, arm + "/" + endpoint, seed) in index for arm in ARMS[step] for endpoint in OUTPUTS)


def check_crossing(index, cell):
    room, seed = cell
    rows = [index[room, arm+"/"+ep, seed] for step in (10, 40) for arm in ARMS[step] for ep in OUTPUTS]
    first = rows[0]
    for r in rows:
        if signature(r) != signature(first) or r["emitted_points"] != first["emitted_points"] or r["protocol"] != first["protocol"]:
            return "input, surface support or scoring protocol differs"
        permutations = r["view_permutations"]
        if (len(permutations) != r["steps"] or any(sorted(p) != list(range(5)) for p in permutations)
                or permutations[:10] != first["view_permutations"]):
            return "first ten source permutations differ"
        if "source_order" in r and r["source_order"] != [p[0] for p in permutations]:
            return "source order conflicts with the model permutations"
    return None


def summarize(index, cells, step, endpoint, with_bounds):
    if not cells:
        return {"per_room": {}, "metrics": {}, "upper_bounds_displayed": False}
    control, candidate = ARMS[step]
    cmp = comparison(index, group(cells), candidate+"/"+endpoint, control+"/"+endpoint,
                     metrics=FIELDS, draws=DRAWS if with_bounds else 20)
    if not cmp["complete_coverage"]:
        raise ValueError("Conditional subset measurements unexpectedly missing")
    return dict(per_room=cmp["per_room"],
        metrics={f:{k:v for k,v in cmp["metrics"][f].items() if with_bounds or k not in ("lower_95","upper_95")}
                 for f in FIELDS}, upper_bounds_displayed=with_bounds)


def performance(ratio):
    """Map candidate/control ratios to error change %, speedup, saving %."""
    arr = np.asarray(ratio, dtype=np.float64)
    out = arr.copy()
    out[..., :2] = (arr[..., :2] - 1) * 100
    out[..., 2] = 1 / arr[..., 2]
    out[..., 3] = (1 - arr[..., 3]) * 100
    return out


def transfer_difference(index, cells, endpoint, bounds, expected):
    """Resample identical scenes and seed positions jointly across both horizons."""
    if not cells:
        return None
    rooms = group(cells)
    values = []
    for room, seeds in rooms.items():
        values.append(np.array([[[[index[room,arm+"/"+endpoint,s][f] for f in FIELDS] for arm in ARMS[step]]
                                 for step in (10,40)] for s in seeds], dtype=np.float64))
    medians = [np.median(a, axis=0) for a in values]
    ratios = np.mean([m[:,1]/m[:,0] for m in medians], axis=0)
    np.testing.assert_allclose(ratios, expected, rtol=1e-12, atol=1e-13)
    point = np.diff(performance(ratios), axis=0)[0]
    result = dict(zip(FIELDS, (dict(change=float(v)) for v in point)))
    if bounds:
        rng = np.random.default_rng(407117)
        sites = rng.integers(len(values), size=(DRAWS, len(values)))
        sampled = np.empty((*sites.shape, 2, len(FIELDS)))
        for i, v in enumerate(values):
            mask = sites == i
            seeds = rng.integers(len(v), size=(int(mask.sum()), len(v)))
            med = np.median(v[seeds], axis=1)
            sampled[mask] = med[:,:,1] / med[:,:,0]
        deltas = np.diff(performance(sampled.mean(axis=1)), axis=1)[:,0]
        intervals = np.quantile(deltas, [.025, .975], axis=0)
        for i,f in enumerate(FIELDS):
            result[f].update(two_sided_95_low=float(intervals[0,i]), two_sided_95_high=float(intervals[1,i]))
    return result


def eligible_retry_free(index, cells, steps):
    return [(r,s) for r,s in cells if all(
        index[r,a+"/supplied",s]["allocation_retries"] == 0
        and index[r,a+"/supplied",s]["oom_count"] == 0
        and len(index[r,a+"/supplied",s]["attempts"]) == 1
        for step in steps for a in ARMS[step])]


def analyze(n, release, rows40, releases10, provenance):
    stage = STAGES[n]
    details = release["pair_details"]
    selected = sorted((r["room"], r["seed"]) for r in details)
    if len(set(selected)) != n or len(selected) != n:
        raise ValueError("Immutable stage does not contain the requested terminal pairs")
    if n in (1,2) and set(selected) != set([("eth3d/courtyard",17),("eth3d/electro",17)][:n]):
        raise ValueError("First pilot milestone differs from the signed ordering")
    if n >= 5 and set(selected) != {(room,s) for room in NAMES for s in ((17,) if n==5 else (17,117,1017))}:
        raise ValueError("Unexpected five-room stage")
    index = index_rows([(rows40,ARMS[40]),*releases10])
    present = {step: [cell for cell in selected if both(index, cell, step)] for step in (10,40)}
    reasons, shared = [], []
    for cell in selected:
        reason = ("missing pairs at both horizons" if cell not in present[10] and cell not in present[40] else
                  "missing ten-update pair" if cell not in present[10] else
                  "missing forty-update pair" if cell not in present[40] else check_crossing(index, cell))
        if reason:
            reasons.append(dict(room=cell[0], seed=cell[1], reason=reason))
        else:
            shared.append(cell)
    forty, transfer, retry_free = {}, {}, {}
    subset40 = eligible_retry_free(index, present[40], (40,))
    subset_both = eligible_retry_free(index, shared, (10,40))
    for endpoint in OUTPUTS:
        forty[endpoint] = summarize(index, present[40], 40, endpoint, n>=5 and len(group(present[40]))>=3)
        transfer_bounds = n>=5 and len(group(shared))>=3
        matching = {str(step):summarize(index, shared, step, endpoint, transfer_bounds) for step in (10,40)}
        expected = [[matching[str(step)]["metrics"][f]["ratio"] for f in FIELDS] for step in (10,40)] if shared else []
        transfer[endpoint] = dict(horizons=matching, change_40_minus_10=transfer_difference(
            index, shared, endpoint, transfer_bounds, expected))
        retry_free[endpoint] = {}
        for tag,cells,steps in (("forty",subset40,(40,)),("matched",subset_both,(10,40))):
            retry_free[endpoint][tag] = {str(s):1/summarize(index,cells,s,endpoint,False)["metrics"]["scene_seconds"]["ratio"]
                                         for s in steps} if cells else {}
    states = [{"room":r["room"], "seed":r["seed"], "forty_status":{arm:r["arms"][arm]["status"] for arm in ARMS[40]},
               "ten_available":(r["room"],r["seed"]) in present[10], "forty_available":(r["room"],r["seed"]) in present[40],
               "cross_horizon_matched":(r["room"],r["seed"]) in shared} for r in details]
    for state in states:
        r,s = state["room"], state["seed"]
        state["observations"] = {arm:{end:dict(id=row["id"], model_receipt_sha256=row["model_receipt_sha256"],
                                               score_sha256=row["score_sha256"], input_sha256=row["input_sha256"],
                                               reference_sha256=row["reference_sha256"], absolute={m:row[m] for m in FIELDS})
                                     for end in OUTPUTS if (row := index.get((r,arm+"/"+end,s))) is not None}
                                 for step in (10,40) for arm in ARMS[step]}
        state["first_ten_permutations"] = {arm:row["view_permutations"][:10] for step in (10,40) for arm in ARMS[step]
                                         if (row := index.get((r,arm+"/supplied",s))) is not None}
    stage_key = "pilot" if n <= 5 else "three_seeds"
    original = release["by_stage"][stage_key]["available_comparisons"]
    for endpoint in OUTPUTS:
        for m in FIELDS:
            if present[40] and not np.isclose(forty[endpoint]["metrics"][m]["ratio"],original[endpoint]["metrics"][m]["ratio"],
                                              rtol=1e-12,atol=1e-13):
                raise ValueError("Plot does not reconstruct the released 40-update metric")
    result = dict(stage=stage, milestone=n, target=group(selected), forty_pairs=group(present[40]),
                ten_pairs=group(present[10]), matched_pairs=group(shared), exclusions=reasons,
                forty=forty, transfer=transfer, statuses=states, retry_free_speedup=retry_free,
                retry_free_forty_pairs=group(subset40), retry_free_cross_horizon_pairs=group(subset_both),
                provenance=provenance, inference="Equal mean across room-specific ratios of the two arm medians. Displayed metric upper limits are one-sided 95% from 10000 paired room/seed bootstrap draws. Changes from 10 to 40 use two-sided 95% paired intervals with one joint room/seed resample for all four arms, RNG 407117. At seed 17 only between-room uncertainty is sampled. No test-set or individual-pixel inference.",
                rental_compute_usd=0)
    if n>=5 and release.get("deadline_amendment_sha256"):
        assigned={}
        for detail in details:
            room,seed=detail["room"],detail["seed"]
            expected=3600 if (room,seed)==("eth3d/courtyard",17) else 600
            for arm in ARMS[40]:
                row=detail["arms"][arm]
                if row["effective_watchdog_seconds"]!=expected or any(a["watchdog_seconds"]!=expected for a in row["attempts"]):
                    raise ValueError("Unregistered 40-update case deadline")
            assigned.setdefault(str(expected),[]).append([room,seed])
        stage_report=release["by_stage"][stage_key]
        common=stage_report["matched_by_600s_seeds"]
        result["deadlines"]=dict(assigned_room_seeds=assigned,registered_sha256=release["deadline_amendment_sha256"],
            delivered_both_within_600s=common,metrics_both_within_600s={ep:{
                f:stage_report["matched_by_600s_comparisons"][ep]["metrics"][f]["ratio"] for f in FIELDS} if common else {}
                for ep in OUTPUTS})
    return result


def sources(n):
    immutable = FORTY / f"pairs_{n:02d}.json"
    report = FORTY / f"reports_{n:02d}.json"
    committed(REGISTER, TEN_ANCHOR, PROTOCOL, immutable, report)
    raw = read(immutable)
    current = read(report)
    if (current["gpu_rows_sha256"] != sha(immutable) or current["gpu_rows_file"] != immutable.name
            or raw["registration_sha256"] != sha(REGISTER) or current["registration_sha256"] != sha(REGISTER)):
        raise ValueError("The 40-step report, scores and registry do not share their signed source")
    ten_hashes = read(TEN_ANCHOR)["sources"]
    ten = []
    prov = {p.relative_to(ROOT).as_posix(): sha(p) for p in (REGISTER,TEN_ANCHOR,PROTOCOL,immutable,report)}
    if n>=5:
        committed(DEADLINES)
        if raw.get("deadline_amendment_sha256")!=sha(DEADLINES) or current.get("deadline_amendment_sha256")!=sha(DEADLINES):
            raise ValueError("Missing or changed 40-update deadline registration")
        prov[DEADLINES.relative_to(ROOT).as_posix()]=sha(DEADLINES)
    for folder, arm in (("stage1_gpu","Full10"), ("depth_storage","PackedStorage10")):
        filename = f"results/tco_frontier_v1/{folder}/gpu_rows.json"
        data, digest = snapshot(ROOT / filename, ten_hashes[filename])
        ten.append((data, [arm]))
        prov[filename] = digest
    return analyze(n, current, raw, ten, prov)
