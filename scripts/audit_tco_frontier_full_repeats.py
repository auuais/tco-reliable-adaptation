"""Compare archived ordinary Full10 predictions from two workers on identical seeds, draw orders and images."""
from collections import defaultdict
from statistics import median

from report_tco_fixed_camera_cache import ERRORS, add, comparison, room_key
from tco_final_ln_protocol import ROOT, read, seal, sha


def run():
    previous = ROOT / "results/tco_two_track_v1"
    fixed = ROOT / "results/tco_fixed_camera_cache10_v1"
    s = [previous/"a_development_rows.json", previous/"a_stress_hybrid_rows.json", fixed/"archive_rows.json", fixed/"gpu_rows.json"]
    trajectory = {r["id"]:r for p in s[:2] for r in read(p)["rows"] if r["arm"]=="Full10" and r["status"]=="completed"}
    index, case_list, rows = {}, defaultdict(list), []
    for r in read(s[2])["rows"]:
        if r["registry"] not in {"recent_stress", "recent_development"} or r["arm"] != "Full10":
            continue
        meta = trajectory[r["source_id"]]
        if meta["predictions_sha256"] != r["source_file_sha256"]:
            raise ValueError("Two-track source prediction mismatch")
        for name in ("native","supplied"):
            add(index,dict(r,**r["scores"][name],arm="earlier",orders=meta["first_ten_view_permutations"]),name)
    for r in read(s[3])["rows"]:
        if r["arm"] != "Full10" or r["status"] != "completed" or r["readout"] not in {"native","supplied"}:
            continue
        name = r["readout"]
        room = room_key(r)
        prior = index[room,"earlier/"+name,r["seed"]]
        if prior["orders"] != r["view_permutations"] or not all(prior[k]==r[k] for k in
                ("frames","valid_points","input_sha256","reference_sha256")):
            raise ValueError("Unmatched control trajectories")
        case_list[room].append(r["seed"])
        add(index,dict(r,arm="later"),name)
        rows.append(dict(room=room, seed=r["seed"], readout=name, earlier=prior["source_file_sha256"],
                         later=r["predictions_sha256"], changes={k:100*(r[k]/prior[k]-1) for k in ERRORS}))
    rooms = {k:sorted(set(v)) for k,v in sorted(case_list.items())}
    if len(rooms)!=5 or any(len(v)!=3 for v in rooms.values()) or len(rows)!=30:
        raise ValueError("Missing full-TCO repeats")
    groups = {}
    for name in ("native","supplied"):
        groups[name] = comparison(index,rooms, "later/"+name, "earlier/"+name)
    out = dict(inputs={p.relative_to(ROOT).as_posix():sha(p) for p in s}, rooms=rooms,
               design="Retrospective cross-worker ordinary ten-update TCO controls on 5 exposed rooms, 3 paired seeds, matched calibration/inputs/draw sequence/scorer. This measures combined run and implementation variability across releases; neither arm is a new intervention. Sign is chronological later/earlier. Individual-seed spread is distinct from uncertainty on a mean over rooms.",
               rows=rows, cohort=groups, rental_usd=0)
    seal(ROOT/"results/tco_frontier_v1/ordinary_cross_worker_repeat.json",out)
    for mode in groups:
        g = groups[mode]["metrics"]
        print(mode,[(m,round(g[m]["percent_change"],2),round(100*(g[m]["upper_95"]-1),2)) for m in ERRORS])
        sample = [row for row in rows if row["readout"]==mode]
        for k in ERRORS:
            print(k, "median absolute paired %", round(median(abs(r["changes"][k]) for r in sample),2),
                  "outside ±5%", sum(abs(r["changes"][k])>5 for r in sample), "/", len(sample))


if __name__=="__main__":
    run()
