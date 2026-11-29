"""Compare two already-scored definitions of the calibrated depth scale on matched exposed rooms."""
from report_tco_fixed_camera_cache import ERRORS, add, comparison, room_key
from tco_final_ln_protocol import ROOT, read, seal, sha


def replay():
    file = ROOT / "results/tco_fixed_camera_cache10_v1/gpu_rows.json"
    cases, index = {}, {}
    for r in read(file)["rows"]:
        if (r["status"] != "completed" or r["phase"] != "clean" or r["arm"] not in ("Cache10","Full10")
                or r["readout"] not in ("native","supplied","shared_s0")):
            continue
        room = room_key(r)
        cases.setdefault(room,set()).add(r["seed"])
        add(index,r,r["readout"])
    cases = {room:sorted(seeds) for room,seeds in sorted(cases.items())}
    if len(cases) != 5 or len(index) != 90 or any(len(s)!=3 for s in cases.values()):
        raise ValueError("Need all 15 paired, three-readout ordinary and cached runs")
    for room,seeds in cases.items():
        for seed in seeds:
            fixed = index[room,"Full10/shared_s0",seed]["initial_scale"]
            cached = index[room,"Cache10/shared_s0",seed]["initial_scale"]
            if fixed != cached:
                raise ValueError("Image-only pre-adaptation scale differs")
    arm_pairs = [(a+"/shared_s0",a+"/supplied") for a in ("Cache10","Full10")]
    arm_pairs += [("Cache10/"+s,"Full10/"+s) for s in ("supplied","shared_s0")]
    arm_pairs += [("Cache10/shared_s0","Full10/native"),("Cache10/shared_s0","Full10/supplied")]
    comparisons = {a+" vs "+b:comparison(index,cases,a,b,metrics=ERRORS) for a,b in arm_pairs}
    seal(ROOT/"results/tco_frontier_v1/scale_readout_audit.json",
         dict(source_sha256=sha(file), comparisons=comparisons, cells=90, rooms=cases,
              scope="Existing exposed outcomes. The supplied cameras and learned depths stay fixed within each run. Only the initial versus final predicted camera baseline calibration changes. Diagnostic alternative output has no clean deployment time here.",rental_usd=0))
    for key,c in comparisons.items():
        print(key,{r:tuple(round(100*(rec[m]["ratio"]-1),2) for m in ERRORS) for r,rec in c["per_room"].items()})


if __name__ == "__main__":
    replay()
