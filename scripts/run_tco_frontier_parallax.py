"""Run the registered image-parallax gauge on 30 sealed exposed predictions."""
import argparse
from statistics import mean, median

from run_tco_frontier_camera_gauge import PILOT, inventory
from run_tco_frontier_components import ERRORS, PUBLIC, container
from tco_final_ln_protocol import ROOT, read, seal, sha


DESIGN = ROOT/"manifests/tco_frontier_parallax_gauge_v1.json"
PRIVATE = ROOT/"reports/tco_frontier_v1/parallax"
RESULTS = PUBLIC/"parallax"
WORKER = "tco_frontier_parallax.py"
LABEL = "parallax"


def proof(j):
    return PRIVATE/"points"/j["group"]/"prediction.json"


def launch(stage, jobs):
    container(stage, jobs[0]["slug"], jobs, private=PRIVATE, policy=DESIGN, study_label=LABEL, script=WORKER)


def feasibility(jobs):
    rows = []
    for j in jobs:
        r = read(proof(j))
        if r["source"] != j["source"] or r["input_sha256"] != j["input_sha256"]:
            raise ValueError("An estimate belongs to another reconstruction")
        rows.append(dict(**{k:j[k] for k in ("slot","dataset","room","seed","arm")}, receipt_sha256=sha(proof(j)),
                         **{k:r[k] for k in ("tracking_seconds","fit_seconds","fit","tracking_opencv")}))
    room_seconds = {room:median(r["tracking_seconds"]+r["fit_seconds"] for r in rows if r["room"] == room) for room in PILOT}
    count = sum(r["fit"]["state"] == "accepted" for r in rows if r["arm"] == "Cache10")
    allowed = count > 0 and median(room_seconds.values()) <= 2
    seal(RESULTS/"feasibility.json", dict(protocol_sha256=sha(DESIGN), cache_accepted=count, matched_inputs=5, rows=rows,
         fit_and_track_seconds_by_room=room_seconds, median_seconds=median(room_seconds.values()), dense_gate=allowed,
         camera_convention="metric supplied world-to-camera and positive axial depths", rental_usd=0))
    print("Accepted cached scales", count, "/15. Five-room median tracking + fit seconds", median(room_seconds.values()), flush=True)
    return allowed


def score(jobs, old):
    for j in jobs:
        r = read(proof(j))
        baseline = old[j["slot"]]
        anchor = baseline["scores"]["supplied"]
        if (baseline["input_sha256"] != j["input_sha256"] or baseline["reference_sha256"] != j["reference_sha256"]
                or baseline["seed"] != j["seed"]):
            raise ValueError("Unmatched original evaluation")
        # Exact NPY bytes, original mask and original seed permit exact score reuse.
        if r["scores_input_hashes"]["parallax"] == anchor["point_sha256"]:
            seal(PRIVATE/"scores"/(j["group"]+".json"), dict(group=j["group"], prediction_receipt_sha256=sha(proof(j)),
                 scores={"parallax":dict(anchor,identical_points_reused=True)}, reused_original_slot=j["slot"]))
    for room in PILOT:
        launch("score",[j for j in jobs if j["room"]==room])


def report(jobs, old):
    rows, result = [], {}
    for j in jobs:
        file = PRIVATE/"scores"/(j["group"]+".json")
        if not file.exists():
            continue
        r, a = read(file), old[j["slot"]]["scores"]["supplied"]
        b = r["scores"]["parallax"]
        if r["prediction_receipt_sha256"] != sha(proof(j)) or a["valid_points"] != b["valid_points"] or a["emitted_points"] != b["emitted_points"]:
            raise ValueError("Input to scorer or dense support changed")
        rows.append(dict(**{k:j[k] for k in ("slot","dataset","room","seed","arm")}, ordinary=a, parallax=b,
                         score_sha256=sha(file), source=j["source"]))
    for room in PILOT:
        rr = [r for r in rows if r["room"]==room]
        if len(rr) != 6:
            continue
        table = {arm:{recipe:{k:median(r[recipe][k] for r in rr if r["arm"]==arm) for k in ERRORS}
                 for recipe in ("ordinary","parallax")} for arm in ("Cache10","Full10")}
        ratios = {}
        for name, arm, x, control, y in (("cached_own","Cache10","parallax","Cache10","ordinary"),
                ("full_own","Full10","parallax","Full10","ordinary"),("matched","Cache10","parallax","Full10","parallax"),
                ("against_unmodified","Cache10","parallax","Full10","ordinary")):
            ratios[name] = {k:table[arm][x][k]/table[control][y][k] for k in ERRORS}
        result[room] = dict(mm=table,ratios=ratios)
        seal(RESULTS/(rr[0]["dataset"]+"__"+room.replace("/","__")+".json"),dict(protocol_sha256=sha(DESIGN),rows=rr,**result[room]))
    if len(result)==5:
        avg = {name:{k:mean(v["ratios"][name][k] for v in result.values()) for k in ERRORS}
               for name in result[PILOT[0]]["ratios"]}
        eligible = all(v<=1.05 for v in avg["matched"].values()) and all(v<1 for v in avg["cached_own"].values())
        seal(RESULTS/"pilot_decision.json",dict(protocol_sha256=sha(DESIGN),ratios=avg,rooms=result,
             feasibility_sha256=sha(RESULTS/"feasibility.json"), advance=eligible, rental_usd=0))
        print("Paired means", avg, "advance", eligible,flush=True)
    print(len(rows),"/30 scored",len(result),"complete rooms",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run","status","verify"))
    parser.add_argument("--matcher", choices=("flow","descriptor"), default="flow")
    args = parser.parse_args()
    stage = args.stage
    if args.matcher == "descriptor":
        LABEL = "descriptor"
        WORKER = "tco_frontier_descriptor_gauge.py"
        DESIGN = ROOT/"manifests/tco_frontier_descriptor_gauge_v1.json"
        PRIVATE = ROOT/"reports/tco_frontier_v1/descriptor"
        RESULTS = PUBLIC/"descriptor"
    jobs, old = inventory()
    jobs = [j for j in jobs if j["room"] in PILOT]
    if len(jobs)!=30 or len({j["slot"] for j in jobs})!=30:
        raise ValueError("Incorrect 30-output roster")
    if stage == "run":
        for room in PILOT:
            launch("generate", [j for j in jobs if j["room"]==room])
        proceed = feasibility(jobs)
        for j in jobs:
            observation = read(proof(j))
            if (observation["fit"]["state"] != "accepted" and
                    observation["scores_input_hashes"]["parallax"] != old[j["slot"]]["scores"]["supplied"]["point_sha256"]):
                raise ValueError("Fallback did not preserve the ordinary reconstruction exactly")
        if proceed:
            score(jobs, old)
    if stage=="verify" and (not read(RESULTS/"feasibility.json")["dense_gate"] or
            not all((PRIVATE/"scores"/(j["group"]+".json")).exists() for j in jobs)):
        raise ValueError("Dense pilot either not advanced or not yet complete")
    report(jobs, old)
