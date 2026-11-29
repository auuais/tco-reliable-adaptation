"""Compare all 15 exposed compound runs to one identical frozen VGGT cloud per room."""
import json
import subprocess

from compare_tco_frontier_frozen import METRICS, RESULT, ROOMS, historical
from report_tco_fixed_camera_cache import add, comparison, room_key
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_depth_storage_stage import REGISTER
from tco_frontier_stage1_gpu import SEEDS


def run():
    score_path = "results/tco_frontier_v1/depth_storage/gpu_rows.json"
    revision = subprocess.check_output(["git", "rev-parse", "6d23c22"], cwd=ROOT, text=True).strip()
    scores = json.loads(subprocess.check_output(["git", "show", revision+":"+score_path], cwd=ROOT))
    registration = read(REGISTER)
    if scores["registration_sha256"] != sha(REGISTER):
        raise ValueError("Compound scores do not correspond to the registered experiments")
    archive = historical("results/tco_fixed_camera_cache10_v1/archive_rows.json")
    if archive["scorer_sha256"] != sha(ROOT/"scripts/run_experiment.py"):
        raise ValueError("Frozen VGGT and TCO require the same evaluator")
    jobs = {j["id"]:j for j in registration["jobs"] if j["arm"]=="PackedStorage10" and j["profile"]=="clean"}
    rows = [r for r in scores["rows"] if r["id"] in jobs and r["status"]=="completed" and r["readout"]=="supplied"]
    if len(rows)!=15 or {r["id"] for r in rows}!=set(jobs):
        raise ValueError("Require all fifteen preregistered compound outputs")
    index, coverage, hashes = {}, {}, {}
    for room in ROOMS:
        controls = [r for r in archive["rows"] if r["room"]==room and r["registry"].startswith("historical")
                    and r["status"]=="completed" and r["steps"]==0 and r["arm"]=="ZERO"]
        if len(controls)!=3 or len({r["scores"]["supplied"]["point_sha256"] for r in controls})!=1:
            raise ValueError("Expected one unchanged frozen point cloud for "+room)
        control = controls[0]
        frozen = control["scores"]["supplied"]
        if any(abs(frozen[k]-c["scores"]["supplied"][k])>1e-4 for c in controls for k in METRICS):
            raise ValueError("Different frozen scores for the same geometry")
        # One fixed cloud per site. The seed here is only its index for paired resampling.
        add(index, {**control, **frozen, "seed":SEEDS[0]}, "supplied")
        coverage[room_key(control)] = list(SEEDS)
        hashes[room_key(control)] = frozen["point_sha256"]
        for r in (r for r in rows if r["room"]==room):
            if (any(r[k]!=jobs[r["id"]][k] for k in ("dataset","room","steps","seed","input_sha256","reference_sha256","frames"))
                    or r["completed_adam_updates"]!=10 or r["emitted_points"]!=frozen["emitted_points"]
                    or r["protocol"]!="upstream_Umeyama_then_rigid_ICP_0.1m_then_nearest_neighbor"):
                raise ValueError("Compound endpoint or scoring support differs")
            add(index,r,"supplied")
    comp = comparison(index,coverage,"PackedStorage10/supplied","ZERO/supplied",METRICS,singleton=("ZERO/supplied",))
    if not comp["complete_coverage"]:
        raise ValueError("Incomplete pair or site")
    seal(RESULT/"compound_vs_frozen.json",dict(comparison=comp,registration_sha256=sha(REGISTER),
         frozen_point_sha256=hashes,compound_scores_git_revision=revision,frozen_score_source=read(RESULT/"frozen_five_room_pilot.json")["source_commit"],
         scorer_sha256=archive["scorer_sha256"],run_count=15,independent_rooms=5,rental_compute_usd=0))
    for k in METRICS:
        print(k, comp["metrics"][k]["ratio"], comp["metrics"][k]["upper_95"])
    print("Rooms improving in both",comp["wins_both"])


if __name__=="__main__":
    run()
