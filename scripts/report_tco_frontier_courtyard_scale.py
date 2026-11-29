"""Replay the fixed-depth scale comparison across all five exposed rooms and three seeds."""
import json
from statistics import mean, median
import subprocess

from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_stage1_gpu import PUBLIC, SEEDS


def run():
    # This exact revision contains all 15 compound predictions and both alternative readouts.
    revision=subprocess.check_output(["git","rev-parse","6d23c22"],cwd=ROOT,text=True).strip()
    path="results/tco_frontier_v1/depth_storage/gpu_rows.json"
    scores=json.loads(subprocess.check_output(["git","show",revision+":"+path],cwd=ROOT))
    frozen=read(PUBLIC/"frozen_five_room_pilot.json")["by_room"]
    comparison=read(PUBLIC/"compound_vs_frozen.json")["comparison"]
    fields=("accuracy_mm","completeness_mm")
    tables={}
    for room,base in frozen.items():
        data=[]
        for seed in SEEDS:
            observed=[r for r in scores["rows"] if r["arm"]=="PackedStorage10" and r["room"]==room and
                      r["status"]=="completed" and r["seed"]==seed and r["readout"] in ("supplied","shared_s0")]
            fixed,final=sorted(observed,key=lambda r:r["readout"])
            if ((fixed["readout"],final["readout"])!=("shared_s0","supplied") or
                    any(fixed[k]!=final[k] for k in ("id","frames","model_receipt_sha256","predictions_sha256","readouts_sha256",
                                        "input_sha256","reference_sha256","valid_points","emitted_points","protocol")) or
                    any(base[k]!=final[k] for k in ("input_sha256","reference_sha256","valid_points"))):
                raise ValueError("Depth, camera input, reference, pixel support or evaluation protocol differs")
            data.append(dict(seed=seed,case=final["id"],readouts_sha256=final["readouts_sha256"],
                             starting={k:fixed[k] for k in fields}, final={k:final[k] for k in fields}))
        m={label:{k:median(r[label][k] for r in data) for k in fields} for label in ("starting","final")}
        m["frozen"]=base["frozen_mm"]
        ratios={a+"_vs_"+b:{k:m[a][k]/m[b][k] for k in fields}
                for a,b in (("starting","final"),("starting","frozen"),("final","frozen"))}
        tables[room]=dict(rows=data,median_mm=m,ratios=ratios)
    summary={label:{k:mean(t["ratios"][label][k] for t in tables.values()) for k in fields}
             for label in tables["courtyard"]["ratios"]}
    for k in fields:
        if abs(summary["final_vs_frozen"][k]-comparison["metrics"][k]["ratio"])>1e-12:
            raise ValueError("Different from the published equal-room VGGT comparison")
    seal(PUBLIC/"courtyard_scale.json",dict(pinned_compound_snapshot=revision,frozen_snapshot_sha256=sha(PUBLIC/"frozen_five_room_pilot.json"),
          compound_comparison_sha256=sha(PUBLIC/"compound_vs_frozen.json"),reader_sha256=sha(ROOT/"scripts/run_tco_fixed_camera.py"),
          purpose="Exposed diagnostic after identifying Courtyard as the largest relative accuracy regression. Each alternate readout uses the same saved depth, supplied camera poses/intrinsics and full support. Only its depth multiplier changes. No claim that an evaluator can choose the better scale before seeing the true surface.",
          comparisons=tables,equal_room_ratios=summary,rental_compute_usd=0))


if __name__=="__main__":
    run()
