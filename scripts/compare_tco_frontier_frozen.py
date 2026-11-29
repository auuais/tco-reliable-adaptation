"""Match the five exposed pilots to the existing frozen VGGT surface-control evidence."""
import json
from statistics import mean
import subprocess

from tco_final_ln_protocol import ROOT, seal, sha


REV = "02fe3bd"
RESULT = ROOT/"results/tco_frontier_v1"
METRICS = ("accuracy_mm","completeness_mm")
ROOMS = ("office/seq-02","chess/seq-03","fire/seq-03","courtyard","electro")


def historical(path):
    return json.loads(subprocess.check_output(["git","show",REV+":"+path],cwd=ROOT))


def compare():
    archive=historical("results/tco_fixed_camera_cache10_v1/archive_rows.json")
    if archive["scorer_sha256"]!=sha(ROOT/"scripts/run_experiment.py"):
        raise ValueError("Upstream surface evaluator differs from the previous reference")
    observations={}
    for family in ("stage1_gpu","projection","depth_storage"):
        data=historical(f"results/tco_frontier_v1/{family}/gpu_rows.json")
        for row in data["rows"]:
            if (row["status"]=="completed" and row["seed"]==17 and row["steps"]==10 and row["readout"]=="supplied"
                    and row["arm"] in ("Full10","PackedDirect10","PackedStorage10")):
                if row["protocol"]!="upstream_Umeyama_then_rigid_ICP_0.1m_then_nearest_neighbor":
                    raise ValueError("Unexpected scoring protocol")
                key=(row["room"],row["arm"])
                if key in observations:
                    raise ValueError("Duplicate adapted trial")
                observations[key]=row
    table={}
    for room in ROOMS:
        controls=[r for r in archive["rows"] if r["room"]==room and r["registry"].startswith("historical")
                  and r["status"]=="completed" and r["steps"]==0 and r["arm"]=="ZERO"]
        if len(controls)!=3 or len({r["scores"]["supplied"]["point_sha256"] for r in controls})!=1:
            raise ValueError("Frozen ground-truth comparison requires one identical predicted cloud")
        z=controls[0]
        ref=z["scores"]["supplied"]
        if any(abs(ref[k]-r["scores"]["supplied"][k])>1e-4 for r in controls for k in METRICS):
            raise ValueError("Different score for the unchanged frozen point cloud")
        arms={}
        for a in ("Full10","PackedDirect10","PackedStorage10"):
            r=observations.get((room,a))
            if not r:
                continue
            if (any(z[k]!=r[k] for k in ("input_sha256","reference_sha256","frames","dataset")) or
                    any(ref[k]!=r[k] for k in ("valid_points","emitted_points"))):
                raise ValueError("Unpaired frozen geometry, frame list or evaluation support")
            arms[a]=dict(mm={k:r[k] for k in METRICS},ratio={k:r[k]/ref[k] for k in METRICS},case_id=r["id"])
        table[room]=dict(frozen_mm={k:ref[k] for k in METRICS},frozen_point_sha256=ref["point_sha256"],
             frozen_source_file_sha256=z["source_file_sha256"],input_sha256=z["input_sha256"],
             reference_sha256=z["reference_sha256"],valid_points=ref["valid_points"],arms=arms)
    groups={}
    for arm,rooms in (("Full10",ROOMS),("PackedDirect10",ROOMS),("PackedStorage10",("office/seq-02","courtyard"))):
        rows=[table[r]["arms"][arm]["ratio"] for r in rooms]
        groups[arm]=dict(rooms=list(rooms),ratio={k:mean(row[k] for row in rows) for k in METRICS},
                         better_on_both=sum(all(row[k]<1 for k in METRICS) for row in rows))
    anchor=subprocess.check_output(["git","rev-parse",REV],cwd=ROOT,text=True).strip()
    seal(RESULT/"frozen_five_room_pilot.json",dict(source_commit=anchor,scorer_sha256=archive["scorer_sha256"],
         groups=groups,by_room=table,rental_usd=0,
         scope="Descriptive exposed seed-17 adaptations against historical frozen VGGT. Same five frames, supplied-camera readout, reference hash, surface evaluator, and pixel support. No cold-start or speed comparison to VGGT; the primary equal-step comparator remains ordinary TCO."))
    for arm,g in groups.items():
        print(arm,g)


if __name__=="__main__":
    compare()
