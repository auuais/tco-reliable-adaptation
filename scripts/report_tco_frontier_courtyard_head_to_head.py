"""Match ordinary and optimized Courtyard results under both choices of depth scale."""
import argparse
from statistics import median

from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_stage1_gpu import PUBLIC, SEEDS


BASE = ROOT / "reports/tco_frontier_v1"
ARMS = {"Full10":("stage1_gpu","g"), "PackedStorage10":("depth_storage","ds")}
READOUTS = {"final":"supplied", "starting":"shared_s0"}


def receipts(seed):
    out = {}
    for arm, (folder, prefix) in ARMS.items():
        name = f"{prefix}_courtyard_{seed}_{arm}"
        directory = BASE / folder / "cases" / name
        terminals = [p for p in directory.glob("attempt*/terminal.json") if read(p)["status"] == "completed"]
        terminal, = terminals
        file = terminal.parent / "model/complete.json"
        r = read(file)
        if (read(terminal)["complete_sha256"] != sha(file) or r["id"] != name or r["arm"] != arm or r["seed"] != seed
                or r["completed_adam_updates"] != 10 or r["active_counts"] != [384]*10 or r["diagnostic_camera_calls"] != 0
                or r["provided_renderer_calls"] != 0 or r["rental_compute_usd"] != 0 or r["room"] != "courtyard"
                or r["runtime"]["gpu"] != "NVIDIA GeForce RTX 3080"):
            raise ValueError("Wrong method, hardware, optimizer scope or evidence")
        out[arm] = (r, sha(file))
    control, candidate = [out[arm][0] for arm in ARMS]
    if any(control[k] != candidate[k] for k in ("input_sha256","reference_sha256","view_permutations",
            "frames","raster_shape","cap_bytes","lora_lr","camera_head_calls","rank","alpha")):
        raise ValueError("Unmatched ten-update Courtyard pair")
    return out


def timing():
    rows = []
    for seed in SEEDS:
        methods = {}
        for arm, (r, digest) in receipts(seed).items():
            common = r["shared_model_seconds"]
            if abs(r["supplied_readout_seconds"] + common - r["supplied_scene_seconds"]) > 1e-8:
                raise ValueError("Invalid shared timing boundary")
            methods[arm] = dict(model_receipt_sha256=digest, final_seconds=r["supplied_scene_seconds"],
                                starting_estimated_seconds=common+r["diagnostic_seconds"],
                                allocation_retries=r["allocation_retries"], final_peak_live_mib=r["supplied_peak_allocated"]/2**20)
        rows.append(dict(seed=seed, methods=methods))
    summary = {arm:{k:median(r["methods"][arm][k] for r in rows)
                    for k in ("final_seconds","starting_estimated_seconds","final_peak_live_mib")} for arm in ARMS}
    ordinary, optimized = [summary[a] for a in ARMS]
    changes = {k:ordinary[k]/optimized[k] for k in ("final_seconds", "starting_estimated_seconds")}
    return dict(rows=rows, room="courtyard", seeds=list(SEEDS), medians=summary, speedup_same_readout=changes,
                final_peak_live_saving_fraction=1-optimized["final_peak_live_mib"]/ordinary["final_peak_live_mib"],
                definition="Five identical input views and ten actual updates on the local 3080 in every pair. Scene times include model placement, adaptation and the supplied-camera cloud. Checkpoint loading and truth scoring are excluded. The restored-scale estimate uses the common model time and its separately synchronized diagnostic branch, always timed after the final-scale output. Peak live memory applies to the registered final-scale path only.", rental_compute_usd=0)


def surfaces():
    available = {arm:read(PUBLIC / folder / "gpu_rows.json")["rows"] for arm,(folder, _) in ARMS.items()}
    cases = []
    for seed in SEEDS:
        methods = {}
        supports = set()
        for arm, (r, digest) in receipts(seed).items():
            result = {}
            for output, key in READOUTS.items():
                row, = [v for v in available[arm] if v["id"] == r["id"] and v["readout"] == key and v["status"] == "completed"]
                if (row["model_receipt_sha256"] != digest or row["readouts_sha256"] != r["readouts_sha256"]
                        or row["view_permutations"] != r["view_permutations"]):
                    raise ValueError("Different model trace or output receipt")
                supports.add((row["valid_points"], row["emitted_points"], row["protocol"]))
                result[output] = {k:row[k] for k in ("accuracy_mm","completeness_mm","score_sha256")}
            methods[arm] = result
        if len(supports) != 1:
            raise ValueError("Unmatched surface support or geometry protocol")
        cases.append(dict(seed=seed, methods=methods))
    summary = {a:{o:{k:median(c["methods"][a][o][k] for c in cases) for k in ("accuracy_mm","completeness_mm")}
                  for o in READOUTS} for a in ARMS}
    return dict(rows=cases, medians=summary, timing_sha256=sha(PUBLIC / "scale_choice/courtyard_standard_timing.json"),
                scope="Three seeds in one exposed room. Calibrated point clouds use the same supplied positions, orientations and intrinsics under both scale choices.", rental_compute_usd=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("timing","surfaces"))
    stage = parser.parse_args().stage
    result = timing() if stage == "timing" else surfaces()
    seal(PUBLIC / "scale_choice" / f"courtyard_standard_{stage}.json", result)
    print(result["medians"])
