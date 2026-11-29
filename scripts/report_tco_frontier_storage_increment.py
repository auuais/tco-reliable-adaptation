"""Isolate the measured extra benefit of source-view activation storage over packing alone."""
import json
import math
import subprocess

from lock_tco_frontier_confirmation import git_snapshot, index_rows
from report_tco_fixed_camera_cache import comparison
from report_tco_frontier_confirmation import independent_bounds
from tco_frontier_completion import ROOT, SOURCES, committed, first, need, read, seal, sha


OUTPUT = first.PUBLIC / "depth_storage/incremental_three_seed.json"
ARMS = ("PackedStorage10","PackedDirect10")
METRICS = ("accuracy_mm","completeness_mm","scene_seconds","peak_allocated_bytes")


def run():
    prior = read(OUTPUT)["snapshots"] if OUTPUT.exists() else {}
    index, sources = {}, {}
    for arm in ARMS:
        registry, _, public, _ = SOURCES[arm]
        path = public / "gpu_rows.json"
        key = path.relative_to(ROOT).as_posix()
        if prior:
            snap = git_snapshot(key,prior[arm]["sha256"],prior[arm]["commit"])
            need(snap == prior[arm], "A frozen source release changed")
        else:
            committed(path,registry)
            snap = git_snapshot(key,sha(path))
        release = json.loads(subprocess.check_output(["git","cat-file","blob",snap["blob"]],cwd=ROOT))
        need(release["registration_sha256"] == sha(registry), "Wrong GPU scoring release")
        sources[arm] = snap
        index_rows(read(registry),release,index)
    selected, control = [a+"/supplied" for a in ARMS]
    sites = sorted({k[0] for k in index if k[1] in (selected,control)})
    need(len(sites) == 5, "Need five development rooms")
    pairs = []
    for site in sites:
        for seed in first.SEEDS:
            a,b = [index.get((site,ep,seed)) for ep in (selected,control)]
            need(a and b, f"Wait for the two published surfaces for {site}/{seed}")
            need(all(a[k] == b[k] for k in ("protocol","input_sha256","reference_sha256","frames","view_permutations",
                     "valid_points","emitted_points","steps")), "Unmatched output or renderer scheduling")
            pairs.append(dict(site=site,seed=seed,allocation_retries={a["arm"]:a["allocation_retries"],b["arm"]:b["allocation_retries"]},
                              peak_mib_saved=(b["peak_allocated_bytes"]-a["peak_allocated_bytes"])/2**20,
                              scene_seconds_saved=b["scene_seconds"]-a["scene_seconds"],scores=[a["score_sha256"],b["score_sha256"]]))
    results = {}
    for dataset in ("all", "7scenes", "eth3d"):
        rooms = {s:list(first.SEEDS) for s in sites if dataset == "all" or s.split("/")[0] == dataset}
        result = comparison(index,rooms,selected,control,METRICS)
        need(result["complete_coverage"],"Every registered seed is needed for this incremental analysis")
        cross = independent_bounds(index,rooms,selected,control,METRICS,10000)
        for k in METRICS:
            need(math.isclose(cross[k]["point"],result["metrics"][k]["ratio"],rel_tol=1e-12)
                 and math.isclose(cross[k]["upper"],result["metrics"][k]["upper_95"],rel_tol=1e-12),
                 "Independent bootstrap arithmetic disagrees")
        results[dataset] = result
    output = dict(comparisons=results, pairs=pairs, snapshots=sources, rental_compute_usd=0,
                  scope="Incremental exposed ablation. Both methods pack identical frozen projections and train all 384 adapter tensors for ten updates. PackedStorage10 additionally saves source-view depth-head activations with checked fallback. Times have matched logical boundaries, but different launch windows; only storage had a mandatory quiet-CPU receipt at every launch. A standalone speed attribution requires a randomized quiet comparison. Site-seed bootstrap bounds are descriptive on these five development rooms. The full standard-TCO and independent-site comparisons retain their own gates.")
    seal(OUTPUT,output)
    for k,r in results["all"]["metrics"].items():
        print(k,r["ratio"],r["upper_95"])


if __name__ == "__main__":
    run()
