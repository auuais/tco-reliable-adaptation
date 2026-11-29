"""Apply the newly requested tolerances to previously exposed measurements without altering their original verdict."""
from tco_final_ln_protocol import ROOT, read, seal, sha


if __name__ == "__main__":
    prior = ROOT / "results/tco_fixed_camera_cache10_v1/gpu_analysis.json"
    study = read(prior)["candidates"]
    report = {}
    for name, method in study.items():
        entries = {}
        for cohort, comparisons in method["comparisons"].items():
            entries[cohort] = {}
            for field in ("native_quality","same_rig_quality"):
                pair = comparisons[field]
                metrics = {k:{m:pair["metrics"][k][m] for m in ("ratio","percent_change","upper_95")}
                           for k in ("accuracy_mm","completeness_mm")}
                entries[cohort][field] = dict(control=pair["control"], complete_rooms=pair["complete"],
                    metrics=metrics, within_new_point_limits=all(m["ratio"] <= 1.05 for m in metrics.values()),
                    within_new_upper_limits=all(m["upper_95"] <= 1.05 for m in metrics.values()))
        report[name] = entries
    seal(ROOT / "results/tco_frontier_v1/exposed_margin_bridge.json", dict(source_sha256=sha(prior), evidence=report,
         scope="Retrospective interpretation of exposed prior GPU cohorts. Original 1%/3% study decisions remain archived. No fresh results.", rental_usd=0))
