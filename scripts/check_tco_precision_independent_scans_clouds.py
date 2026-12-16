"""Independently remeasure the registered Faro study's first seed-7 pair."""
import argparse
from pathlib import Path

from check_tco_precision_fresh_clouds import (
    DISTANCE_TOLERANCE_MM, ENDPOINTS, RELATIVE_SCALE_TOLERANCE, check_site, np, o3d, require,
)
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_precision_independent_scans_v1"
MANIFEST = ROOT / "manifests" / (STUDY + ".json")
PUBLIC = ROOT / "results" / STUDY
ROSTER = PUBLIC / "fresh_packets.json"
DATA = Path("E:/ResearchData/TCO")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=DATA / "runs" / STUDY)
    parser.add_argument("--prep", type=Path, default=DATA / "preparation" / STUDY)
    parser.add_argument("--output", type=Path, default=PUBLIC / "cloud_crosscheck.json")
    args = parser.parse_args()
    plan, roster = read(MANIFEST), read(ROSTER)
    selected = [row for row in roster["rooms"] if row["site_rank"] == 1]
    require(len(selected) == 1 and selected[0]["dataset"] == "arkitscenes", "Missing locked rank-1 Faro site")
    site = check_site(selected[0], plan, sha(MANIFEST), args.scratch, args.prep)
    readouts = [record for arm in site["arms"].values() for record in arm["readouts"].values()]
    matched = sum(record["agrees"] for record in readouts)
    result = dict(study=STUDY, matches_all=matched == len(readouts) == 4,
                  compared_readouts=len(readouts), matched_readouts=matched,
                  max_absolute_endpoint_delta_mm=max(abs(row["delta"][key]) for row in readouts for key in ENDPOINTS),
                  endpoint_tolerance_mm=DISTANCE_TOLERANCE_MM, relative_scale_tolerance=RELATIVE_SCALE_TOLERANCE,
                  registration_sha256=sha(MANIFEST), roster_sha256=sha(ROSTER),
                  seed=7, role="primary", sites=[site],
                  versions=dict(numpy=np.__version__, open3d=o3d.__version__),
                  shared=["Admitted arrays and fixed locked Faro support",
                          "Open3D rigid point-to-point ICP with the registered cutoff"],
                  independent=["Input and prediction hash validation, baseline ratios and median depth ratio",
                               "NumPy unprojection and paired-point similarity fit",
                               "Open3D nearest-neighbor means in both directions"])
    seal(args.output, result)
    require(result["matches_all"], "One or more spot-check readouts exceeded the parity tolerance")


if __name__ == "__main__":
    main()
