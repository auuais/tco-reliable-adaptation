"""Verify the released camera-reliability panels using public files and the standard library."""

from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parents[1] / "results" / "tco_camera_reliability_v1"


def read(name):
    return json.loads((RESULTS / name).read_bytes())


def verify_cells(summary, folder, count):
    files = {path.name: path for path in (RESULTS / folder).glob("*.json")}
    hashes = summary["cell_sha256"]
    if len(files) != count or files.keys() != hashes.keys():
        raise ValueError(f"Incomplete or extra cells in {folder}")
    for name, path in files.items():
        if sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Score receipt changed in {path}")


def main():
    recovery = read("recovery/results.json")
    expected = {("earlier", "TCO10"): 7, ("earlier", "TCO40"): 3, ("fresh", "TCO40"): 1}
    actual = {(r["cohort"], r["method"]): r["primary_completed"] for r in recovery["coverage"]}
    if actual != expected or any(r["scored_after_supplement"] != 12 for r in recovery["coverage"]):
        raise ValueError("Standard-resolution cohort coverage differs from registration")
    sweep = read("resolution/results.json")
    bicubic = {r["raster"]: r["scored"] for r in sweep["summary"] if r["source"] == "resolution"}
    if bicubic != dict.fromkeys(("224x294", "266x350", "308x406", "350x462", "392x518"), 12):
        raise ValueError("Incomplete resolution sweep")
    aspect = read("aspect_transfer/results.json")["coverage"]
    if {k: v["paired"] for k, v in aspect.items()} != {
        "earlier_low": 12, "fresh_standard": 12, "heldout": 6, "fresh_standard_anchor": 1
    }:
        raise ValueError("Aspect transfer panels incomplete")
    noise = read("noise/summary.json")
    verify_cells(noise, "noise/cells", 28)
    if (noise["completed"], noise["clean_anchors"], read("noise/clean_repeat_summary.json")["count"]) != (24, 4, 4):
        raise ValueError("Noise or clean-repeat panel incomplete")
    policy = read("policy/summary.json")
    verify_cells(policy, "policy/cells", 6)
    rows = policy["rows"]
    roster = {(d, w) for d, windows in policy["exact_roster_slugs"].items() for w in windows}
    observed = {(r["dataset"], r["id"]) for r in rows}
    groups = {(r["dataset"], r["site_group"]) for r in rows}
    if observed != roster or len(groups) != 6 or Counter(r["dataset"] for r in rows) != {"arkitscenes": 3, "hypersim": 3}:
        raise ValueError("Held-out sites differ from the registered 3+3 panel")
    for r in rows:
        chosen = "TCO40SuppliedFocal" if r["adapt"] else "FrozenSupplied"
        if r["scores"]["Policy"] != r["scores"][chosen]:
            raise ValueError(f"Decision and selected geometry disagree on {r['id']}")
    for m in ("accuracy_mm", "completeness_mm"):
        paired = mean(100 * (r["scores"]["Policy"][m] / r["scores"]["TCO40SuppliedFocal"][m] - 1) for r in rows)
        if not isclose(paired, policy["total"]["Policy"]["relative_vs_adapted"][m], abs_tol=1e-8):
            raise ValueError(f"Paired policy comparison disagrees on {m}")
    cost = read("recovery/rental.json")
    if cost["session_credit_decrease_usd_at_displayed_precision"] > cost["authorized_session_ceiling_usd"] or cost["post_stop_displayed_usd_per_hour"] != 0:
        raise ValueError("Rental accounting exceeds the session limit or still shows an hourly charge")
    print("Verified recovery, resolution, aspect, camera perturbations, held-out selection and rental accounting.")


if __name__ == "__main__":
    main()
