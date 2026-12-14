"""Verify the published frozen decisions, source lock, repeat selection and paired report on CPU."""

from collections import Counter
from datetime import datetime
from math import isclose
from statistics import median

from report_tco_cross_view_depth_policy import PUBLIC, ROOT, analyze, digest, read, verified_rows


def equivalent(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            equivalent(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            equivalent(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, float):
        return isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10)
    return actual == expected


def verify_sources():
    reg = read(ROOT / "manifests/tco_cross_view_depth_policy_v1.json")
    lock = read(ROOT / reg["source_manifest"])
    audit = read(PUBLIC / "source_exposure.json")
    cut = read(ROOT / reg["threshold"])
    assert digest(ROOT / reg["plan"]) == lock["plan_sha256"]
    assert digest(PUBLIC / "source_exposure.json") == lock["exposure_sha256"]
    assert all(digest(ROOT / path) == pin for path, pin in cut["sources_sha256"].items())
    supported = [s for s in cut["sites"] if not s["camera_adapt"] and s["depth"]["score"] is not None]
    threshold = median(s["depth"]["score"] for s in supported) if len(supported) >= 2 else reg["depth_fallback_threshold"]
    assert len(cut["sites"]) == 6 and cut["depth_threshold"] == threshold
    old = read(ROOT / "results/tco_camera_reliability_v1/policy/fresh_exposure.json")
    assert set(old["arkit_visits"]) <= set(audit["prior_visits"])
    all_images = []
    for dataset, count in reg["sites"].items():
        windows = lock[dataset]["windows"]
        assert len(windows) == count
        if dataset == "hypersim":
            groups = [w["group"] for w in windows]
            assert set(groups).isdisjoint(audit["denied_hypersim_groups"])
        else:
            groups = [w["site_group"] for w in windows]
            assert set(groups).isdisjoint(audit["denied_arkit_groups"])
            assert {w["visit"] for w in windows}.isdisjoint(audit["prior_visits"])
        assert len(set(groups)) == count
        for window in windows:
            assert len(set(window["frames"])) == len(window["rgb_sha256"]) == reg["views"]
            all_images.extend(window["rgb_sha256"])
    assert len(set(all_images)) == len(all_images)
    return reg, lock


def main():
    reg, lock = verify_sources()
    roster, rows = verified_rows()
    assert len(roster) == len(rows) == sum(reg["sites"].values())
    assert Counter(r["dataset"] for r in roster) == reg["sites"]
    assert read(ROOT / reg["packets"])["source_lock_sha256"] == digest(ROOT / reg["source_manifest"])
    locked = lock["hypersim"]["windows"] + lock["arkitscenes"]["windows"]
    for packet, window in zip(roster, locked):
        assert packet["frames"] == window["frames"] and packet["raster"] == reg["raster_hw"]
        assert packet["site_group"] == window.get("group", window.get("site_group"))
    assert equivalent(read(PUBLIC / "summary.json"), analyze(roster, rows))
    res = read(PUBLIC / "resources.json")
    assert res["rental_spend_usd"] == 0 and res["device"] == "NVIDIA GeForce RTX 3080"
    assert all(digest(PUBLIC / k) == v for k, v in res["evidence_sha256"]["records"].items())
    assert res["evidence_sha256"]["report_code"] == digest(ROOT / "scripts/report_tco_cross_view_depth_cost.py")
    repeats = [r["slug"] for r in rows if not r["signal"]["camera_adapt"]][:2]
    assert res["repeats"]["sites"] == repeats
    assert {p.stem for p in (PUBLIC / "repeat_cells").glob("*.json")} == set(repeats)
    for row in rows:
        slug = row["slug"]
        decided = datetime.fromisoformat(row["decided_at_utc"])
        assert decided < datetime.fromisoformat(row["scored_at_utc"])
        attempts = [a for a in res["attempts"] if a["site"] == slug and a["method"] == "TCO40"]
        assert attempts and all(decided <= datetime.fromisoformat(a["started_at_utc"]) for a in attempts)
        if slug in repeats:
            repeat = read(PUBLIC / "repeat_cells" / (slug + ".json"))
            assert repeat["primary_score_sha256"] == digest(PUBLIC / "cells" / (slug + ".json"))
            assert repeat["adapted"]["terminal_sha256"] != row["adapted"]["terminal_sha256"]
    print(f"Verified {len(rows)} locked five-view sites and {len(repeats)} independent repeats.")


if __name__ == "__main__":
    main()
