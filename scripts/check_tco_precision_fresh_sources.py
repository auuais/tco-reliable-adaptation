"""Verify fresh physical groups, ranking, five-view windows and packet provenance on CPU."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tco_precision_fresh_sites_v1"
PUB = ROOT / "results" / STUDY
PREVIOUS = ROOT / "results/tco_cross_view_depth_policy_v1"
PREVIOUS_LOCK = ROOT / "manifests/tco_cross_view_depth_policy_v1_sites.json"
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rank(domain, group):
    return sha256(f"{STUDY}|{domain}|{group}".encode("utf-8")).hexdigest()


def site_key(domain, window):
    return window["group"] if domain == "hypersim" else window["site_group"]


def verify_source(plan, lock):
    audit_file = PUB / "source_exposure.json"
    audit = read(audit_file)
    require(lock["study"] == STUDY and lock["exposure_sha256"] == digest(audit_file) and
            lock["plan_sha256"] == digest(ROOT / plan["protocol"]), "Source lock differs from the registered plan or audit")
    require(not lock["scores_opened"] and not lock["reference_payloads_opened"], "Unexpected selection information")
    require(plan["baseline_commit"].startswith(audit["anchor"]) and
            audit["previous_depth_lock_sha256"] == digest(PREVIOUS_LOCK) and
            audit["previous_depth_audit_sha256"] == digest(PREVIOUS / "source_exposure.json"), "Historical exposure anchors")
    old = read(PREVIOUS_LOCK)
    seen_rgb = {value for domain in plan["domains"] for row in old[domain]["windows"] for value in row["rgb_sha256"]}
    chosen = {}
    for domain in plan["domains"]:
        data = lock[domain]
        windows = data["windows"]
        groups = [site_key(domain, w) for w in windows]
        excluded = set(audit["denied_hypersim_groups" if domain == "hypersim" else "denied_arkit_groups"])
        require({site_key(domain, row) for row in old[domain]["windows"]} <= excluded, "Prior physical sites missing")
        require(data["split"] == plan["source_splits"][domain] and len(windows) == len(set(groups)) == plan["sites_per_domain"],
                f"{domain} split or group count")
        require(not (excluded & set(groups)), f"{domain} previous site selected")
        require(groups == sorted(groups, key=lambda g: rank(domain, g)), f"{domain} site hash order")
        ordered = data["ordered_publisher_groups"]
        require(len(ordered) == len(set(ordered)) == data["publisher_groups"] and
                ordered == sorted(ordered, key=lambda g: rank(domain, g)), f"{domain} publisher rank")
        reasons = data["exclusions"]
        require(all(r["reason"] and ordered[r["publisher_rank"] - 1] == r["group"] for r in reasons),
                f"{domain} documented bypass ranks")
        accounted = set(groups) | {r["group"] for r in reasons}
        require(set(ordered[:windows[-1]["publisher_rank"]]) <= accounted, f"{domain} unaccounted earlier candidate")
        for ordinal, w in enumerate(windows, start=1):
            group = site_key(domain, w)
            require(ordered[w["publisher_rank"] - 1] == group and w["site_rank"] == ordinal and
                    w["site_rank_sha256"] == rank(domain, group), f"{domain}/{group} selected rank")
            frames, stride = w["frames"], w["stride"]
            require(len(frames) == len(set(frames)) == 5 and frames == sorted(frames) and
                    stride in (1, 2, 4, 8), f"{domain}/{group} invalid frame codes")
            start, end = w["start_index"], w["end_index"]
            if domain == "hypersim":
                count = w["eligible_frames"]
                baseline = w["endpoint_baseline_m"]
                require(all(b - a == stride for a, b in zip(frames, frames[1:])), "Hypersim physical frame stride")
            else:
                count = w["pose_and_intrinsics_matched_frames"]
                baseline = w["baseline_m"]
                require(end - start == 4 * stride and w["visit"] not in audit["prior_visits"], "ARKit stride or visit")
            require(0 <= start < end < count and w["central_distance_twice"] == abs(start + end - (count - 1))
                    and .05 <= baseline <= .75, f"{domain}/{group} window geometry")
            frame_hashes = set(w["rgb_sha256"])
            require(len(frame_hashes) == 5 and not seen_rgb & frame_hashes and
                    all(re.fullmatch(r"[0-9a-f]{64}", h) for h in frame_hashes), f"{domain}/{group} repeated RGB")
            seen_rgb.update(frame_hashes)
            chosen[domain, group] = w
    return chosen


def verify_packets(plan, lock_path, chosen, private_root):
    packets = read(ROOT / plan["source_packets"])
    pin = digest(lock_path)
    require(packets["source_lock_sha256"] == pin and not packets["scores_opened"] and
            packets["rental_compute_usd"] == 0, "Packet lock or budget")
    seen, inputs = set(), set()
    for room in packets["rooms"]:
        site = (room["dataset"], room["site_group"])
        require(site in chosen and site not in seen, f"Unexpected site {site}")
        w = chosen[site]
        src = w["scene"] if site[0] == "hypersim" else w["visit"]
        receipt = read(PUB / "packet_receipts" / f"{site[0]}_{src}.json")
        require(receipt["source_lock_sha256"] == pin and receipt["room"] == room and receipt["source_members_sha256"],
                f"{site} receipt")
        require(room["frames"] == w["frames"] and room["site_rank"] == w["site_rank"] and
                room["site_rank_sha256"] == w["site_rank_sha256"] and room["raster"] == plan["raster_hw"] and
                room["split"] == plan["source_splits"][site[0]], f"{site} decoded window differs")
        require(room["input_sha256"] not in inputs, f"{site} duplicate decoded input")
        for name in ("input_sha256", "reference_sha256", "input_file_sha256", "reference_file_sha256"):
            require(re.fullmatch(r"[0-9a-f]{64}", room[name]), f"{site} invalid {name}")
        if private_root is not None:
            for folder, key in (("model", "input_file_sha256"), ("reference", "reference_file_sha256")):
                require(digest(private_root / folder / (room["slug"] + ".npz")) == room[key], f"{site} private {folder} bytes")
        seen.add(site)
        inputs.add(room["input_sha256"])
    require(seen == set(chosen), "Incomplete or extra packet group")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-only", action="store_true")
    parser.add_argument("--private-root", type=Path, help="Optionally hash locally available input and reference NPZs")
    args = parser.parse_args()
    plan = read(MANIFEST)
    lock_path = ROOT / plan["site_lock"]
    chosen = verify_source(plan, read(lock_path))
    if not args.sources_only:
        verify_packets(plan, lock_path, chosen, args.private_root)
    print(f"Verified {len(chosen)} fresh site groups and {5 * len(chosen)} locked RGB frames")


if __name__ == "__main__":
    main()
