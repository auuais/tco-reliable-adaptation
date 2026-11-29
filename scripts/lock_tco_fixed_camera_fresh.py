"""Lock the exposed nominee, then enroll six disjoint ARKitScenes Validation visits."""
import argparse
import json
from pathlib import Path
import random
from unittest.mock import patch
from urllib.error import HTTPError

from lock_tco_fixed_camera import MANIFEST, PUBLIC, STUDY
from tco_final_ln_protocol import ROOT, read, seal, sha

FRESH_PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
FRESH = ROOT / "manifests" / (STUDY + "_fresh.json")
NOMINEE = PUBLIC / "fresh_nominee.json"
OLD = ROOT / "results/tco_final_global_layernorm_v1"
TRACK = ROOT / "results/tco_two_track_v1"
SEEDS = [7, 77, 777]
EXCLUDED = {369706, 381644, 381649, 381658, 381868, 381872, 381875}
RECIPE = {"Fixed10/supplied", "Cache10/supplied"}
ORDER_SEED = 202611291


def choose(report):
    selected = report["selected"]
    if selected is None:
        return None
    if selected not in RECIPE:
        raise ValueError("Unexpected selected endpoint")
    entry = report["candidates"][selected]
    if (not entry["exposed_point_pass"] or not entry["ranking_inputs_complete"]
            or set(entry["gates"]) != {"development", "stress", "office"}
            or not all(check["passed"] for cohort in entry["gates"].values() for check in cohort.values())):
        raise ValueError("Selected method did not clear the prespecified exposed gates")
    steps = entry["time_match"]["selected_steps"]
    if not report["time_matched_baseline_available"] or steps not in (4, 5):
        raise ValueError("Matched ordinary control unavailable")
    return selected, f"Full{steps}"


def nominate():
    from prepare_tco_final_ln_arkit import METADATA_SHA, REVISION
    from report_tco_fixed_camera_cache import gpu_analysis

    analysis_path = PUBLIC / "gpu_analysis.json"
    rows_path = PUBLIC / "gpu_rows.json"
    qualification_path = PUBLIC / "gpu_qualification.json"
    plan, report, rows, qual = map(read, (MANIFEST, analysis_path, rows_path, qualification_path))
    registration = sha(MANIFEST)
    if (report["study"] != STUDY or rows["study"] != STUDY
            or any(obj["registration_sha256"] != registration for obj in (report, rows, qual))
            or report["score_file_sha256"] != sha(rows_path) or not qual["passed"]
            or report["rental_compute_usd"] != 0 or rows["rental_compute_usd"] != 0):
        raise ValueError("Exposed evidence or qualification is inconsistent")
    replay = json.loads(json.dumps(gpu_analysis(plan, rows), allow_nan=False))
    if any(report.get(key) != value for key, value in replay.items()):
        raise ValueError("Recorded exposed analysis failed independent replay")
    decision = choose(report)
    if decision is None:
        if NOMINEE.exists() or FRESH.exists():
            raise ValueError("A prior nomination contradicts the replayed decision")
        print("No method met the exposed gates. No ARKitScenes intake.")
        return
    nominated, control = decision
    prior_teachers = read(TRACK / "arkit_teacher_inputs.json")["rooms"]
    teacher_visits = {r["visit"] for r in prior_teachers}
    if len(prior_teachers) != 6 or len(teacher_visits) != 6:
        raise ValueError("Incomplete teacher exposure ledger")
    evaluation = plan["evaluation"]["fresh_if_eligible"]
    if evaluation["visits"] != 6 or evaluation["seeds"] != SEEDS:
        raise ValueError("Fresh evaluation policy differs")
    design = dict(visits=6, split="Validation", seeds=SEEDS, frozen_seed=SEEDS[0], order_seed=ORDER_SEED,
                  explicit_excluded_visits=sorted(EXCLUDED | teacher_visits), model_inputs=["images","extrs","intrs"],
                  reference_inputs=["pointclouds","valid_mask"], allowed_window_selection="availability, timestamps and poses")
    seal(NOMINEE, dict(study=STUDY, selected=nominated, time_matched_arm=control,
         registration_sha256=registration, score_file_sha256=sha(rows_path), analysis_sha256=sha(analysis_path),
         qualification_sha256=sha(qualification_path), source_revision=REVISION, split_sha256=METADATA_SHA,
         historical_metadata_sha256=read(TRACK/"arkit_teacher_intake.json")["public_metadata_sha256"],
         intake_helper_sha256=sha(Path(__file__)), teacher_inputs_sha256=sha(TRACK/"arkit_teacher_inputs.json"),
         design=design, rental_compute_usd=0))
    print("Locked", nominated, "and", control, "at", NOMINEE)


def job_list(rooms, candidate, time_match):
    if candidate not in RECIPE or time_match not in {"Full4", "Full5"}:
        raise ValueError("Unknown fresh candidate or time control")
    if (len(rooms) != 6 or any(r["split"] != "Validation" or len(set(r["frames"])) != 5 for r in rooms)
            or any(len({r[k] for r in rooms}) != 6 for k in ("visit", "site_group", "input_sha256", "slug"))):
        raise ValueError("Need six distinct five-view Validation windows and identified sites")
    rng = random.Random(ORDER_SEED)
    step_counts = dict(Full10=10, Cache10=10, Fixed10=10, ZERO=0, Full4=4, Full5=5)
    jobs = []
    for row in rooms:
        for seed in SEEDS:
            arms = ["Full10", "Cache10", time_match]
            if candidate == "Fixed10/supplied":
                arms.append("Fixed10")
            if seed == SEEDS[0]:
                arms.append("ZERO")
            rng.shuffle(arms)
            for arm in arms:
                jobs.append(dict(row, id=f'fresh_{row["slug"]}_{seed}_{arm}', seed=seed, arm=arm,
                            steps=step_counts[arm], profile="clean", phase="fresh", cohort="fresh", batch="fresh"))
    return jobs


def frame_hashes(raw):
    hashes = {value for name, value in raw["source_sha256"].items() if "/lowres_wide/" in "/" + name}
    if len(hashes) != 5:
        raise ValueError("Expected five unique source RGB hashes")
    return hashes


def delivered():
    rows = [read(OLD / "arkit_training_input.json")["scene"]]
    rows.extend(read(p)["scene"] for p in sorted(OLD.glob("arkit_validation_*.json")))
    teachers = read(TRACK / "arkit_teacher_inputs.json")["rooms"]
    for room in teachers:
        detail = read(TRACK / f'arkit_teacher_{room["visit"]}.json')
        if detail["input_sha256"] != room["input_sha256"] or detail["scene"] != room["room"]:
            raise ValueError("Prior teacher record changed")
        rows.append(detail)
    if {r["visit"] for r in rows} != EXCLUDED | {r["visit"] for r in teachers}:
        raise ValueError("Previous ARKitScenes stimulus receipts are missing or changed")
    return rows


def verify_packets(rooms):
    for row in rooms:
        for folder, key in (("model","input_file_sha256"), ("reference","reference_file_sha256")):
            if sha(FRESH_PREP / folder / (row["slug"] + ".npz")) != row[key]:
                raise ValueError("Locked fresh packet differs: " + row["room"])


def prepare():
    import prepare_tco_final_ln_arkit as arkit
    from lock_tco_final_ln_replication import discover, number, previous_exposure, ranked_visits, site_groups
    from lock_tco_two_track_arkit import compact, overlap_diagnostic, split_index

    if not NOMINEE.is_file():
        raise ValueError("Lock a qualifying exposed nominee before any fresh metadata or assets")
    nominee = read(NOMINEE)
    pinned = {"registration_sha256": MANIFEST, "analysis_sha256": PUBLIC / "gpu_analysis.json",
              "qualification_sha256": PUBLIC / "gpu_qualification.json", "score_file_sha256": PUBLIC / "gpu_rows.json",
              "teacher_inputs_sha256": TRACK / "arkit_teacher_inputs.json", "intake_helper_sha256": Path(__file__)}
    if (any(sha(path) != nominee[key] for key, path in pinned.items())
            or choose(read(PUBLIC / "gpu_analysis.json")) != (nominee["selected"], nominee["time_matched_arm"])
            or nominee["source_revision"] != arkit.REVISION or nominee["split_sha256"] != arkit.METADATA_SHA):
        raise ValueError("Nomination or data revision changed")
    if FRESH.is_file():
        locked = read(FRESH)
        if (locked["nominee_sha256"] != sha(NOMINEE) or
                locked["jobs"] != job_list(locked["rooms"], nominee["selected"], nominee["time_matched_arm"])):
            raise ValueError("Fresh lock disagrees with nominee or protocol")
        verify_packets(locked["rooms"])
        print("Verified six-visit lock", sha(FRESH))
        return

    splits, assets, laser, missing, hashes = discover()
    if hashes != nominee["historical_metadata_sha256"] or hashes["splits"] != arkit.METADATA_SHA:
        raise ValueError("Publisher metadata differs from the registered revision")
    allowed = split_index(splits)
    sites = site_groups(assets, laser)
    metadata = {number(r["video_id"]): number(r["visit_id"]) for r in assets}
    visits = ranked_visits(splits)
    # Persist the pre-intake exposure audit before constructing a single new packet.
    exposure_path = PUBLIC / "fresh_exposure.json"
    if not exposure_path.exists():
        _, sources = previous_exposure(splits)
        extra = {v for r in sources for v in r["visits"]}
        seal(exposure_path, dict(nominee_sha256=sha(NOMINEE), sources=sources,
             excluded_visits=sorted(extra | set(nominee["design"]["explicit_excluded_visits"]))))
    audit = read(exposure_path)
    if audit["nominee_sha256"] != sha(NOMINEE):
        raise ValueError("Previous exposure snapshot used another gate")
    denied = {sites.get(v, v) for v in audit["excluded_visits"]}
    historical = delivered()
    seen_rgb = {value for row in historical for value in frame_hashes(row)}
    packets = {row["input_sha256"] for row in historical}
    rooms, exclusions, records = [], [], {}

    def membership(fold, visit, video):
        if fold != "Validation" or allowed.get(video) != (visit, fold):
            raise ValueError("Video or visit disagrees with the pinned Validation split")

    with patch.object(arkit, "fetch_membership", membership), patch.object(arkit, "adjacency", overlap_diagnostic(arkit.adjacency)):
        for visit, videos in visits:
            group = sites.get(visit, visit)
            if group in denied:
                exclusions.append(dict(visit=visit, site_group=group, reason="prior exposure or shared site/laser scan"))
                continue
            for video in videos:
                if video in missing or metadata.get(video) != visit:
                    exclusions.append(dict(visit=visit, video=video, reason="publisher availability or membership"))
                    continue
                membership("Validation", visit, video)
                try:
                    raw = arkit.build(arkit.DATA_ROOT, "Validation", visit, video, FRESH_PREP)
                except HTTPError as exc:
                    if exc.code not in (404, 410):
                        raise
                    exclusions.append(dict(visit=visit, video=video, reason=f"publisher HTTP {exc.code}"))
                    continue
                except ValueError as exc:
                    if str(exc) not in {"No five-view window from the registered time/pose rules", "Missing registered public asset"}:
                        raise
                    exclusions.append(dict(visit=visit, video=video, reason=str(exc)))
                    continue
                rgb = frame_hashes(raw)
                if rgb & seen_rgb or raw["input_sha256"] in packets:
                    exclusions.append(dict(visit=visit, video=video, reason="duplicate model input or RGB"))
                    continue
                path = PUBLIC / f"fresh_arkit_{visit}.json"
                seal(path, raw)
                records[str(visit)] = sha(path)
                rooms.append(compact(raw, group))
                seen_rgb.update(rgb)
                packets.add(raw["input_sha256"])
                denied.add(group)
                break
            if len(rooms) == 6:
                break
    if len(rooms) != 6:
        seal(PUBLIC / "fresh_intake_shortfall.json", dict(nominee_sha256=sha(NOMINEE), rooms=rooms,
             ranked_visits=len(visits), exclusions=exclusions, rental_compute_usd=0))
        raise ValueError(f"Validation roster exhausted with {len(rooms)} viable visits")
    verify_packets(rooms)
    seal(FRESH, dict(study=STUDY, stage="fresh", dataset="arkitscenes", split="Validation",
         registration_sha256=sha(MANIFEST), nominee_sha256=sha(NOMINEE), selected=nominee["selected"],
         time_matched_arm=nominee["time_matched_arm"], source_revision=arkit.REVISION,
         public_metadata_sha256=hashes, exposure_sha256=sha(exposure_path), ranked_visits=len(visits),
         exclusions=exclusions, room_record_sha256=records, seeds=SEEDS, rooms=rooms,
         jobs=job_list(rooms, nominee["selected"], nominee["time_matched_arm"]), rental_compute_usd=0))
    print("Locked six fresh visits", sha(FRESH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("nominate", "prepare"))
    args = parser.parse_args()
    (nominate if args.stage == "nominate" else prepare)()
