"""Run the alternate Courtyard view context with the unchanged full-scope forty-update worker."""
import argparse
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import run_tco_frontier_40step as original
import run_tco_frontier_40step_amended as timed
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_frontier_connected_context_v1"
REGISTER = ROOT / "manifests/tco_frontier_connected_40step_jobs.json"
PRIVATE = original.PRIVATE.parent / "connected_context"
PUBLIC = original.PUBLIC.parent / "connected_context"
PREP = PRIVATE / "packets"
ROSTER = PUBLIC / "packets.json"
SELECTION = ROOT / "manifests/tco_view_bridge_selection_v1.json"
WORKER = original.WORKER
SEEDS = (17, 117)
EXPECTED_FRAMES = [0, 15, 20, 33, 35]
COMMON_FRAMES = [0, 15, 20]


def paired_jobs(reg, packet):
    rows = [j for j in reg["jobs"] if j["room"] == "courtyard" and j["seed"] in SEEDS]
    expected_order = [(17, "Full40"), (17, "PackedStorage40"), (117, "PackedStorage40"), (117, "Full40")]
    if [(j["seed"], j["arm"]) for j in rows] != expected_order:
        raise ValueError("Original matched arms, seeds or order differ")
    if (packet["dataset"] != "eth3d" or packet["room"] != "courtyard" or packet["frames"] != EXPECTED_FRAMES or
            sorted(set(rows[0]["frames"]) & set(packet["frames"])) != COMMON_FRAMES or
            packet["raster"] != rows[0]["raster"] or packet["input_sha256"] == rows[0]["input_sha256"]):
        raise ValueError("New Courtyard context differs from the selected five views or their original three-view intersection")
    jobs = []
    for parent in rows:
        j = dict(parent)
        del j["original_10_id"]
        j.update({k: packet[k] for k in ("slug", "frames", "raster", "input_sha256", "input_file_sha256",
                                         "reference_sha256", "reference_file_sha256")})
        j.update(id=f"connected_courtyard_{parent['seed']}_{parent['arm']}", original_context_id=parent["id"],
                 cohort="exposed_connected_context", common_frames=COMMON_FRAMES)
        jobs.append(j)
    return jobs


def registration():
    reg, _ = timed.verified_policy()
    original.committed(SELECTION, ROSTER)
    roster = read(ROSTER)
    if roster["selection_sha256"] != sha(SELECTION):
        raise ValueError("The signed packets came from a different connected-view selection")
    packet, = [room for room in roster["rooms"] if room["slug"] == "courtyard_bridge"]
    jobs = paired_jobs(reg, packet)
    selection = read(SELECTION)
    order = [dict(arm=j["arm"], id=j["id"], original_id=j["original_context_id"], seed=j["seed"]) for j in jobs]
    if (selection["arm_order"] != order or selection["original_registration_sha256"] != sha(original.REGISTER) or
            selection["frames"] != packet["frames"] or selection["shared_frames"] != COMMON_FRAMES):
        raise ValueError("The original comparison, shared frames or arm order differ from the prospective selection")
    model = PREP / "model" / (packet["slug"] + ".npz")
    if sha(model) != packet["input_file_sha256"]:
        raise ValueError("Private model packet differs from the published input roster")
    with ZipFile(model) as archive:
        if sorted(archive.namelist()) != ["extrs.npy", "images.npy", "intrs.npy"]:
            raise ValueError("The GPU packet must contain only five-view RGB and camera priors")
    extra = (SELECTION, ROSTER, timed.POLICY, Path(timed.__file__), Path(__file__))
    pins = dict(reg["pins"], **{p.relative_to(ROOT).as_posix(): sha(p) for p in extra})
    return dict(study=STUDY, jobs=jobs, pins=pins, runtime=reg["runtime"], arms=list(original.ARMS),
                rooms=["courtyard"], seeds=list(SEEDS), packet_roster_sha256=sha(ROSTER),
                original_40step_registration_sha256=sha(original.REGISTER), deadline_amendment_sha256=sha(timed.POLICY),
                input_selection_sha256=sha(SELECTION),
                paired_preset=reg["paired_preset"], paired_preset_sha256=reg["paired_preset_sha256"],
                evaluation=dict(watchdog_seconds=600, max_attempts=1, retry_statuses=[]),
                common_frames=COMMON_FRAMES, original_frames=selection["original_frames"], connected_frames=EXPECTED_FRAMES,
                quality_limits=reg["quality_limits"], rental_compute_usd=0)


def verify():
    original.committed(REGISTER, Path(__file__))
    reg = read(REGISTER)
    if reg != registration():
        raise ValueError("Alternate-context code, signed roster or common worker changed")
    return reg


def dispatch(reg, action, limit):
    limits = {j["id"]: reg["evaluation"]["watchdog_seconds"] for j in reg["jobs"]}
    policy = {"local_jobs": limits}
    with patch.multiple(original, PRIVATE=PRIVATE, REGISTER=REGISTER, STUDY=STUDY), patch.multiple(
            original.gpu, MANIFEST=REGISTER, PRIVATE=PRIVATE, STUDY=STUDY, PREP=PREP, WORKER=WORKER):
        if action == "status":
            original.show_status(reg)
        else:
            with patch.object(original.gpu, "launch", lambda j, r: timed.launch_short(j, r, policy)):
                original.run(reg, limit, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "verify", "status", "run"))
    parser.add_argument("--limit", type=int, help="Maximum new terminal opportunities in the registered order")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.action == "register":
        if (PRIVATE / "cases").exists() and not REGISTER.exists():
            raise RuntimeError("Register all cases before the first run")
        seal(REGISTER, registration())
        return
    reg = verify()
    if args.action == "verify":
        print(f"Verified {len(reg['jobs'])} matched alternate-context cases, register {sha(REGISTER)}")
    else:
        dispatch(reg, args.action, args.limit)


if __name__ == "__main__":
    main()
