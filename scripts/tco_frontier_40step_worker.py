"""Run unchanged ordinary or packed/source-storage TCO for forty full-scope Adam updates."""
import argparse
from collections import Counter
import faulthandler
from pathlib import Path
from unittest.mock import patch

from tco_final_ln_protocol import read, sha


ARMS = ("Full40", "PackedStorage40")
STEPS = 40


def checked_receipt(job, value, tapes, packed):
    orders = value["view_permutations"]
    if (value["arm"] != "Full10" or value["steps"] != STEPS or
            value["completed_adam_updates"] != STEPS or value["active_counts"] != [384] * STEPS or
            value["adam_state_counts"] != {"prefix_40": 192, "suffix_40": 192} or
            value["provided_renderer_calls"] != 0 or value["camera_head_calls"] != STEPS + 2 or
            value["diagnostic_camera_calls"] != 0 or len(value["losses"]) != STEPS or
            len(orders) != STEPS or any(sorted(p) != list(range(5)) for p in orders) or
            value["cache"] != {"builds": 0, "hits": 0, "prefix_stages": 0, "bytes": 0} or
            value["cap_mib"] != 8960 or value["lora_lr"] != 0.0003 or
            value["alpha"] != 16 or value["rank"] != 4):
        raise ValueError("Full-scope forty-update optimizer, cameras, source schedule or precision contract changed")
    compound = job["arm"] == "PackedStorage40"
    if compound:
        if (packed.get("packed_projection_modules") != 192 or packed.get("fp32_factors_reinitialized") != 384 or
                len(tapes) != STEPS or any(t["native_views"] != 5 or t["path"] not in
                ("compressed", "dense_fallback", "zero") for t in tapes)):
            raise ValueError("Incomplete frozen projection or native depth tape receipt")
    elif tapes or packed:
        raise ValueError("Ordinary control unexpectedly installed a packing method")
    return dict(value, arm=job["arm"], policy_arm="Full10", depth_storage_tapes=tapes,
                packed_projections=packed, depth_storage_path_counts=dict(Counter(t["path"] for t in tapes)),
                forecasts_matching_renderer=sum(t["forecast"] == p[0] for t, p in zip(tapes, orders)),
                actual_single_source_renderer_matches=sum(t["actual"] == [p[0]] for t, p in zip(tapes, orders)),
                direct_parameter_restore=compound, depth_backward="source_storage" if compound else "ordinary")


def run(job, packet, out):
    import run_tco_fixed_camera as native
    from tco_frontier_depth_storage import install_storage_backward
    from tco_frontier_projection import pack_model, use_direct_restore

    if (job["arm"] not in ARMS or job["steps"] != STEPS or job["profile"] != "clean" or
            job["model_worker_sha256"] != sha(__file__)):
        raise ValueError("Unexpected forty-update case or worker identity")
    place, write = native.place, native.write_new
    tapes = []
    packed = {}

    def place_checked(model, path):
        nonlocal packed
        if path.start != 0:
            raise ValueError("Both arms require all adaptable stages including the first stage")
        if job["arm"] == "PackedStorage40":
            packed = pack_model(model)
            use_direct_restore(model)
            install_storage_backward(model.depth_head, tapes.append)
        return place(model, path)

    def write_checked(file, value):
        if file.name == "complete.json":
            value = checked_receipt(job, value, tapes, packed)
        return write(file, value)

    # Both requests traverse the verified complete-decoder Full10 implementation.
    # Only its allowed number of actual optimizer steps changes here.
    with patch.dict(native.STEPS, {"Full10": STEPS}), patch.object(native, "place", place_checked), \
            patch.object(native, "write_new", write_checked):
        native.run(dict(job, arm="Full10"), packet, out)


if __name__ == "__main__":
    from run_profiled_d0 import write_new

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    args.out.mkdir(parents=True, exist_ok=False)
    faulthandler.dump_traceback_later(150, repeat=True)
    try:
        run(job, args.inputs, args.out)
    except Exception as exc:
        write_new(args.out / "failed.json", dict(id=job["id"], error_type=type(exc).__name__,
                                                 message=str(exc), rental_compute_usd=0))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
