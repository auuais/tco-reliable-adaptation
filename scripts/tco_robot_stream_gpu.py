"""Run the registered serial and CPU-lookahead policies on one PackedStorage10 model."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from tco_robot_stream import array_signature, load_packet, packets_from_registry, replay, source_packets


def write_json(path, content):
    with path.open("x", encoding="utf-8") as out:
        json.dump(content, out, indent=2, allow_nan=False)
        out.write("\n")


def compare(first, second):
    return [dict(map_rms=float(np.sqrt(np.mean(np.square(a - b, dtype=np.float64)))))
            for a, b in zip(first, second, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-model", type=Path)
    parser.add_argument("--two-track-model", type=Path)
    parser.add_argument("--input-registry", type=Path)
    parser.add_argument("--device-profile", choices=("rtx3080", "a40-full", "a40-8960mib"), default="rtx3080")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--arrival-interval", type=float, default=0.0)
    parser.add_argument("--stream-patch-embed", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.arrival_interval) or args.arrival_interval < 0:
        parser.error("The arrival interval must be finite and nonnegative")

    if args.input_registry:
        if args.kitti_model or args.two_track_model:
            parser.error("--input-registry cannot be combined with model packet directories")
        packets = packets_from_registry(args.input_registry)
    else:
        if not args.kitti_model or not args.two_track_model:
            parser.error("Supply --input-registry or both model packet directories")
        packets = source_packets(args.kitti_model, args.two_track_model)

    import torch
    from tco_robot_resident_worker import ResidentWorker, WindowTimeout

    policies = (False, True, True, False)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "plan.json", dict(sources=[packet.job for packet in packets], lookahead_blocks=list(policies),
                                           arrival_interval_seconds=args.arrival_interval, scope="model packet replay",
                                           resident_patch_embed=not args.stream_patch_embed,
                                           device_profile=args.device_profile))

    def prepare(packet):
        return load_packet(packet, lambda arrays: {**arrays, "images": torch.from_numpy(arrays["images"])})

    def consume(job, supplied, block_maps):
        identifier = f"{phase}/{job['id']}"
        print("window_begin", identifier, flush=True)
        try:
            result = worker.run_prepared(job, supplied)
        except (Exception, WindowTimeout) as exc:
            write_json(args.out / "failed_window.json", dict(phase=phase, slug=job["slug"], id=identifier,
                        completed_before_failure=len(block_maps), error_type=type(exc).__name__, message=str(exc)))
            raise
        block_maps.append(result.pop("canonical_native"))
        print("window_end", identifier, flush=True)
        return result

    phase = "initialize"
    try:
        started = perf_counter()
        worker = ResidentWorker("PackedStorage10", resident_patch_embed=not args.stream_patch_embed,
                                device_profile=args.device_profile, checkpoint=args.checkpoint)
        startup = perf_counter() - started
        phase = "warmup"
        warmup = replay(packets[:1], prepare, lambda job, supplied: consume(job, supplied, []), lookahead=False)
        write_json(args.out / "startup.json", dict(worker_initialize_seconds=startup, excluded_warmup=warmup))
        maps = []
        blocks = []
        for index, lookahead in enumerate(policies):
            phase = f"block_{index}"
            maps.append([])
            block = replay(packets, prepare, lambda job, supplied: consume(job, supplied, maps[-1]),
                           lookahead=lookahead, arrival_interval=args.arrival_interval)
            receipts = [row["consumer_receipt"] for row in block["windows"]]
            block.update(block=index, allocation_retries=sum(r["allocation_retries"] for r in receipts),
                         oom_count=sum(r["oom_count"] for r in receipts))
            for packet, map_array, row in zip(packets, maps[-1], block["windows"], strict=True):
                np.savez(args.out / f"{phase}_{packet.job['slug']}.npz", canonical=map_array)
                row["native_map_sha256"] = array_signature(dict(canonical=map_array))
            write_json(args.out / f"{phase}.json", block)
            blocks.append(block)
        phase = "validate"
        for baseline, candidate in ((blocks[0], blocks[1]), (blocks[3], blocks[2])):
            for a, b in zip(baseline["windows"], candidate["windows"], strict=True):
                keys = ("slug", "input_sha256", "decoded_bytes")
                checks = ("view_permutations", "initial_factor_sha256", "initial_optimizer_states", "completed_adam_updates")
                if (any(a[key] != b[key] for key in keys)
                        or not math.isclose(a["source_ready"], b["source_ready"], abs_tol=1e-6)
                        or any(a["consumer_receipt"][key] != b["consumer_receipt"][key] for key in checks)):
                    raise ValueError("Replay changed source, input or window reset")
        prep_fractions = [sum(row["prep_seconds"] for row in blocks[index]["windows"][1:]) /
                          blocks[index]["makespan_seconds"] for index in (0, 3)]
        write_json(args.out / "complete.json", dict(paired_maps=[compare(maps[0], maps[1]), compare(maps[3], maps[2])],
                                                    duplicate_serial=compare(maps[0], maps[3]),
                                                    duplicate_lookahead=compare(maps[1], maps[2]),
                                                    serial_hideable_prep_fraction=prep_fractions,
                                                    cross_block_save_excluded=True,
                                                    paired_makespan_reductions=[
                                                        1 - blocks[1]["makespan_seconds"] / blocks[0]["makespan_seconds"],
                                                        1 - blocks[2]["makespan_seconds"] / blocks[3]["makespan_seconds"]]))
    except (Exception, WindowTimeout) as exc:
        write_json(args.out / "failed.json", dict(phase=phase, error_type=type(exc).__name__, message=str(exc)))
        raise


if __name__ == "__main__":
    main()
