"""Compare serial prepared-packet replay with one CPU lookahead and one model consumer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import numpy as np

from prepare_tco_final_ln_data import array_signature, sha_file


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ORDER = ("kitti__2011_09_26_drive_0061", "office__seq-02", "courtyard")
MODEL_KEYS = ("images", "extrs", "intrs")
JOB_KEYS = ("slug", "room", "dataset", "frames", "raster", "input_file_sha256", "input_sha256")


@dataclass(frozen=True)
class Packet:
    path: Path
    job: dict


def source_packets(kitti_model, two_track_model):
    kitti = json.loads((ROOT / "manifests/tco_six120_v1/kitti.json").read_text(encoding="utf-8"))
    frontier = json.loads((ROOT / "manifests/tco_frontier_depth_storage_v1.json").read_text(encoding="utf-8"))
    rows = [row for row, _ in kitti["schedule"]]
    rows += [row for row in frontier["jobs"] if row["arm"] == "PackedStorage10" and row["seed"] == 117]
    selected = {row["slug"]: row for row in rows}
    packets = []
    for ordinal, slug in enumerate(SOURCE_ORDER):
        job = {key: selected[slug][key] for key in JOB_KEYS}
        job.update(id=f"stream_{slug}", arm="PackedStorage10", seed=7, steps=10, profile="clean", readout="native")
        model = kitti_model if ordinal == 0 else two_track_model
        packets.append(Packet(model / f"{slug}.npz", job))
    return packets


def packets_from_registry(path):
    """Load the same three model-only windows from a relocatable run plan."""
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    windows = registry["windows"]
    if tuple(w["job"]["slug"] for w in windows) != SOURCE_ORDER:
        raise ValueError("Unexpected streaming roster or window order")
    policy = dict(arm="PackedStorage10", readout="native", seed=7, steps=10, profile="clean")
    packets = []
    for row in windows:
        job = row["job"]
        packet = Path(row["packet"])
        if (set(row) != {"packet", "job"} or not packet.is_absolute() or not job.get("id")
                or not all(name in job for name in JOB_KEYS)
                or any(job.get(name) != value for name, value in policy.items())):
            raise ValueError("Unexpected registered packet, arm or timing profile")
        # Only the registered model-side metadata is handed to the consumer.
        packets.append(Packet(packet, {key: job[key] for key in (*JOB_KEYS, "id", *policy)}))
    return packets


def load_packet(packet, to_model=lambda arrays: arrays):
    """Hash the NPZ and decoded arrays before handing the RGB/priors to a worker."""
    job = packet.job
    if sha_file(packet.path) != job["input_file_sha256"]:
        raise ValueError(f"Unexpected model packet bytes: {packet.path}")
    with np.load(packet.path, allow_pickle=False) as data:
        if sorted(data.files) != sorted(MODEL_KEYS):
            raise ValueError("Unexpected model packet members; only RGB and camera priors are allowed")
        arrays = {key: np.ascontiguousarray(data[key]) for key in MODEL_KEYS}
    rgb, extr, intr = (arrays[key] for key in MODEL_KEYS)
    h, w = job["raster"]
    if (h <= 0 or h % 14 or w != 518 or rgb.shape != (5, 3, h, w) or rgb.dtype != np.float32
            or len(set(job["frames"])) != 5 or extr.shape not in ((5, 3, 4), (5, 4, 4))
            or intr.shape != (5, 3, 3) or any(v.dtype.kind != "f" or not np.isfinite(v).all() for v in arrays.values())):
        raise ValueError("Invalid five-view raster or camera packet")
    digest = array_signature(dict(rgb=rgb, poses=extr, intrinsics=intr))
    if digest != job["input_sha256"]:
        raise ValueError("Unexpected decoded model packet contents")
    return to_model(arrays), digest, sum(value.nbytes for value in arrays.values())


def replay(packets, prepare, consume, *, lookahead, arrival_interval=0.0):
    """Run all requests in order. `consume` synchronously returns a CPU-ready map receipt."""
    if not packets or not np.isfinite(arrival_interval) or arrival_interval < 0:
        raise ValueError("A nonempty replay and finite nonnegative interval are required")
    rows = []
    epoch = perf_counter()

    def admit(index):
        available = epoch + index * arrival_interval
        delay = available - perf_counter()
        if delay > 0:
            sleep(delay)
        start = perf_counter()
        supplied, digest, nbytes = prepare(packets[index])
        return supplied, dict(index=index, slug=packets[index].job["slug"], input_sha256=digest, decoded_bytes=nbytes,
                              source_ready=available, admitted=start, prep_started=start, prep_completed=perf_counter())

    def accept(supplied, row):
        index = row["index"]
        row["service_started"] = perf_counter()
        result = consume(packets[index].job, supplied)
        row["consumer_returned"] = perf_counter()
        row["map_cpu_ready"] = result.pop("map_cpu_ready_at")
        row["h2d_completed"] = result.pop("h2d_completed_at", None)
        if row["h2d_completed"] is not None and not row["service_started"] <= row["h2d_completed"] <= row["map_cpu_ready"]:
            raise ValueError("Invalid H2D completion timestamp")
        if not row["service_started"] <= row["map_cpu_ready"] <= row["consumer_returned"]:
            raise ValueError("Invalid CPU-ready timestamp")
        row["source_to_map_seconds"] = row["map_cpu_ready"] - row["source_ready"]
        row["admitted_to_map_seconds"] = row["map_cpu_ready"] - row["admitted"]
        row["source_to_admission_seconds"] = row["admitted"] - row["source_ready"]
        row["prepared_to_service_seconds"] = row["service_started"] - row["prep_completed"]
        row["prep_seconds"] = row["prep_completed"] - row["prep_started"]
        row["inter_map_seconds"] = None if not rows else row["map_cpu_ready"] - rows[-1]["map_cpu_ready"]
        row["consumer_receipt"] = result
        rows.append(row)

    if lookahead:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="packet-prep") as producer:
            future = producer.submit(admit, 0)
            for index in range(len(packets)):
                supplied, row = future.result()
                # A completed Future owns its result. Dropping it before submitting again
                # bounds decoded packets to the consumer's input and one producer slot.
                del future
                if index + 1 < len(packets):
                    future = producer.submit(admit, index + 1)
                accept(supplied, row)
                del supplied  # synchronous consumer fence before advancing the window
    else:
        for index in range(len(packets)):
            supplied, row = admit(index)
            accept(supplied, row)
            del supplied

    end = perf_counter()
    for index, row in enumerate(rows):
        prior = rows[index - 1] if index else None
        row["prep_overlapping_previous_service_seconds"] = 0.0 if prior is None else max(
            0.0, min(row["prep_completed"], prior["map_cpu_ready"]) - max(row["prep_started"], prior["service_started"]))
    for row in rows:
        for key in ("source_ready", "admitted", "prep_started", "prep_completed", "service_started", "consumer_returned",
                    "h2d_completed", "map_cpu_ready"):
            if row[key] is not None:
                row[key] -= epoch
    return dict(policy="lookahead_1" if lookahead else "serial", decoded_capacity=2 if lookahead else 1,
                arrival_interval_seconds=arrival_interval, makespan_seconds=rows[-1]["map_cpu_ready"],
                pipeline_drained_seconds=end - epoch, windows=rows)


def simulate(job, supplied):
    # Positive service time exercises the ownership fence without touching CUDA.
    sleep(0.040)
    return dict(map_cpu_ready_at=perf_counter(), map_shape=list(supplied["images"].shape))


def fit_receipt(packets, blocks):
    prep_seconds = {packet.job["slug"]: [] for packet in packets}
    for _ in range(10):
        for packet in packets:
            start = perf_counter()
            load_packet(packet)
            prep_seconds[packet.job["slug"]].append(perf_counter() - start)
    # Use only the two potentially hideable preparations. Reference is published warm
    # KITTI, reused for all scenes as a sensitivity scenario, not as their measured service.
    prep = [median(prep_seconds[packet.job["slug"]]) for packet in packets]
    service = 13.34
    serial = sum(prep) + len(prep) * service
    return dict(repeats_per_packet=10, prep_seconds=prep_seconds,
                historical_service_sensitivity_seconds=service,
                historical_service_source="results/tco_kitti_update_profile_v1/README.md fastest clean PackedStorage10 warm",
                ideal_savings_fraction=sum(min(value, service) for value in prep[1:]) / serial,
                prep_total_fraction_of_serial=sum(prep) / serial, simulated_blocks=blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-model", type=Path, default=Path("E:/ResearchData/TCO/preparation/tco_six120_v1/kitti/model"))
    parser.add_argument("--two-track-model", type=Path, default=Path("E:/ResearchData/TCO/preparation/tco_two_track_v1/model"))
    parser.add_argument("--arrival-interval", type=float, default=0.0, help="Seconds; 0 means all packets ready at start")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packets = source_packets(args.kitti_model, args.two_track_model)
    blocks = [replay(packets, load_packet, simulate, lookahead=lookahead, arrival_interval=args.arrival_interval)
              for lookahead in (False, True, True, False)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(dict(sources=[packet.job for packet in packets], **fit_receipt(packets, blocks)), out,
                  indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
