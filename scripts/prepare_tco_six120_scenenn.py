"""Stage direct SceneNN RGB-D on the Phase1 lattice with licensed publisher data."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image
import requests

from prepare_tco_final_ln_data import apply_pose, array_signature, save_npz, sha_file, write_json
from prepare_tco_six120_kitti import digest, resize_intrinsic


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "manifests/tco_six120_scenenn_policy_v1.json"
DECODER = ROOT / "scripts/extract_tco_scenenn_oni.cpp"
DATA = Path("E:/ResearchData/TCO")
HOST = "https://hkust-vgd.ust.hk/scenenn/main"
PREFIX_BYTES = 48 * 1024**2
TAIL_BYTES = 1024**2
WINDOW_ALTERNATES = 4


def get_file(url, path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(url, timeout=(15, 60))
        response.raise_for_status()
        temp = path.with_suffix(path.suffix + ".partial")
        temp.write_bytes(response.content)
        temp.replace(path)
    return path


def range_bytes(url, start, stop, size, etag):
    with requests.get(url, headers={"Range": f"bytes={start}-{stop-1}", "If-Match": etag},
                      stream=True, timeout=(15, 90)) as response:
        if (response.status_code != 206 or response.headers.get("ETag") != etag
                or response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{size}"):
            raise OSError(f"SceneNN source range or revision changed for {url}")
        data = response.content
        if len(data) != stop - start:
            raise OSError(f"Incomplete ONI range from {start} to {stop - 1} for {url}")
        return data


def ensure_sparse(path, prefix_bytes):
    """Keep actual publisher offsets for OpenNI's seek table; the sparse gap is never played."""
    url = f"{HOST}/oni/{path.stem}.oni"
    receipt = path.with_suffix(".ranges.json")
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if path.is_file() and previous["prefix"][1] >= min(prefix_bytes, previous["archive_bytes"]):
            if path.stat().st_size != previous["archive_bytes"]:
                raise ValueError(f"Cached sparse recording size changed: {path}")
            return previous
    else:
        previous = None
    head = requests.head(url, timeout=(15, 30))
    head.raise_for_status()
    size, etag = int(head.headers["Content-Length"]), head.headers["ETag"]
    if previous and (size != previous["archive_bytes"] or etag != previous["archive_etag"]):
        raise ValueError(f"Publisher changed the ONI asset: {url}")
    prefix_stop, tail_start = min(prefix_bytes, size), max(0, size - TAIL_BYTES)
    prefix = range_bytes(url, 0, prefix_stop, size, etag)
    if prefix[:4] != b"NI10" or prefix[24:28] != b"NIR\0":
        raise ValueError(f"Unexpected SceneNN ONI file header: {url}")
    # The publisher OpenNI 1.5 player uses global end-of-file and node-added seek-table offsets.
    tail = range_bytes(url, tail_start, size, size, etag)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".oni.partial")
    temp.touch()
    subprocess.run(["fsutil", "sparse", "setflag", str(temp)], capture_output=True, check=True)
    with temp.open("r+b") as stream:
        stream.truncate(size)
        stream.seek(0)
        stream.write(prefix)
        stream.seek(tail_start)
        stream.write(tail)
    temp.replace(path)
    record = dict(source_url=url, archive_bytes=size, archive_etag=etag,
                  prefix=[0, prefix_stop], prefix_sha256=digest(prefix), tail=[tail_start, size], tail_sha256=digest(tail))
    if receipt.exists():
        receipt.unlink()
    write_json(receipt, record)
    return record


def calibration(data):
    values = dict(line.split() for line in data.decode("ascii").strip().splitlines())
    rgb = tuple(int(values[f"color_{axis}"]) for axis in ("width", "height"))
    dep = tuple(int(values[f"depth_{axis}"]) for axis in ("width", "height"))
    if rgb != (640, 480) or dep != rgb:
        raise ValueError("Expected aligned Asus Xtion color/depth VGA frames")
    fx, fy, cx, cy = (float(values[key]) for key in ("fx", "fy", "cx", "cy"))
    K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    return resize_intrinsic(rgb, K)


def trajectory(path):
    lines = path.read_text(encoding="ascii").strip().splitlines()
    if len(lines) % 5:
        raise ValueError(f"Truncated publisher camera trajectory: {path}")
    poses = {}
    for i in range(0, len(lines), 5):
        data = list(map(int, lines[i].split()))
        if data != [i//5, i//5, 1+i//5]:
            raise ValueError(f"Unknown zero-indexed frame mapping in: {path}")
        pose = np.stack([np.fromstring(line, sep=" ") for line in lines[i+1:i+5]])
        rot = pose[:3, :3]
        if (pose.shape == (4, 4) and np.isfinite(pose).all()
                and np.array_equal(pose[3], [0, 0, 0, 1])
                and np.allclose(rot @ rot.T, np.eye(3), atol=8e-5) and abs(np.linalg.det(rot)-1) <= 8e-5):
            poses[data[0]] = pose
    return poses


def select_windows(poses):
    accepted = []
    if not poses:
        raise ValueError("Publisher trajectory contains no verifiably rigid poses")
    for start in range(10, min(max(poses)-48, 325)):
        if accepted and start - accepted[-1][0] < 16:
            continue
        for stride in (12, 18, 24, 30):
            frames = list(range(start, start+4*stride+1, stride))
            if any(frame not in poses for frame in frames):
                continue
            transforms = np.stack([poses[frame] for frame in frames])
            centers = transforms[:, :3, 3]
            baseline = float(np.linalg.norm(centers[-1] - centers[0]))
            translation = np.linalg.norm(np.diff(centers, axis=0), axis=1)
            relative = transforms[-1, :3, :3].T @ transforms[0, :3, :3]
            rotation_deg = math.degrees(math.acos(np.clip((np.trace(relative)-1)/2, -1., 1.)))
            if .07 <= baseline <= .75 and min(translation) >= .008 and rotation_deg <= 45.:
                accepted.append(frames)
                break
        if len(accepted) == WINDOW_ALTERNATES:
            break
    if not accepted:
        raise ValueError("No eligible publisher pose window in the first 325 frames")
    return accepted


def prep_source(site, page, source_root, prefix_bytes):
    work = source_root / site
    work.mkdir(parents=True, exist_ok=True)
    pose_file = get_file(f"{HOST}/{site}/trajectory.log", work/"trajectory.log")
    poses = trajectory(pose_file)
    selections = select_windows(poses)
    sparse = ensure_sparse(work/(site+".oni"), prefix_bytes)
    indices = sorted({v for candidate in selections for v in candidate})
    (work/"indices.txt").write_text("\n".join(map(str, indices))+"\n", encoding="ascii")
    print(f"SceneNN room {site}: verified trajectory and source ranges through frame {indices[-1]}", flush=True)
    return dict(site=site, page=page, sparse=sparse, selections=selections,
                trajectory_sha256=sha_file(pose_file))


def extract_batch(source_root, rows, docker_image):
    # Build and invoke within the user's local existing CPU-only container.
    registration = source_root / "_publisher"
    exe_path = registration / "extract.cpp"
    exe_path.write_bytes(DECODER.read_bytes())
    sites = " ".join(row["site"] for row in rows)
    if not re.fullmatch(r"[\d ]+", sites):
        raise ValueError("Invalid numeric publisher room IDs")
    cmd = ("set -e; apt-get update -qq; apt-get install -y -qq libopenni-dev >/tmp/openni-setup.log; "
           "cd /data; g++ -O2 -std=c++11 -I/usr/include/ni _publisher/extract.cpp -lOpenNI -o /tmp/scenenn_extract; "
           f"printf '%s\\n' {sites} | xargs -P 6 -n 1 sh -c '",
           'set -e; site="$0"; cd "/data/$site"; mkdir -p frames; '
           '/tmp/scenenn_extract "$site.oni" indices.txt frames > frames/frame_ids.txt '
           '2> frames/errors.txt || cat frames/errors.txt; echo "SceneNN decoder finished $site"\'')
    command = ["docker", "run", "--rm", "--mount", f"type=bind,source={source_root},target=/data",
               "--entrypoint", "/bin/bash", docker_image, "-lc", "".join(cmd)]
    subprocess.run(command, check=True)


def stage_window(row, source_root, packet_root, intrinsic, raster, category):
    site = row["site"]
    work = source_root / site
    staging = work / "frames"
    timestamps = np.loadtxt(staging/"frame_ids.txt", dtype=np.int64, ndmin=2)
    if timestamps_invalid(timestamps):
        raise ValueError("Missing or malformed timestamp and stream identities")
    frame_times = {int(block[0]): block[1:] for block in timestamps}
    poses = trajectory(work/"trajectory.log")
    rays = np.stack(np.meshgrid(np.arange(raster[0]), np.arange(raster[1])), axis=-1)
    rays = np.concatenate((rays, np.ones((*rays.shape[:-1], 1))), axis=-1) @ np.linalg.inv(intrinsic).T
    for frames in row["selections"]:
        if not all(key in frame_times for key in frames):
            continue
        data, sources = [], []
        zero = np.linalg.inv(poses[frames[0]])
        for frame in frames:
            rgb_bytes = (staging/f"{frame}.rgb").read_bytes()
            depth_bytes = (staging/f"{frame}.depth").read_bytes()
            image = Image.frombytes("RGB", (640, 480), rgb_bytes)
            rgb = np.asarray(image.resize(raster, Image.Resampling.LANCZOS)).transpose(2, 0, 1)
            raw_depth = np.frombuffer(depth_bytes, dtype="<u2").reshape(480, 640)
            depth = np.asarray(Image.fromarray(raw_depth).resize(raster, Image.Resampling.NEAREST)).astype(np.float32) / 1000.0
            valid = (depth >= .4) & (depth <= 2.5)
            depth[~valid] = 0.
            c2w = zero @ poses[frame]
            xyz = np.zeros((*depth.shape, 3), dtype=np.float32)
            xyz[valid] = apply_pose((rays * depth[..., None])[valid], c2w)
            data.append(dict(images=rgb.astype(np.float32)/255., extrs=np.linalg.inv(c2w)[:3].astype(np.float32),
                             intrs=intrinsic.astype(np.float32), depth=depth, pointclouds=xyz, valid_mask=valid))
            sources.append(dict(view=frame, rgb_frame=int(frame_times[frame][0]), depth_frame=int(frame_times[frame][1]),
                                rgb_timestamp_us=int(frame_times[frame][2]), depth_timestamp_us=int(frame_times[frame][3]),
                                rgb_sha256=digest(rgb_bytes), registered_depth_sha256=digest(depth_bytes),
                                valid_pixels=int(valid.sum()), valid_fraction=float(valid.mean())))
        if any(source["valid_fraction"] < .15 for source in sources):
            continue
        overlap = [consistent_visible_surface(a, b) for a, b in zip(data, data[1:])]
        if min(overlap) < .10:
            continue
        slug = f"scenenn__{site}"
        frame_ids = [f"{site}/rgb:{v['rgb_frame']}@{v['rgb_timestamp_us']}" for v in sources]
        model = {k: np.stack([view[k] for view in data]) for k in ("images", "extrs", "intrs")}
        truth = {k: np.stack([view[k] for view in data]) for k in ("pointclouds", "valid_mask", "depth")}
        return dict(dataset="scenenn", slug=slug, room=site, site_group=f"scenenn_room_{site}",
                    room_category=category, publisher_site_evidence_page=row["page"], frames=frame_ids, raster=list(raster[::-1]),
                    rgb_sha256={f: v["rgb_sha256"] for f,v in zip(frame_ids, sources)},
                    input_sha256=array_signature(dict(rgb=model["images"], poses=model["extrs"], intrinsics=model["intrs"])),
                    reference_sha256=array_signature(dict(surface=truth["pointclouds"], mask=truth["valid_mask"])),
                    input_file_sha256=save_npz(packet_root/"model"/(slug+".npz"), model),
                    reference_file_sha256=save_npz(packet_root/"reference"/(slug+".npz"), truth),
                    source_ranges=row["sparse"], camera_trajectory_sha256=row["trajectory_sha256"],
                    source_frames=sources, independent_adjacent_depth_consistency_at_75mm=overlap)
    raise ValueError(f"No window passed measured depth and cross-view geometry checks: {site}")


def timestamps_invalid(timestamps):
    return (timestamps.shape[1] != 5 or not len(timestamps)
            or np.any(np.diff(timestamps[:, 0]) <= 0) or np.any(np.diff(timestamps[:, 1:3], axis=0) <= 0)
            or np.any(np.abs(timestamps[:, 3] - timestamps[:, 4]) > 33000))


def consistent_visible_surface(a, b):
    p = a["pointclouds"][a["valid_mask"]][::57].astype(np.float64)
    c = apply_pose(p, b["extrs"])
    positive = c[:, 2] > 0
    c = c[positive]
    uvz = c @ b["intrs"].T
    xy = np.rint(uvz[:, :2] / uvz[:, 2:]).astype(int)
    h, w = b["depth"].shape
    inside = ((xy >= 0) & (xy < [w, h])).all(axis=1)
    u, v = xy[inside].T
    comparison = b["depth"][v, u]
    good = (comparison > 0) & (np.abs(comparison - c[inside, 2]) <= .075)
    return float(np.sum(good) / len(p))


def audit_prior_exposure(path, data):
    roots = [ROOT/part for part in ("configs", "docs", "manifests", "results")] + [data/"research_results"]
    command = ["rg", "-li", "--glob", "*.json", "--glob", "*.md", "--glob", "*.tsv", "--glob", "*.csv",
               "--glob", "!**/tco_six120*", "--glob", "!**/tco_six120*/**", r"\bSceneNN\b", *map(str, roots)]
    proc = subprocess.run(command, encoding="utf-8", errors="replace", capture_output=True)
    if proc.returncode not in (0, 1):
        raise RuntimeError(proc.stderr)
    matches = {p: sha_file(Path(p)) for p in sorted(proc.stdout.splitlines())}
    write_json(path, dict(roots=list(map(str, roots)), matching_files=matches,
                          policy="Freshness concerns all earlier observable project preparation, training, development and evaluation. Backbone pretraining membership is not certified."))
    if matches:
        raise ValueError(f"Review past exposure matches in {path}")


def main(args):
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    source = args.data / "data/scenenn"
    external = source / "_publisher"
    data = external / "asus.ini"
    get_file(f"{HOST}/intrinsic/asus.ini", data)
    size, K = calibration(data.read_bytes())
    category = get_file(policy["source_room_categories"], external/"category.csv")
    categories = {}
    for line in category.read_text(encoding="utf-8").splitlines():
        area, *sites = line.strip().strip(",").split(",")
        if not area.startswith("#"):
            categories.update({site: area for site in sites})
    supplemented = get_file(policy["source_site_evidence"], external/"dataset_supp_3dv16.pdf")
    requested = policy["candidate_sites"][:args.candidates]
    audit = args.output / "scenenn_exposure.json"
    audit_prior_exposure(audit, args.data)
    failures = {}
    staged = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(prep_source, site, page, source, args.prefix_mib*1024**2): site for site, page in requested}
        for job in as_completed(jobs):
            site = jobs[job]
            try:
                staged[site] = job.result()
            except (ValueError, OSError, requests.RequestException) as error:
                failures[site] = str(error)
                print(f"SceneNN {site} excluded at intake: {error}", flush=True)
    if args.prefetch_only:
        return
    rows = [staged[site] for site, _ in requested if site in staged]
    if len(rows) < args.count:
        raise ValueError(f"Only {len(rows)} rigid camera sources available: {failures}")
    extract_batch(source, rows, args.docker_image)
    packets = args.data / "preparation/tco_six120_v1/scenenn"
    selected = []
    for row in rows:
        try:
            frame_data = stage_window(row, source, packets, K, size, categories[row["site"]])
        except (OSError, ValueError) as error:
            failures[row["site"]] = str(error)
            print(row["site"], error, flush=True)
            continue
        selected.append(frame_data)
        print(f"Staged {row['site']} on {len(selected)}/{args.count} distinct room IDs", flush=True)
        if len(selected) == args.count:
            break
    if len(selected) != args.count:
        raise ValueError(f"Only {len(selected)} rooms passed: {failures}")
    if len({h for view in selected for h in view["rgb_sha256"].values()}) != 5 * args.count:
        raise ValueError("Duplicate RGB content across the SceneNN selection")
    write_json(args.output/"scenenn.json", dict(dataset="scenenn", packets=str(packets.resolve()), windows=selected,
               selectors={str(p.resolve()): sha_file(p) for p in (POLICY, DECODER, Path(__file__), audit, category, data, supplemented)},
               gt_protocol=("Measured Asus Xtion PRO RGB-D from the published SceneNN ONI streams and registered trajectories. "
                            "Use publisher synchronized RGB/depth indices (33 ms tolerance), released checkerboard-derived pinhole calibration and camera-to-world alignments from the published RGB-D reconstruction. "
                            "Depth is 16-bit axial millimeters captured on the registered color grid, with valid range 0.4–2.5 m. "
                            "Points are direct measured depth unprojected into the case world using those published poses. "
                            "The poses are RGB-D registration estimates and can drift. Raw missing returns remain unscored. "
                            "Each case is one distinct named physical room evidenced by the publisher's scene supplement."),
               source_documentation=[policy["source_index"], policy["source_site_evidence"], policy["source_decoder_procedure"]],
               rejected_before_completion=failures, cloud_compute_usd=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT/"results/tco_six120_v1")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=29)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--prefix-mib", type=int, default=48)
    parser.add_argument("--docker-image", default="tco-research:20261108")
    parser.add_argument("--prefetch-only", action="store_true")
    main(parser.parse_args())
