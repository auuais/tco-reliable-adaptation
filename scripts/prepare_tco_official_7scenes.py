"""Stage official kf200 test inputs from locally downloaded Microsoft ZIPs."""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/TCO"
TCO_COMMIT = "65387333877723cf99086f7f29089379dd50c59a"
MAP = "datasets/seq-id-maps/7scenes_mv-recon_seq-id-map-kf200.json"
PINNED = [MAP, "datasets/sevenscenes.py", "datasets/utils/cropping.py", "utils/geometry.py"]
SUFFIXES = ("color.png", "depth.png", "pose.txt")
DEPTH_TO_RGB = np.array([
    [0.99996518012567637, 0.0026765126468950343, -0.0079041012313000904, -0.025558943178152542],
    [-0.0027409311281316700, 0.99996302803027592, -0.0081504520778013286, 0.00010109636268061706],
    [0.0078819942130445332, 0.0081718328771890631, 0.99993554558014031, 0.0020318321729487039],
])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_array(path, arrays, *, packet=True):
    output = io.BytesIO()
    if packet:
        np.savez(output, **arrays)
    else:
        np.save(output, arrays)
    write(path, output.getvalue())
    return sha(output.getvalue())


def register_depth(raw):
    """Project depth-camera pixels into the nominal RGB camera and retain the nearest hit."""
    meters = raw.astype(np.float32) / 1000
    rows, columns = np.nonzero((meters > 0) & (meters < 100))
    z = meters[rows, columns]
    rays = np.array([(columns - 319.5) / 585 * z, (rows - 239.5) / 585 * z,
                     z, np.ones_like(z)])
    rgb_x, rgb_y, rgb_z = DEPTH_TO_RGB @ rays
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels_x = np.rint(320 + 525 * (rgb_x / rgb_z))
        pixels_y = np.rint(240 + 525 * (rgb_y / rgb_z))
    inside = (pixels_x >= 0) & (pixels_x < 640) & (pixels_y >= 0) & (pixels_y < 480)
    pixels = pixels_y[inside].astype(np.intp) * 640 + pixels_x[inside].astype(np.intp)
    z_buffer = np.full(640 * 480, np.inf, dtype=np.float32)
    np.minimum.at(z_buffer, pixels, rgb_z[inside].astype(np.float32))
    z_buffer[z_buffer > 1000] = 0
    return (1000 * z_buffer).astype(np.uint16).reshape(480, 640)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--registered-cache", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/official_7scenes_v1")
    parser.add_argument("--audit", type=Path, default=ROOT / "results/tco_official_7scenes_v1/input_audit.json")
    parser.add_argument("--sequence", help="Replay one sequence into separate output and audit paths.")
    args = parser.parse_args()
    if args.sequence and (args.output.resolve() == parser.get_default("output").resolve()
                          or args.audit.resolve() == parser.get_default("audit").resolve()):
        parser.error("Single-sequence replay needs separate --output and --audit paths")
    with tempfile.TemporaryDirectory(prefix="official-7scenes-") as temporary:
        stage(args, Path(temporary))


def stage(args, temporary):
    for path in PINNED:
        pinned = subprocess.check_output(["git", "show", f"{TCO_COMMIT}:{path}"], cwd=UPSTREAM)
        assert (UPSTREAM / path).read_bytes().replace(b"\r\n", b"\n") == pinned, path

    sys.path.insert(0, str(UPSTREAM))
    from datasets.sevenscenes import SevenScenes

    mapping = json.loads((UPSTREAM / MAP).read_bytes())
    assert sorted(map(len, mapping.values())) == [3] * 2 + [5] * 16
    assert all(ids == list(range(0, len(ids) * 200, 200)) for ids in mapping.values())
    roster = mapping
    if args.sequence:
        mapping = {args.sequence: roster[args.sequence]}

    lengths = {}
    splits = {}
    members = {}
    archives = {}
    for name in mapping:
        scene, seq = name.split("/")
        archive = args.archives / f"{scene}-{seq}.zip"
        with zipfile.ZipFile(args.archives / f"{scene}.zip") as outer:
            split = outer.read(f"{scene}/TestSplit.txt")
            official = [f"{scene}/seq-{int(line.strip()[8:]):02d}"
                        for line in split.decode("utf-8-sig").splitlines() if line.strip()]
            assert official == [key for key in roster if key.startswith(f"{scene}/")]
            splits[scene] = sha(split)
            write(args.output / "7scenes" / scene / "TestSplit.txt",
                  ("\n".join(f"sequence{int(key[-2:])}" for key in official) + "\n").encode())
            members[name] = outer.getinfo(f"{name}.zip")
            if not archive.is_file():
                archive = temporary / archive.name
                with outer.open(members[name]) as member, archive.open("wb") as local:
                    shutil.copyfileobj(member, local, 8 * 1024 * 1024)
        archives[name] = archive
        with zipfile.ZipFile(archive) as nested:
            filenames = set(nested.namelist())
            lengths[name] = sum(file.endswith(".color.png") for file in filenames)
            expected = {f"{seq}/frame-{frame:06d}.{suffix}"
                        for frame in range(lengths[name]) for suffix in SUFFIXES}
            assert expected == {file for file in filenames if file.endswith(SUFFIXES)}, name
            assert max(mapping[name]) < lengths[name], name

    metadata = args.output / "upstream_metadata.npy"
    save_array(metadata, lengths, packet=False)
    dataset = SevenScenes(str(args.output / "7scenes"), load_img_size=518, cache_file=str(metadata))
    records = []
    for name, ids in mapping.items():
        scene, seq = name.split("/")
        archive = archives[name]
        crc = 0
        with archive.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                crc = zlib.crc32(block, crc)
        assert archive.stat().st_size == members[name].file_size and crc == members[name].CRC, name

        frames = []
        with zipfile.ZipFile(archive) as nested:
            for frame_id in ids:
                stem = f"frame-{frame_id:06d}"
                source = {suffix: nested.read(f"{seq}/{stem}.{suffix}") for suffix in SUFFIXES}
                raw = np.array(Image.open(io.BytesIO(source["depth.png"])))
                rgb = Image.open(io.BytesIO(source["color.png"]))
                pose = np.loadtxt(io.BytesIO(source["pose.txt"]))
                assert rgb.mode == "RGB" and rgb.size == (640, 480), (name, frame_id)
                assert raw.shape == (480, 640) and source["depth.png"][24:26] == bytes((16, 0)), (name, frame_id)
                assert pose.shape == (4, 4) and np.isfinite(pose).all(), (name, frame_id)
                assert np.array_equal(pose[3], [0, 0, 0, 1]), (name, frame_id)
                projected = register_depth(raw)
                cached = args.registered_cache / name / f"{stem}.depth.proj.png" if args.registered_cache else None
                reuse = cached is not None and cached.is_file()
                if reuse:
                    projected_bytes = cached.read_bytes()
                    assert np.array_equal(np.array(Image.open(io.BytesIO(projected_bytes))), projected), (name, frame_id)
                else:
                    buffer = io.BytesIO()
                    Image.fromarray(projected).save(buffer, format="PNG")
                    projected_bytes = buffer.getvalue()
                source["depth.proj.png"] = projected_bytes
                for suffix, data in source.items():
                    write(args.output / "7scenes" / name / f"{stem}.{suffix}", data)
                frames.append({"id": frame_id, "source_and_registered_sha256": {suffix: sha(data) for suffix, data in source.items()},
                               "reused_registered_depth": reuse})

        batch = dataset.get_data(sequence_name=name, ids=ids)
        images, ind = batch["images"].numpy(), batch["ind"].numpy()
        intrs, extrs = batch["intrs"], batch["extrs"]
        shape = (len(ids), 392, 518)
        assert images.shape == (len(ids), 3, *shape[1:]) and np.array_equal(ind, ids), name
        assert batch["pointclouds"].shape == (*shape, 3) and batch["valid_mask"].shape == shape, name
        assert np.isfinite(images).all() and np.isfinite(extrs).all() and np.isfinite(intrs).all(), name
        for index, frame in enumerate(frames):
            frame["valid_pixels"] = int(np.count_nonzero(batch["valid_mask"][index]))
            assert frame["valid_pixels"] > 0, (name, frame["id"])
        common = {"intrs": intrs, "extrs": extrs, "ind": ind}
        gt = {**common, "pointclouds": batch["pointclouds"], "valid_mask": batch["valid_mask"]}
        gt_hash = save_array(args.output / "gt" / f"{name}.npz", gt)
        model_hash = save_array(args.output / "model" / f"{name}.npz", {**common, "images": images})
        records.append({"sequence": name, "archive": archive.name, "source_archive_member_crc32": f"{crc:08x}",
                        "source_archive_member_bytes": archive.stat().st_size, "source_sequence_frames": lengths[name],
                        "model_sha256": model_hash, "gt_sha256": gt_hash, "frames": frames})
        print(f"Verified and staged {name}: {len(ids)} views", flush=True)

    report = {"dataset": "7scenes-sparse", "split": "test", "sequence_count": len(records),
              "view_count": sum(len(ids) for ids in mapping.values()),
              "public_archives": "https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/",
              "raw_archive_test_split_sha256": splits,
              "upstream_tco_commit": TCO_COMMIT, "upstream_source_sha256": {
                  path: sha((UPSTREAM / path).read_bytes().replace(b"\r\n", b"\n")) for path in PINNED},
              "registration_reference": "https://github.com/nianticlabs/simplerecon/blob/113b825084cc62166c6f5584d526650928127317/data_scripts/7scenes_preprocessing.py",
              "registration_validation": ("Cached PNGs compared pixelwise against computed registration"
                                          if args.registered_cache else "Registered from raw frames with nominal calibration"),
              "nominal_intrinsics_640x480": [[554.2562584220408, 0, 320], [0, 554.2562584220408, 240], [0, 0, 1]],
              "loader_resolution_wh": [518, 392], "loader_intrinsics": intrs[0].tolist(),
              "sequences": records}
    write(args.audit, (json.dumps(report, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
