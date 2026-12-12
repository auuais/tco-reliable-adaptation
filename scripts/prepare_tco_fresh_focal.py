"""Prepare CPU-only 7-Scenes focal-ablation inputs at the two matched-spacing rasters."""

import argparse
from pathlib import Path
from unittest.mock import patch

import prepare_tco_matched_spacing as spacing
from prepare_tco_final_ln_data import write_json


STUDY = "tco_fresh_focal_v1"
ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = {
    "chess/seq-05": 1000,
    "fire/seq-04": 1000,
    "heads/seq-01": 1000,
    "office/seq-09": 1000,
    "redkitchen/seq-14": 1000,
    "stairs/seq-04": 500,
}
RASTERS = ((224, 294), (392, 518))
CENTERS = (165, 335)
STRIDES = (20, 80)


def prepare(source, output, raster):
    height, width = raster
    windows, files = [], {}
    for index, (recording, count) in enumerate(RECORDINGS.items()):
        centers = CENTERS if index % 2 == 0 else CENTERS[::-1]
        for center, stride in zip(centers, STRIDES):
            # Select one registered window while using the original raw-frame and packet code.
            with patch.multiple(spacing, RECORDINGS={recording: count}, CENTER=center,
                                STRIDES=(stride,), RASTER=raster):
                row = spacing.prepare(source, output)
            overlap = files.keys() & row["source_files"].keys()
            if overlap:
                raise ValueError(f"Repeated native frames in the focal cohort: {sorted(overlap)}")
            files.update(row["source_files"])
            windows.extend(row["windows"])

    row.update(
        study=STUDY,
        recording_frame_counts=RECORDINGS,
        selection="Six recordings omitted in the prior matched-spacing camera swaps. "
                  "The two fixed centers flank the midpoint of the shortest recording, "
                  "with the long window at either center five frames from an endpoint. "
                  "Stride order alternates by alphabetical recording. "
                  "Offsets are [-2, -1, 0, 1, 2] times the exact native stride.",
        prior_exposure=[
            "All recordings appeared in the official kf200 benchmark at other native frame IDs.",
            "Heads is a different window on a recording used in earlier development.",
            "Chess, Fire and Heads are physical rooms outside the camera-swap development panel. "
            "Office, Red Kitchen and Stairs are new recordings from physical rooms in that panel.",
        ],
        source_files=files,
        windows=windows,
    )
    row["calibration"]["rgb_resize"] = (
        f"Lanczos {width}x{height}; separate x/y half-pixel intrinsics resize"
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--public", type=Path, default=ROOT / "results" / STUDY)
    args = parser.parse_args()
    for height, width in RASTERS:
        key = f"{height}x{width}"
        folder = args.output / key
        manifest = prepare(args.source, folder, (height, width))
        write_json(folder / "manifest.json", manifest)
        write_json(args.public / f"inputs_{key}.json", manifest)


if __name__ == "__main__":
    main()
