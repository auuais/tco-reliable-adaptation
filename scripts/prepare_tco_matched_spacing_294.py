"""Stage CPU-only 224x294 inputs for the registered spacing sensitivity panel."""

import argparse
from pathlib import Path
from unittest.mock import patch

import prepare_tco_matched_spacing as primary
from prepare_tco_final_ln_data import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    with patch.object(primary, "RASTER", (224, 294)):
        manifest = primary.prepare(args.source, args.output)
    manifest["calibration"]["rgb_resize"] = "Lanczos 294x224; separate x/y half-pixel intrinsics resize"
    write_json(args.output / "manifest.json", manifest)
    if args.manifest:
        write_json(args.manifest, manifest)


if __name__ == "__main__":
    main()
