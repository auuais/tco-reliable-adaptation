"""Lock and prepare candidate policy sites using publisher metadata and isolated packets."""
import argparse
import itertools
from pathlib import Path

import prepare_tco_five_view_avg_lora as fresh
from tco_final_ln_protocol import ROOT, read, seal, sha

STUDY = "tco_camera_reliability_v1"
PUB = ROOT / "results" / STUDY / "policy"
PREP = Path("E:/ResearchData/TCO/preparation") / STUDY
EXPOSURE = PREP / "exposure"


def main(dataset, phase):
    fresh.STUDY = STUDY
    fresh.PUB = EXPOSURE
    fresh.PREP = PREP
    fresh.ar.SOURCE = PREP / "arkit_publisher"
    fresh.hs.CACHE = Path("E:/ResearchData/TCO/preparation/tco_five_view_avg_lora_v1/hypersim_publisher")
    lock = PUB / f"{dataset}_window_lock.json"
    if phase == "lock":
        candidates, pins, revision = fresh.selection(dataset)
        excluded = []
        chooser = fresh.lock_arkit if dataset == "arkit" else fresh.lock_hypersim
        windows = list(itertools.islice(chooser(candidates, excluded), 3))
        if len(windows) != 3:
            raise RuntimeError(f"Only {len(windows)} eligible publisher groups for {dataset}")
        seal(lock, dict(dataset=dataset, windows=windows, exclusions=excluded, publisher_revision=revision,
                        publisher_metadata_sha256=pins, exposure_sha256=sha(EXPOSURE/"fresh_exposure.json"),
                        rule="First eligible five-view publisher window in each of the first three distinct unexposed site groups"))
        return
    fresh.ar.require_committed(lock)
    rows = []
    for window in read(lock)["windows"]:
        if dataset == "arkit":
            row, _ = fresh.prepare_arkit(window)
        else:
            row, _ = fresh.prepare_hypersim(window)
        rows.append(row)
    seal(PUB / f"{dataset}_packets.json", dict(dataset=dataset, window_lock_sha256=sha(lock), windows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("arkit", "hypersim"))
    parser.add_argument("phase", choices=("lock", "prepare"))
    args = parser.parse_args()
    main(args.dataset, args.phase)
