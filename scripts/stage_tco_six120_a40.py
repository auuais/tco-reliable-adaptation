"""Stage the registered six120 A40 queue and reference-free model packets."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("argoverse2", "arkitscenes", "kitti", "scenenn", "sun3d", "tum_rgbd")
RATES = (0.0003, 0.001)
PILOT_SLUGS = (
    "av2__d5d6f11c_3026_3e0e_9d67_c111233e22de",
    "arkit__421845__42444953__224995154",
    "kitti__2011_09_30_drive_0016",
    "scenenn__521",
    "sun3d__brown_cogsci_1__brown_cogsci_1__seq-01__0",
    "tum_rgbd__freiburg3_large_cabinet__w04",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as source:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: source.read(2**20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def order_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def rotated(values, offset):
    offset %= len(values)
    return values[offset:] + values[:offset]


def jobs_for(window, pilot, missing, offset):
    arms = [("FrozenVGGT", 0, None, "frozen")]
    arms += [(arm + str(steps), steps, rate, profile)
             for rate in RATES for steps in (10, 40)
             for arm, profile in (("TCO", "strict_native"), ("PackedStorage", "packed_storage"))]
    for arm, steps, rate, profile in rotated(arms, offset):
        yield job(window, arm, steps, rate, profile, 7, "primary", pilot, missing)
    if pilot:
        for steps in (10, 40):
            yield job(window, "TCO" + str(steps), steps, RATES[0], "common_retained_taps",
                      7, "bridge", pilot, missing)
        for seed in (7, 42):
            for arm, steps, rate, profile in rotated(arms[5:], offset + int(seed == 42)):
                yield job(window, arm, steps, rate, profile, seed, f"repeat{seed}", pilot, missing)


def job(window, arm, steps, rate, profile, seed, cohort, pilot, missing):
    fields = ("dataset", "slug", "site_group", "room", "frames", "raster",
              "input_file_sha256", "input_sha256", "model_rgb_sha256", "reference_file_sha256",
              "reference_sha256")
    job_id = f"{window['slug']}--{arm}--{rate if rate is not None else 'none'}--{cohort}"
    return {**{key: window[key] for key in fields if key in window}, "job_id": job_id,
            "arm": arm, "steps": steps, "lr": rate, "seed": seed, "pilot": pilot,
            "cohort": cohort, "execution_profile": profile, "legacy_missing": missing}


def stage(out):
    manifests = ROOT / "manifests/tco_six120_v1"
    public = read(ROOT / "results/tco_six120_v1/public/registration.json")["datasets"]
    previous = read(ROOT / "results/tco_six120_forty_v1/completion_only/public/attempts_and_selection.json")["datasets"]
    windows = {}
    inputs = {}
    missing = set()
    for dataset, expected in zip(DATASETS, PILOT_SLUGS):
        shard = manifests / f"{dataset}.json"
        assert digest(shard) == public[dataset]["manifest_sha256"], shard
        reg = read(shard)
        roster = [row[0] for row in reg["schedule"]]
        unmatched = {slug for slug, selections in previous[dataset]["selections"].items()
                     if selections["through_completion"]["geometry_pass"] is None}
        missing.update(unmatched)
        pool = [window["slug"] for window in roster
                if dataset not in {"arkitscenes", "scenenn"} or window["slug"] in unmatched]
        assert min(pool, key=lambda slug: order_hash(f"six120-a40-pilot-v1/{dataset}/{slug}")) == expected
        assert len(roster) == 20
        for window in roster:
            slug = window["slug"]
            path = Path(reg["packets"]) / "model" / f"{slug}.npz"
            assert digest(path) == window["input_file_sha256"], path
            assert slug not in windows and len(window["frames"]) == 5
            windows[slug] = window
            inputs[slug] = path
    assert len(windows) == 120 and len(missing) == 21, len(missing)
    regular = {dataset: sorted((slug for slug, w in windows.items()
                                if w["dataset"] == dataset and slug not in PILOT_SLUGS),
                               key=lambda slug: order_hash(f"six120-a40-run-v1/{dataset}/{slug}"))
               for dataset in DATASETS}
    order = [(slug, offset) for offset, slug in enumerate(PILOT_SLUGS)]
    order.extend((slug, position + dataset_index)
                 for position, row in enumerate(zip(*regular.values()), 1)
                 for dataset_index, slug in enumerate(row))
    queue = [job for slug, offset in order
             for job in jobs_for(windows[slug], slug in PILOT_SLUGS, slug in missing, offset)]
    queue.sort(key=lambda job: (not job["pilot"], job["cohort"] != "primary"))
    assert len(queue) == len({job["job_id"] for job in queue}) == 1140
    assert sum(job["pilot"] and job["cohort"] == "primary" for job in queue) == 54
    out.mkdir(parents=True, exist_ok=True)
    write(out / "manifest.json", {"study": "tco_six120_a40_v1", "timeout_seconds": 210, "jobs": queue})
    for pilot, name in ((True, "pilot-inputs.tar"), (False, "remaining-inputs.tar")):
        with tarfile.open(out / name, "w") as bundle:
            for slug, path in sorted(inputs.items()):
                if (slug in PILOT_SLUGS) == pilot:
                    bundle.add(path, arcname=f"inputs/{slug}.npz")
    print(f"Staged {len(queue)} jobs and {len(inputs)} validated RGB/camera packets", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    stage(parser.parse_args().out)
