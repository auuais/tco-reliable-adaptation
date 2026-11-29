"""Mirror fixed-camera GPU evidence and verify every copied byte."""
import argparse
from pathlib import Path
import shutil

from lock_tco_fixed_camera import MANIFEST, MIRROR, PRIVATE, PUBLIC
from tco_final_ln_protocol import read, seal, sha

STAGES = ("cases", "scores", "fixture", "scoring")


def archive_paths():
    for stage in STAGES:
        directory = PRIVATE / stage
        if directory.is_dir():
            yield from sorted(item for item in directory.rglob("*") if item.is_file())


def mirror_file(source, relative, digest):
    destination = MIRROR / relative
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".partial")
        shutil.copy2(source, temporary)
        if sha(temporary) != digest:
            raise ValueError(f"Copy mismatch: {relative}")
        temporary.replace(destination)
    if sha(destination) != digest:
        raise ValueError(f"Mirror mismatch: {relative}")


def archive():
    files = {}
    for source in archive_paths():
        relative = source.relative_to(PRIVATE)
        digest = sha(source)
        mirror_file(source, relative, digest)
        files[relative.as_posix()] = dict(bytes=source.stat().st_size, sha256=digest)
    if not files or not (PUBLIC / "gpu_rows.json").is_file():
        raise RuntimeError("GPU evidence and its compact score rows must exist")
    score_digests = {name: sha(PUBLIC / name) for name in ("gpu_rows.json", "fresh_rows.json")
                     if (PUBLIC / name).is_file()}
    snapshot = dict(rental_compute_usd=0, files=files, registration_sha256=sha(MANIFEST),
                    released_score_sha256=score_digests)
    key = list(score_digests.values())[-1][:16]
    name = f"gpu_{key}.json"
    seal(MIRROR / "snapshots" / name, snapshot)
    receipt = dict(snapshot_sha256=sha(MIRROR / "snapshots" / name), released_score_sha256=score_digests,
                   files=len(files), bytes=sum(row["bytes"] for row in files.values()),
                   registration_sha256=sha(MANIFEST), rental_compute_usd=0, verified_disks=["C:", "E:"])
    seal(PUBLIC / f"gpu_archive_{key}.json", receipt)
    print(receipt)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    archive()
