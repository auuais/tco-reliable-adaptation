"""Compare the sealed clean and trace tensors for each completed KITTI profile cell."""

import argparse
from pathlib import Path

import numpy as np

from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = "tco_kitti_update_profile_v1"
PUBLIC = ROOT / "results" / STUDY
PRIVATE = Path("E:/ResearchData/TCO/runs") / STUDY
ARCHIVES = {
    10: ROOT / "reports/tco_six120_v1/cases/kitti",
    40: PRIVATE.parent / "tco_six120_forty_v1/first/cases/kitti",
}


def compare_arrays(clean, trace):
    if clean.shape != trace.shape or clean.dtype != trace.dtype or clean.size == 0:
        raise ValueError("Readout shape or dtype differs")
    difference = np.abs(trace.astype(np.float64) - clean.astype(np.float64))
    if not np.isfinite(difference).all():
        raise ValueError("Nonfinite readout difference")
    return dict(shape=list(clean.shape), dtype=str(clean.dtype), max_abs=float(np.max(difference)),
                mean_abs=float(np.mean(difference)), rms=float(np.sqrt(np.mean(difference**2))),
                unequal_elements=int(np.count_nonzero(difference)), elements=int(clean.size))


def compare_archives(reference, candidate, name, sha_field):
    paths = [directory / name for _, directory in (reference, candidate)]
    for path, (row, _) in zip(paths, (reference, candidate), strict=True):
        if sha(path) != row[sha_field]:
            raise ValueError(f"Readout archive differs from the sealed receipt: {path}")
    with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError(f"Readout array inventory differs: {name}")
        return {key: compare_arrays(a[key], b[key]) for key in sorted(a.files)}


def compare_outputs(reference, candidate):
    return dict(
        losses=compare_arrays(np.array(reference[0]["losses"]), np.array(candidate[0]["losses"])),
        prediction=compare_archives(reference, candidate, "prediction.npz", "predictions_sha256"),
        readouts=compare_archives(reference, candidate, "readouts.npz", "readouts_sha256"),
    )


def historical_repeat(clean, trace):
    row, _ = clean
    steps, slug, deployment = row["steps"], row["slug"], row["deployment"]
    if steps not in ARCHIVES:
        return None
    if steps == 10:
        attempt = f"six120_kitti_{slug}_{deployment.replace('NativeTCO', 'Full')}"
    else:
        attempt = f"six120forty_kitti_{slug}_{deployment}_first"
    directory = ARCHIVES[steps] / attempt / "attempt01"
    terminal = read(directory / "terminal.json")
    artifact = directory / "model" / "complete.json"
    if terminal["status"] != "completed" or terminal["complete_sha256"] != sha(artifact):
        raise ValueError(f"Historical clean attempt failed verification: {attempt}")
    archived = read(artifact)
    binding = ("input_file_sha256", "input_sha256", "steps", "seed", "lora_lr", "rank", "alpha",
               "runtime", "active_counts", "view_permutations", "cap_mib", "camera_head_calls")
    if archived["profile"] != "clean" or any(archived[k] != row[k] for k in binding):
        raise ValueError(f"Historical clean attempt is not matched: {attempt}")
    baseline = (archived, artifact.parent)
    return dict(archive_attempt=attempt, archive_receipt_sha256=terminal["complete_sha256"],
                archived_vs_fresh_clean=compare_outputs(baseline, clean),
                archived_vs_trace=compare_outputs(baseline, trace))


def compare(rows, private):
    cells = {}
    for row in rows:
        if row["status"] == "completed":
            cells.setdefault((row["slug"], row["deployment"]), {})[row["profile"]] = row
    paired = []
    for profiles in cells.values():
        if set(profiles) != {"clean", "trace"}:
            continue
        clean, trace = profiles["clean"], profiles["trace"]
        clean_source, trace_source = [(row, private / row["attempt_path"] / "model") for row in (clean, trace)]
        paired.append(dict(
            slug=clean["slug"], deployment=clean["deployment"], steps=clean["steps"],
            clean_receipt_sha256=clean["receipt_sha256"], trace_receipt_sha256=trace["receipt_sha256"],
            **compare_outputs(clean_source, trace_source),
            historical_repeat=historical_repeat(clean_source, trace_source),
        ))
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--rows", type=Path, default=PUBLIC / "rows.json")
    parser.add_argument("--out", type=Path, default=PUBLIC / "trace_clean_readout_deltas.json")
    args = parser.parse_args()
    source = read(args.rows)
    paired = compare(source["rows"], args.private)
    seal(args.out, dict(study_sha256=source["study_sha256"], complete=source["complete"], pairs=paired))
    print(f"Compared {len(paired)} clean/trace pairs")


if __name__ == "__main__":
    main()
