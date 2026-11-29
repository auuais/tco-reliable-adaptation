"""Read the original sealed Full10 host stack samples without disturbing a running model."""
from collections import Counter
from pathlib import Path
import re

from tco_final_ln_protocol import read, seal, sha
from tco_frontier_stage1_gpu import PRIVATE, PUBLIC


EVIDENCE = PUBLIC / "attempt_cost_replication.json"
BACKUP = PUBLIC / "stage1_gpu/sealed_archive_4120775fbe27a65e.json"
MIRROR = Path("E:/ResearchData/TCO/research_results/tco_frontier_v1/stage1_gpu")
OUTPUT = PUBLIC / "stage1_gpu/original_stack_samples.json"
TICK = re.compile(r"^Timeout \(0:02:30\)!\s*$", re.MULTILINE)
THREAD = re.compile(r"^(?:Current thread|Thread) 0x[0-9A-Fa-f]+ \(most recent call first\):\s*$", re.MULTILINE)
FRAME = re.compile(r'^  File "([^"]+)", line (\d+) in (.+)$', re.MULTILINE)
STEP = re.compile(r"^\s*(\d+)\s*\|", re.MULTILINE)


def location(frame):
    file, line, function = frame
    path = file.split("/workspace/")[-1].split("site-packages/")[-1]
    return f"{path}:{line} {function}"


def in_quaternion(frames):
    return any(p.endswith("/utils/geometry.py") and name in ("mat_to_quat", "_sqrt_positive_part", "standardize_quaternion")
               for p, _, name in frames)


def parse(raw):
    ticks = list(TICK.finditer(raw))
    steps = [(m.start(), int(m[1])) for m in STEP.finditer(raw)]
    samples = []
    for i, tick in enumerate(ticks):
        end = ticks[i+1].start() if i+1 < len(ticks) else len(raw)
        block = raw[tick.end():end]
        stacks = []
        for section in THREAD.split(block)[1:]:
            # A normal log line after the final thread ends its stack.
            lines = []
            for line in section.strip("\n").splitlines():
                frame = FRAME.fullmatch(line)
                if not frame:
                    break
                lines.append(frame.groups())
            if lines:
                stacks.append(lines)
        mains = [s for s in stacks if any(p.endswith("/run_tco_frontier_gpu_model.py") and f == "<module>" for p, _, f in s)]
        if len(mains) > 1:
            raise ValueError("Ambiguous main thread in original MODEL worker")
        main = mains[0] if mains else []
        latest = [value for pos, value in steps if pos < tick.start()]
        samples.append(dict(sample=i+1, last_printed_zero_based_loss=latest[-1] if latest else None,
                            main_top=location(main[0]) if main else None,
                            top_python_frames=[location(s[0]) for s in stacks], main_in_quaternion=in_quaternion(main),
                            any_python_thread_in_quaternion=any(in_quaternion(s) for s in stacks)))
    return samples


def main():
    backup = read(BACKUP)
    private_manifest = MIRROR / "snapshots/sealed_4120775fbe27a65e.json"
    if sha(private_manifest) != backup["snapshot_sha256"]:
        raise ValueError("Changed signed original archive")
    original = read(private_manifest)["files"]
    entries = [r for r in read(EVIDENCE)["rows"] if r["arm"] == "Full10"]
    if len(entries) != 15:
        raise ValueError("Wrong number of original Full10 slots")
    rows = []
    for job in entries:
        for attempt in job["attempts"]:
            folder = PRIVATE / "cases" / job["id"] / f"attempt{attempt['attempt']:02d}"
            output = folder / "stdout.log"
            key = output.relative_to(PRIVATE).as_posix()
            digest = sha(output)
            if (sha(folder / "terminal.json") != attempt["receipt_sha256"] or digest != original[key]["sha256"]
                    or sha(MIRROR / key) != digest):
                raise ValueError("Original attempt log or its immutable second copy changed")
            samples = parse(output.read_text(encoding="utf8", errors="replace"))
            rows.append(dict(id=job["id"], room=job["room"], seed=job["seed"], attempt=attempt["attempt"],
                             status=attempt["status"], wall_seconds=attempt["wall_seconds"], stdout_sha256=digest,
                             terminal_sha256=attempt["receipt_sha256"], samples=samples))
    summaries = {}
    for name in ("all", "timeout", "completed"):
        selected = [r for r in rows if name == "all" or r["status"] == name]
        samples = [s for r in selected for s in r["samples"]]
        main_tops = Counter(s["main_top"] or "main not identified" for s in samples)
        summaries[name] = dict(attempts=len(selected), attempts_with_sample=sum(bool(r["samples"]) for r in selected),
                               samples=len(samples), identifiable_main=sum(s["main_top"] is not None for s in samples),
                               main_in_quaternion=sum(s["main_in_quaternion"] for s in samples),
                               any_thread_in_quaternion=sum(s["any_python_thread_in_quaternion"] for s in samples),
                               main_top_counts=dict(main_tops))
    result = dict(attempt_release_sha256=sha(EVIDENCE), dual_disk_receipt_sha256=sha(BACKUP), summaries=summaries,
                  attempts=rows, rental_compute_usd=0,
                  scope="Original 150-second Python stack sampling on all 19 Full10 attempts. Short runs can emit zero "
                        "samples. A CPU frame can wait for earlier asynchronous CUDA work. Counts do not establish a "
                        "GPU hotspot, kernel duration, paging, or that changing the sampled function fixes a timeout.")
    seal(OUTPUT, result)
    print(summaries)


if __name__ == "__main__":
    main()
