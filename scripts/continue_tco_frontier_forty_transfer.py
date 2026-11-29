"""Resume registered 40-step pairs, score between timed runs, and publish the figures."""
import argparse
import subprocess
import sys

from run_tco_frontier_40step import PRIVATE, PUBLIC, verify
from tco_final_ln_protocol import ROOT, read


MILESTONES = (1, 2, 5, 15)
FIGURES = ("forty_standard_vs_packed.png", "forty_standard_vs_packed.pdf", "ten_to_forty.png",
           "ten_to_forty.pdf", "transfer.json", "README.md")


def run_script(script, *args):
    subprocess.run([sys.executable, "-B", "-u", "scripts/" + script, *args], cwd=ROOT, check=True)


def publish(paths, title):
    paths = [p.relative_to(ROOT).as_posix() for p in paths]
    subprocess.run(["git", "add", "--", *paths], cwd=ROOT, check=True)
    changed = subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths], cwd=ROOT).returncode
    if changed == 1:
        subprocess.run(["git", "diff", "--cached", "--check", "--", *paths], cwd=ROOT, check=True)
        subprocess.run(["git", "commit", "--only", "-m", title, "--", *paths], cwd=ROOT, check=True)
    elif changed:
        raise RuntimeError("Unable to check the staged evidence files")


def publish_milestone(n):
    sources = [PUBLIC / f"pairs_{n:02d}.json", PUBLIC / f"reports_{n:02d}.json"]
    if not all(p.is_file() for p in sources):
        raise ValueError("Model pairs must finish CPU scoring before publication")
    latest = PUBLIC / "gpu_rows.json"
    if latest.read_bytes() == sources[0].read_bytes():
        sources.append(latest)
    publish(sources, f"Publish {n} of 15 matched forty-update TCO pairs")
    if n in (1, 6, 11, 15):
        scale = PUBLIC / f"courtyard_scale_{n:02d}.json"
        run_script("replay_tco_frontier_courtyard_forty_scale.py", "--pairs", str(n), "--publish")
        publish([scale], f"Compare starting and final Courtyard scale on the {n}-pair release")
    if n in MILESTONES:
        dest = PUBLIC / "figures" / f"pairs_{n:02d}"
        plots = [dest / name for name in FIGURES]
        if not all(p.is_file() for p in plots):
            run_script("plot_tco_frontier_forty_transfer.py", "--pairs", str(n))
        publish(plots, f"Publish measured ten- and forty-step figures after {n} pairs")
    subprocess.run(["git", "push", "origin", "main"], cwd=ROOT, check=True)


def disposition(job):
    paths = sorted((PRIVATE / "cases" / job["id"]).glob("attempt[0-9][0-9]"))
    if not paths:
        return "pending"
    if len(paths) != 1 or not (paths[0] / "terminal.json").is_file():
        raise RuntimeError("A separate model process may still own " + job["id"] + ". Inspect its live handle before resuming.")
    record = read(paths[0] / "terminal.json")
    if record["id"] != job["id"] or not record["stopped"] or record["status"] not in ("completed", "timeout", "oom"):
        raise RuntimeError("Inspect the preserved attempt for " + job["id"])
    return record["status"]


def main(through, upload):
    plan = verify()
    jobs = plan["jobs"]
    for i in range(through):
        n = i + 1
        pair = jobs[2*i:2*i+2]
        if len(pair) != 2 or len({(j["dataset"], j["room"], j["seed"]) for j in pair}) != 1:
            raise ValueError("The registered consecutive jobs must form one room/seed pair")
        if (PRIVATE / "PAUSE").is_file():
            print("Paused at the registered case boundary.", flush=True)
            return
        pending = sum(disposition(j) == "pending" for j in pair)
        if pending:
            print(f"Running pair {n}/15: {pair[0]['room']}, seed {pair[0]['seed']}", flush=True)
            launcher = "run_tco_frontier_40step.py" if n == 1 else "run_tco_frontier_40step_amended.py"
            run_script(launcher, "run", "--batch", pair[0]["batch"], "--limit", str(pending))
        if any(disposition(j) == "pending" for j in pair):
            if (PRIVATE / "PAUSE").is_file():
                return
            raise RuntimeError("The requested next pair is still pending")
        report = PUBLIC / f"reports_{n:02d}.json"
        if not report.is_file():
            run_script("score_tco_frontier_forty_pairs.py", "score")
        if read(report)["scored_pairs"] != n:
            raise ValueError("Published score does not cover this pair count")
        if upload:
            publish_milestone(n)
        print(f"Scored {n}/15 pairs.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=range(1,16), default=15, help="Stop after this registered pair count")
    parser.add_argument("--publish", action="store_true", help="Commit and push scored releases and milestone figures to origin/main")
    opts = parser.parse_args()
    main(opts.through, opts.publish)
