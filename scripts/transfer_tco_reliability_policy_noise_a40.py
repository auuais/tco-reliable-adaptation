"""Transfer candidate jobs to an already authorized A40, with RGB/priors only."""
import argparse
from pathlib import Path
import shutil

from run_tco_camera_reliability_policy_noise import SCRATCH, completed, jobs, make_job
from tco_final_ln_protocol import read, seal, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("export", "import"))
    parser.add_argument("panel", choices=("noise", "policy"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    if args.phase == "export":
        cases = []
        for row, method in jobs(args.panel):
            task, _ = make_job(args.panel, row, method)
            if args.panel == "noise" and completed(SCRATCH/args.panel/task["id"], task):
                continue
            packet = Path(row["packet"])
            target = root / "inputs" / task["input_file_sha256"] / "packet.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(packet, target)
            if sha(target) != task["input_file_sha256"]:
                raise ValueError(f"Transfer packet changed: {task['id']}")
            folder = root / "jobs" / task["id"]
            seal(folder/"job.json", task)
            cases.append(dict(id=task["id"], job=(folder/"job.json").relative_to(root).as_posix(),
                              packet=target.relative_to(root).as_posix()))
        seal(root/f"{args.panel}_queue.json", dict(cases=cases))
        return
    for row, method in jobs(args.panel):
        task, _ = make_job(args.panel, row, method)
        folder = root / "jobs" / task["id"]
        source = folder / "model"
        worker_receipt = source / "complete.json"
        if not worker_receipt.is_file():
            continue
        attempts = sorted((folder/"attempts").glob("terminal_*.json"))
        if not attempts:
            raise ValueError(f"Successful-looking worker output lacks a terminal receipt: {task['id']}")
        remote_terminal = attempts[-1]
        remote = read(remote_terminal)
        if remote["status"] != "completed":
            continue
        original_job = read(folder/"job.json")
        output = read(worker_receipt)
        if (original_job != task or any(output.get(key) != value for key, value in task.items())
                or remote["id"] != task["id"] or remote["process_code"] != 0
                or sha(worker_receipt) != remote["receipt_sha256"]
                or output["completed_adam_updates"] != task["steps"]
                or output["runtime"]["gpu"] != "NVIDIA A40" or output["cap_mib"] != 8960):
            raise ValueError(f"Transferred execution lineage disagrees with the registered task: {task['id']}")
        for name, key in (("prediction.npz", "predictions_sha256"), ("readouts.npz", "readouts_sha256")):
            if sha(source/name) != output[key]:
                raise ValueError(f"Transferred model output digest mismatch: {task['id']}/{name}")
        suffix = remote_terminal.stem.removeprefix("terminal_")
        remote_log = remote_terminal.with_name(f"log_{suffix}.txt")
        if sha(remote_log) != remote["log_sha256"]:
            raise ValueError(f"Transferred model log digest mismatch: {task['id']}")
        home = SCRATCH / (args.panel + "_a40" if args.panel == "policy" else args.panel) / task["id"]
        if completed(home, task):
            continue
        target = home / f"attempt_{len(list(home.glob('attempt_*'))) + 1:02d}"
        target.mkdir(parents=True, exist_ok=False)
        shutil.copytree(source, target/"model")
        shutil.copyfile(remote_terminal, target/"a40_terminal.json")
        shutil.copyfile(remote_log, target/"a40_worker.log")
        seal(target/"job.json", task)
        seal(target/"terminal.json", dict(status="completed", receipt_sha256=sha(target/"model"/"complete.json"),
                                         a40_terminal_sha256=sha(target/"a40_terminal.json"),
                                         a40_log_sha256=sha(target/"a40_worker.log"),
                                         execution_host="A40", billing="RunPod session receipt"))
        completed(home, task)


if __name__ == "__main__":
    main()
