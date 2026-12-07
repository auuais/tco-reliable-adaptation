"""Start the hash-pinned six120 setup and manage detached queue phases on an existing pod."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess
import time

from stage_tco_six120_a40 import ROOT, digest
from tco_one_percent_protocol import ALLOCATOR

REMOTE = "/workspace/tco-six120"
CHECKPOINT = f"{REMOTE}/assets/checkpoints/VGGT-1B"
QUEUE = f"{REMOTE}/repo/scripts/run_tco_six120_a40_queue.py"



def commands(args):
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15",
               "-o", "ServerAliveCountMax=3", "-o", "StrictHostKeyChecking=yes",
               "-o", f"UserKnownHostsFile={args.known_hosts}"]
    if args.identity:
        options += ["-i", str(args.identity)]
    ssh = ["ssh", *options, "-p", str(args.port), args.host]
    scp = ["scp", *options, "-P", str(args.port)]
    return ssh, scp


def upload(args, ssh, scp, files, destination):
    started = time.monotonic()
    names = [Path(file) for file in files]
    for attempt in range(3):
        result = subprocess.run(scp + [*(str(path) for path in names),
                                       f"{args.host}:{destination}/"], check=False, timeout=1200)
        if result.returncode == 0:
            break
        print(f"Upload attempt {attempt + 1} failed for {names[0]}", flush=True)
    else:
        result.check_returncode()
    print(f"Uploaded {[name.name for name in names]} in {time.monotonic() - started:.1f}s", flush=True)


def remote(ssh, command):
    for attempt in range(3):
        try:
            return subprocess.run(ssh + [command], check=True, timeout=40)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            if attempt == 2 or isinstance(error, subprocess.CalledProcessError) and error.returncode != 255:
                raise
            print(f"SSH command retry after {type(error).__name__}", flush=True)
            time.sleep(4)


def detached(ssh, body, name):
    log = f"{REMOTE}/{name}.log"
    pid = f"{REMOTE}/{name}.pid"
    remote(ssh, f"if test -s {pid}; then exit 0; fi; "
                f"nohup bash -lc {shlex.quote('set -euo pipefail; ' + body)} "
                f"</dev/null >{log} 2>&1 & echo $! >{pid}")


def deploy(args, ssh, scp):
    root = args.root
    target = f"{REMOTE}/transfer"
    remote(ssh, f"mkdir -p {target}")
    upload(args, ssh, scp, [root / "bootstrap.sh", ROOT / "scripts/download_assets.py"], target)
    detached(ssh, f"bash {target}/bootstrap.sh checkpoint && bash {target}/bootstrap.sh verify-checkpoint "
                  f"&& touch {REMOTE}/checkpoint.ok", "checkpoint")
    prior = ROOT / ".build/official-a40-transfer"

    def stage_model_input(name):
        files = [root / name]
        if name == "pilot-inputs.tar":
            files += [root / "manifest.json"]
        upload(args, ssh, scp, files, target)
        hashes = "".join(f"{digest(path)}  {path.name}\n" for path in files)
        detached(ssh, f"cd {target}; printf '%s' {shlex.quote(hashes)} | sha256sum -c; "
                      f"tar -xf {name} -C {REMOTE}; "
                      + (f"cp manifest.json {REMOTE}/; " if len(files) == 2 else "")
                      + f"touch {REMOTE}/{name}.ok", name.removesuffix(".tar"))

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(stage_model_input, name) for name in ("pilot-inputs.tar", "remaining-inputs.tar")]
        files = [root / name for name in ("bootstrap-code.tar.gz", "transfer.sha256", "cloud_admission.py")]
        files += [prior / "exact_renderer.tar.gz", ROOT / "cloud/tco_runtime.tar.gz"]
        upload(args, ssh, scp, files, target)
        detached(ssh, f"bash {target}/bootstrap.sh setup && touch {REMOTE}/setup.ok", "setup")
        for future in futures:
            future.result()


def launch(args, ssh):
    phase = args.phase
    stop = float(args.deadline)
    limit = f" --limit {args.limit}" if args.limit else ""
    assets = ("remaining-inputs.tar.ok",) if phase in ("main", "remaining") else ()
    prerequisites = ("setup.ok", "checkpoint.ok", "pilot-inputs.tar.ok", *assets)
    checks = " && ".join(f"test -f {REMOTE}/{file}" for file in prerequisites)
    remote(ssh, checks)
    environment = (f"export PATH=/opt/conda/bin:/usr/local/cuda/bin:$PATH "
                   f"TORCH_EXTENSIONS_DIR={REMOTE}/torch_extensions/py311_cu128 "
                   "HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled MPLBACKEND=Agg "
                   f"OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF={shlex.quote(ALLOCATOR)}")
    detached(ssh, f"{environment}; cd {REMOTE}/repo; "
                  f"python -u {QUEUE} run {REMOTE} {CHECKPOINT} {phase} {stop}{limit}",
             f"worker-{phase}-{int(time.time())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("known_hosts", type=Path)
    parser.add_argument("--identity", type=Path)
    actions = parser.add_subparsers(required=True, dest="action")
    actions.add_parser("deploy")
    launcher = actions.add_parser("launch")
    launcher.add_argument("phase", choices=("pilot", "main", "controls", "remaining"))
    launcher.add_argument("deadline", type=float)
    launcher.add_argument("--limit", type=int)
    args = parser.parse_args()
    ssh, scp = commands(args)
    if args.action == "deploy":
        deploy(args, ssh, scp)
    else:
        launch(args, ssh)


if __name__ == "__main__":
    main()
