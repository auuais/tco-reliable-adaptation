"""Assemble the private A40 startup assets using the prior exact renderer/runtime."""
import argparse
import ast
from pathlib import Path
import tarfile

from stage_tco_six120_a40 import ROOT, digest

PRIOR = ROOT / ".build/official-a40-transfer"
CONFIG = ROOT / "configs/tco_six120_a40"


def build(out):
    seeds = ("run_tco_six120_a40_model", "run_tco_six120_a40_queue", "download_assets",
             "install_cloud_runtime", "probe_renderer")
    modules = list(seeds)
    staged = {}
    while modules:
        module = modules.pop()
        relative = f"scripts/{module}.py"
        path = ROOT / relative
        if relative in staged or not path.is_file():
            continue
        staged[relative] = path
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                modules.extend(alias.name.split(".")[0] for alias in node.names)
    for path in (ROOT / "configs").glob("*.yaml"):
        staged[path.relative_to(ROOT).as_posix()] = path
    for relative in ("configs/diagnostic_profiles.json", "patches/0001-bfloat16-numpy-export.patch"):
        staged[relative] = ROOT / relative
    staged["environment/official_upstream.sha256"] = CONFIG / "official_upstream.sha256"
    archive = out / "bootstrap-code.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=3) as bundle:
        for relative, path in sorted(staged.items()):
            bundle.add(path, arcname=relative)

    for name in ("bootstrap.sh", "cloud_admission.py"):
        (out / name).write_bytes((CONFIG / name).read_bytes())
    files = (("bootstrap-code.tar.gz", archive), ("exact_renderer.tar.gz", PRIOR / "exact_renderer.tar.gz"),
             ("tco_runtime.tar.gz", ROOT / "cloud/tco_runtime.tar.gz"))
    checksums = "".join(f"{digest(path)}  {name}\n" for name, path in files)
    (out / "transfer.sha256").write_bytes(checksums.encode())
    print(f"Packaged {len(staged)} files, {archive.stat().st_size} bytes of code")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
