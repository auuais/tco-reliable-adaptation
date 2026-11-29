"""Prepare a local model-only SM86 pilot bundle and rehearse renderer import without a GPU."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from run_profiled_d0_local import DOCKER
from run_tco_final_ln_local import mount
from run_tco_two_track_a_local import committed
from run_tco_frontier_portability import KERNEL
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha
from tco_frontier_stage1_gpu import LEDGER, PACKETS


DIR = ROOT/"reports/tco_frontier_v1/portability"
PLAN = ROOT/"manifests/tco_frontier_portability_v1.json"
WORKER = ROOT/"scripts/run_tco_frontier_portability.py"
STORAGE = ROOT/"manifests/tco_frontier_depth_storage_v1.json"


def local_imports(entry):
    # Include imports inside functions, including imports used only by one arm.
    pending,seen = [entry],set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            names = ([node.module] if isinstance(node,ast.ImportFrom) and node.module else
                     [alias.name for alias in node.names] if isinstance(node,ast.Import) else [])
            for name in names:
                source=ROOT/"scripts"/(name.split(".")[0]+".py")
                if source.is_file() and source not in seen:
                    pending.append(source)
    return sorted(seen)


def copy_locked(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        shutil.copyfile(source,target)
    if sha(target)!=sha(source):
        raise ValueError("Previously staged content differs: "+str(target))


def main():
    bundle=DIR/"bundle"
    bundle.mkdir(parents=True,exist_ok=True)
    sources=local_imports(WORKER)
    files=[*sources,PLAN,LEDGER,STORAGE,ROOT/"configs/7scenes_baseline.yaml",ROOT/"configs/diagnostic_profiles.json"]
    committed(*files,Path(__file__))
    for f in files:
        copy_locked(f,bundle/f.relative_to(ROOT))
    upstream=ROOT/"third_party/TCO"
    runtime=read(LEDGER)["runtime"]
    g=lambda *args: subprocess.check_output(["git","-C",str(upstream),*args])
    if g("rev-parse","HEAD").decode().strip()!=runtime["upstream_commit"]:
        raise ValueError("Wrong authors' checkout")
    changed=g("diff","--name-only").decode().splitlines()
    if {f:sha(upstream/f) for f in changed}!=runtime["upstream_modified_files"]:
        raise ValueError("The local TCO source differs from the registered runtime")
    allowed={".py",".json",".yaml",".yml"}
    for name in g("ls-files","-z").decode().split("\0"):
        if name and (Path(name).suffix in allowed or name==".project-root" or "license" in Path(name).name.lower()):
            copy_locked(upstream/name,bundle/"third_party/TCO"/name)
    rooms={name for name,_,_ in read(PLAN)["cases"]}
    chosen={j["room"]:j for j in read(LEDGER)["jobs"] if j["arm"]=="Full10" and j["seed"]==117 and j["room"] in rooms}
    if set(chosen)!=rooms:
        raise ValueError("Unregistered model inputs")
    for j in chosen.values():
        source=PACKETS/"model"/(j["slug"]+".npz")
        if sha(source)!=j["input_file_sha256"]:
            raise ValueError("Exposed input packet changed")
        copy_locked(source,bundle/"model"/source.name)
    binary=bundle/"gsplat_cuda.so"
    cpu=DOCKER+["run","--rm","--network","none","--cpus","1","--entrypoint","python"]
    if not binary.exists():
        subprocess.run(cpu+["--mount","type=volume,source=tco-torch-extensions,target=/cache,readonly",
                       *mount(bundle,"/bundle",True),IMAGE,"-c","import shutil; shutil.copyfile('/cache/py311_cu128/gsplat_cuda/gsplat_cuda.so','/bundle/gsplat_cuda.so')"],check=True)
    if sha(binary)!=KERNEL:
        raise ValueError("Different compiled SM86 renderer")
    # The container receives no device, reference surface, checkpoint or network.
    smoke=("import sys; from pathlib import Path; sys.path.insert(0,'/bundle/scripts'); "
           "from run_tco_frontier_portability import renderer; renderer(Path('/bundle/gsplat_cuda.so')); "
           "import run_tco_fixed_camera, run_tco_frontier_depth_storage_model; "
           "print('Both production workers and the signed renderer loaded without a GPU or reference mount')")
    subprocess.run(cpu+[*mount(bundle,"/bundle"),IMAGE,"-B","-c",smoke],check=True)
    entries={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob("*")) if p.is_file()}
    content_hash=hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()
    tar=DIR/("model_only_"+content_hash[:16]+".tar.gz")
    if not tar.exists():
        with tarfile.open(tar,"x:gz",compresslevel=3) as out:
            for name in entries:
                out.add(bundle/name,arcname=name,recursive=False)
    with tarfile.open(tar,"r:gz") as check:
        if {m.name:hashlib.sha256(check.extractfile(m).read()).hexdigest() for m in check if m.isfile()}!=entries:
            raise ValueError("Transfer archive differs from its contents")
    seal(DIR/"transfer.json",dict(archive_name=tar.name,archive_sha256=sha(tar),bytes=tar.stat().st_size,files=entries,
         upstream_commit=runtime["upstream_commit"],checkpoint_sha256=runtime["checkpoint_sha256"],
         protocol_sha256=sha(PLAN),compute_rental_usd=0))
    print(len(entries),"files",tar.stat().st_size,"bytes. Portable inputs and CPU import verified.")


if __name__=="__main__":
    main()
