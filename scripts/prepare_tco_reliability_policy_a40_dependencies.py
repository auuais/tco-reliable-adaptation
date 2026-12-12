"""Export and qualify the local-source closure used by the A40 six-site supplement."""
import argparse
import ast
import hashlib
from pathlib import Path
import tarfile

from prepare_tco_reliability_policy_a40_bundle import SOURCE_FILES
from tco_final_ln_protocol import ROOT, seal, sha


def source_closure():
    scripts = ROOT/"scripts"
    pending = [Path(name).stem for name in SOURCE_FILES]
    visited = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        script = scripts/(name + ".py")
        if not script.is_file():
            continue
        visited.add(name)
        tree = ast.parse(script.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                pending.append(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                pending.extend(item.name.split(".")[0] for item in node.names)
    return [scripts/(name+".py") for name in sorted(visited)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovery_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = source_closure()
    files += sorted(path for path in (ROOT / "configs").iterdir() if path.is_file())
    relative = [path.relative_to(ROOT).as_posix() for path in files]
    with tarfile.open(args.recovery_archive, "r:*") as recovery:
        members = set(recovery.getnames())
        overlap = {name: hashlib.sha256(recovery.extractfile(name).read()).hexdigest()
                   for name in relative if name in members}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists():
        with tarfile.open(args.output, "x") as bundle:
            for path, name in zip(files, relative):
                bundle.add(path, arcname=name, recursive=False)
    sources = {}
    with tarfile.open(args.output, "r") as bundle:
        if bundle.getnames() != relative:
            raise ValueError("Existing supplemental sources appear to differ")
        for path, name in zip(files, relative):
            snapshot = bundle.extractfile(name).read()
            if snapshot != path.read_bytes():
                raise ValueError(f"Exact transferred bytes differ: {name}")
            sources[name] = dict(sha256=sha(path),
                                 sha256_lf=hashlib.sha256(snapshot.replace(b"\r\n", b"\n")).hexdigest(),
                                 present_in_recovery=name in overlap,
                                 recovery_sha256=overlap.get(name))
    seal(args.output.with_suffix(".json"), dict(supplement_sha256=sha(args.output),
                                                recovery_sha256=sha(args.recovery_archive),
                                                files=sources))


if __name__ == "__main__":
    main()
