"""Make and reverify a byte-for-byte second local copy of both frozen input cohorts."""
from pathlib import Path
import shutil

from prepare_tco_frontier_fresh import PREP, PUB, ROOT, STUDY, read, seal, sha


def archive():
    backup=ROOT/"reports"/STUDY/"fresh_input_backup"
    inventories={s:read(PUB/f"fresh_{s}_packets.json") for s in ("arkit","hypersim")}
    rows=[r for roster in inventories.values() for r in roster["rooms"]]
    expected={role+"/"+r["slug"]+".npz":r[key] for role,key in (("model","input_file_sha256"),("reference","reference_file_sha256")) for r in rows}
    paths=[f for k in ("model","reference","arkit_publisher","hypersim_publisher") for f in (PREP/k).rglob("*") if f.is_file()]
    files={}
    for src in sorted(paths):
        rel=src.relative_to(PREP).as_posix()
        digest=sha(src)
        if rel.split("/")[0] in ("model","reference") and expected.get(rel)!=digest:
            raise ValueError("Unsigned or unregistered model/reference packet: "+rel)
        dst=backup/rel
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            partial=dst.with_suffix(dst.suffix+".partial")
            shutil.copyfile(src,partial)
            if sha(partial)!=digest:
                raise ValueError("Fresh private backup copy failed")
            partial.replace(dst)
        if sha(dst)!=digest:
            raise ValueError("Saved second copy disagrees: "+rel)
        files[rel]=dict(sha256=digest,bytes=src.stat().st_size)
    if len(expected)!=24 or set(expected)-set(files):
        raise ValueError("Missing registered packet")
    seal(PUB/"fresh_input_mirror.json",dict(study=STUDY,private_volumes=["E","C"],file_count=len(files),
         bytes=sum(v["bytes"] for v in files.values()),files=files,roster_sha256={k:sha(PUB/f"fresh_{k}_packets.json") for k in inventories},
         dense_files_published=False,model_scores_opened=False,rental_compute_usd=0))


if __name__=="__main__":
    archive()
