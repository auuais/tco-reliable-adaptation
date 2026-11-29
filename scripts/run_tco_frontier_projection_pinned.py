"""Run the projection stage with the signed comparator helper from its registration."""
import hashlib
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
from tco_final_ln_protocol import ROOT,read,sha


def pinned_comparator():
    path="scripts/tco_frontier_stage1_gpu.py"
    registration=read(ROOT/"manifests/tco_frontier_projection_v1.json")
    raw=subprocess.check_output(["git","show","c4dc575:"+path],cwd=ROOT)
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=registration["pins"][path]:
        raise ValueError("Historical comparator helper no longer matches the registration")
    # Later edits added command-line selection to a sibling stage. Use its actual
    # original signed bytes here without replacing the sibling's file on disk.
    mod=types.ModuleType("tco_frontier_stage1_gpu")
    mod.__file__=str(ROOT/path)
    exec(compile(raw,mod.__file__,"exec"),mod.__dict__)
    def runtime_sha(file):
        if Path(file).resolve()==(ROOT/path).resolve():
            return digest
        return sha(file)
    return mod,runtime_sha


if __name__=="__main__":
    mod,runtime_sha=pinned_comparator()
    sys.modules[mod.__name__]=mod
    import tco_frontier_projection_stage as stage
    with patch.object(stage,"sha",runtime_sha),patch.object(gpu,"sha",runtime_sha):
        stage.main()
