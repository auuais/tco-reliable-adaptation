import hashlib
import json
from pathlib import Path
import sys

import gsplat
import torch
from gsplat.cuda._backend import _C


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


assert torch.cuda.device_count() == 1
name = torch.cuda.get_device_name()
assert name == "NVIDIA A40", name
assert torch.cuda.get_device_capability() == (8, 6)
assert torch.cuda.is_bf16_supported(including_emulation=False)
free, total = torch.cuda.mem_get_info()
assert free >= 40 * 2**30
with torch.autocast("cuda", dtype=torch.bfloat16):
    matrix = torch.ones((256, 256), device="cuda")
    result = matrix @ matrix
assert result.dtype == torch.bfloat16 and float(result.mean()) == 256
ext_sha = digest(_C.__file__)
assert ext_sha == "339c0272e544d6a166814cf49e2d21f500eaf9018e69585f1fcaadb5ed3c940e"
wrapper_sha = digest(Path(gsplat.__file__).parent / "cuda/_wrapper.py")
assert wrapper_sha == "b710953ca19e47ac93583e67cb44ea4bb92b97d06ba67ae5d950a71c878dc4e4"
record = dict(status="passed", gpu=name, compute_capability=[8, 6],
              visible=1, bf16_supported=True, total_cuda_bytes=total, free_cuda_bytes=free,
              cuda=torch.version.cuda, torch=torch.__version__, python=sys.version.split()[0],
              renderer_sha256=ext_sha, gsplat_wrapper_sha256=wrapper_sha,
              renderer_path=_C.__file__)
Path(sys.argv[1]).write_text(json.dumps(record, indent=2) + "\n")
