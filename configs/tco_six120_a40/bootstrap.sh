#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/conda/bin:/usr/local/cuda/bin:$PATH"
export TORCH_EXTENSIONS_DIR="/workspace/tco-six120/torch_extensions/py311_cu128"
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled MPLBACKEND=Agg
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
session=/workspace/tco-six120
repo="$session/repo"
assets="$session/assets"
transfer="$session/transfer"
evidence="$repo/reports/tco_six120_a40_v1/environment"
mkdir -p "$session" "$repo" "$assets" "$transfer" "$evidence"

case "${1:-}" in
  checkpoint)
    python -u "$transfer/download_assets.py" --root "$assets" --checkpoint-only
    ;;
  setup|setup-online)
    cd "$transfer"
    if [[ "$1" == setup ]]; then
        sha256sum --check transfer.sha256
    else
        sed '/  tco_runtime.tar.gz$/d' transfer.sha256 | sha256sum --check
        test -f online-runtime.ok
    fi
    python - <<'PY'
import torch, torchvision, sys
assert sys.version_info[:2] == (3, 11), sys.version
assert torch.__version__ == '2.7.1+cu128', torch.__version__
assert torchvision.__version__ == '0.22.1+cu128', torchvision.__version__
PY
    mkdir -p "$session/torch_extensions"
    [[ "$1" != setup ]] || tar -xzf tco_runtime.tar.gz -C "$session"
    tar -xzf bootstrap-code.tar.gz -C "$repo"
    tar -xzf exact_renderer.tar.gz -C "$session/torch_extensions"
    cd "$repo"
    if [[ "$1" == setup ]]; then
        python scripts/install_cloud_runtime.py --runtime "$session/tco-runtime" --record "$evidence/runtime_install.json"
    else
        cp "$transfer/online-runtime.log" "$evidence/runtime_install.log"
    fi
    rev=65387333877723cf99086f7f29089379dd50c59a
    if [[ ! -e third_party/TCO ]]; then
        git init --quiet third_party/TCO
        git -C third_party/TCO remote add origin https://github.com/cvlab-stonybrook/TCO.git
        git -C third_party/TCO fetch --depth 1 origin "$rev"
        git -C third_party/TCO checkout --quiet --detach FETCH_HEAD
    fi
    test "$(git -C third_party/TCO rev-parse HEAD)" = "$rev"
    if git -C third_party/TCO apply --check "$repo/patches/0001-bfloat16-numpy-export.patch"; then
        git -C third_party/TCO apply "$repo/patches/0001-bfloat16-numpy-export.patch"
    else
        git -C third_party/TCO apply --reverse --check "$repo/patches/0001-bfloat16-numpy-export.patch"
    fi
    mkdir -p third_party/TCO/configs/data
    cp configs/upstream_data_depth.yaml third_party/TCO/configs/data/depth.yaml
    cp configs/upstream_data_mv_recon.yaml third_party/TCO/configs/data/mv_recon.yaml
    sha256sum --check environment/official_upstream.sha256
    python - <<'PY'
import hashlib
import importlib.util
from pathlib import Path
base = Path(importlib.util.find_spec("gsplat").origin).parent
backend = base / "cuda/_backend.py"
expected = "03a6e16e27d956a64065f647b5ab755492a056e04d4062f65eecaca65ec98864"
source = backend.read_bytes()
old = b"    from gsplat import csrc as _C"
new = b"""    try:
        _C = _import_module_from_library(
            "gsplat_cuda", os.path.join(os.environ["TORCH_EXTENSIONS_DIR"], "gsplat_cuda"), True
        )
    except ImportError as error:
        raise RuntimeError("Failed to bind the registered gsplat binary") from error"""
if new not in source:
    assert hashlib.sha256(source).hexdigest() == expected
    assert source.count(old) == 1
    backend.write_bytes(source.replace(old, new))
PY
    cd "$TORCH_EXTENSIONS_DIR/gsplat_cuda"
    echo '339c0272e544d6a166814cf49e2d21f500eaf9018e69585f1fcaadb5ed3c940e  gsplat_cuda.so' | sha256sum --check
    cd "$repo"
    python "$session/transfer/cloud_admission.py" "$evidence/admission.json"
    python scripts/probe_renderer.py --output "$evidence/renderer.json"
    nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv > "$evidence/device.csv"
    python -m pip freeze > "$evidence/pip-freeze.txt"
    ;;
  verify-checkpoint)
    cd "$assets/checkpoints/VGGT-1B"
    sha256sum --check <<'PINS'
a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855  config.json
f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e  model.safetensors
PINS
    ;;
  *)
    echo 'Expected checkpoint, setup or verify-checkpoint' >&2
    exit 2
    ;;
esac
