#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON_BIN:-python3.11}
venv_root=${GBM_M4_ENV:-"$repo_root/.venv-scgpt-cpu"}

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  printf '%s\n' 'This bootstrap is for Apple Silicon macOS.' >&2
  exit 2
fi
if ! command -v "$python_bin" >/dev/null 2>&1; then
  printf 'Python 3.11 is unavailable: %s\n' "$python_bin" >&2
  exit 2
fi
if [[ ! -d "$venv_root" ]]; then
  "$python_bin" -m venv "$venv_root"
fi

"$venv_root/bin/python" -m pip install --upgrade pip setuptools wheel
"$venv_root/bin/python" -m pip install --no-cache-dir torch==2.3.1
"$venv_root/bin/python" -m pip install --no-cache-dir --no-deps torchtext==0.18.0
"$venv_root/bin/python" -m pip install --no-cache-dir --no-deps scgpt==0.2.4
"$venv_root/bin/python" -m pip install --no-cache-dir -r "$repo_root/requirements-a100.txt"
"$venv_root/bin/python" -m pip install --no-cache-dir -e "$repo_root"

"$venv_root/bin/python" - <<'PY'
import platform
import torch
import torchtext
from scgpt.model import TransformerModel
from scgpt.tokenizer.gene_tokenizer import GeneVocab

if platform.machine() != "arm64" or not torch.__version__.startswith("2.3."):
    raise SystemExit("Expected Apple Silicon and torch 2.3.x")
if not torchtext.__version__.startswith("0.18."):
    raise SystemExit("Expected torchtext 0.18.x")
print({
    "machine": platform.machine(),
    "torch": torch.__version__,
    "torchtext": torchtext.__version__,
    "threads": torch.get_num_threads(),
    "scgpt_model": TransformerModel.__name__,
    "vocabulary": GeneVocab.__name__,
})
PY

printf 'M4 CPU environment ready: %s\n' "$venv_root"
printf 'Activate with: source %s/bin/activate\n' "$venv_root"
