#!/usr/bin/env bash
# Set up the dev environment (WSL2 / Linux): bash scripts/setup.sh
#
# Environment variables:
#   VENV_DIR          virtualenv location (default ~/.venvs/vsa)
#   TORCH_INDEX       PyTorch wheel index (default cu124)
#   UV_DEFAULT_INDEX  index for other packages
set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/.venvs/vsa}"
PY_VER="3.11"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"

cd "$(dirname "$0")/.."

echo "==> [1/4] Checking GPU"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "Error: nvidia-smi not found."
  echo "On WSL, run 'wsl -l -v' in PowerShell and make sure VERSION is 2;"
  echo "if it is 1, run 'wsl --set-version Ubuntu 2' and retry."
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "==> [2/4] Preparing Python environment (uv + venv)"
# uv instead of conda (conda segfaults on this machine)
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv"
  python3 -m pip install --user --quiet uv 2>/dev/null \
    || curl -LsSf https://astral.sh/uv/install.sh | sh
  hash -r
fi
uv --version

if [ ! -x "$VENV_DIR/bin/python" ]; then
  # Prefer 3.11, fall back to any local Python >= 3.9
  uv venv --seed --python "$PY_VER" "$VENV_DIR" \
    || uv venv --seed --python ">=3.9" "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python --version

echo "==> [3/4] Installing Python packages"
# PyTorch ships a matching Triton; do not upgrade it separately
uv pip install torch --index-url "$TORCH_INDEX"
uv pip install pytest numpy pandas matplotlib

python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
print("gpu  ", torch.cuda.get_device_name(0))
import triton
print("triton", triton.__version__)
PY

echo "==> [4/4] Recording environment and running correctness tests"
python scripts/collect_env.py
python -m pytest -q

cat <<MSG

Done. In each new terminal, first run:
    source ${VENV_DIR}/bin/activate
Then run the first benchmark:
    python -m benchmarks.sweep_seq_len
    python -m benchmarks.plot_seq_len
MSG
