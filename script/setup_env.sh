#!/usr/bin/env bash
#
# Create the Python environment used by script/run_caps.sh.
# This script is safe to run again: existing environments are updated in place.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${ROOT_DIR}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-${ROOT_DIR}/.pip-cache}"

usage() {
  cat <<'EOF'
Usage: setup_env.sh [--venv DIR] [--python PYTHON] [--recreate]

Options:
  --venv DIR       Virtual environment path (default: dInfer/.venv)
  --python PYTHON   Python executable used to create it (default: python3)
  --recreate       Remove and recreate only the selected virtual environment
  -h, --help       Show this message

Environment variables VENV_DIR, PYTHON_BIN, and PIP_CACHE_DIR are also accepted.
The installer needs internet access unless all wheels are already cached.
EOF
}

recreate=false
while (($#)); do
  case "$1" in
    --venv) VENV_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --recreate) recreate=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${VENV_DIR}" in
  /|/data|/data/jingyu|/data/jingyu/dInfer)
    printf 'Refusing unsafe virtual-environment path: %s\n' "${VENV_DIR}" >&2
    exit 2
    ;;
esac

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  printf 'Python executable not found: %s\n' "${PYTHON_BIN}" >&2
  exit 2
fi

python_version="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
case "${python_version}" in
  3.10|3.11|3.12) ;;
  *)
    printf 'Python 3.10-3.12 is required; found %s\n' "${python_version}" >&2
    exit 2
    ;;
esac

if [[ "${recreate}" == true && -e "${VENV_DIR}" ]]; then
  resolved_venv="$(realpath -m -- "${VENV_DIR}")"
  resolved_root="$(realpath -m -- "${ROOT_DIR}")"
  case "${resolved_venv}" in
    "${resolved_root}"/.venv|/tmp/dinfer-venv-*|/data/jingyu/*/.venv) ;;
    *)
      printf 'Refusing to recreate unrecognized path: %s\n' "${resolved_venv}" >&2
      exit 2
      ;;
  esac
  rm -rf -- "${resolved_venv}"
fi

mkdir -p "${PIP_CACHE_DIR}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  printf 'Creating virtual environment: %s\n' "${VENV_DIR}"
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

PYTHON="${VENV_DIR}/bin/python"
export PIP_CACHE_DIR

printf 'Updating packaging tools\n'
"${PYTHON}" -m pip install --upgrade pip setuptools wheel

# vLLM provides the distributed/model-parallel APIs imported by eval_dinfer.py.
# Install it first, then apply the exact TIDE versions used by this checkout.
printf 'Installing vLLM and TIDE dependencies\n'
"${PYTHON}" -m pip install "vllm==0.10.2"
"${PYTHON}" -m pip install --upgrade -r "${ROOT_DIR}/python/dinfer/TIDE/requirements.txt"
"${PYTHON}" -m pip install --upgrade \
  "accelerate==1.14.0" \
  "sentencepiece==0.2.1" \
  "einops==0.8.2"

printf 'Installing dInfer from %s\n' "${ROOT_DIR}"
"${PYTHON}" -m pip install --editable "${ROOT_DIR}" --no-deps

printf 'Checking imports\n'
"${PYTHON}" - <<'PY'
import accelerate
import datasets
import evaluate
import lm_eval
import torch
import transformers
import vllm
import dinfer

print("torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("vllm:", vllm.__version__)
print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("accelerate:", accelerate.__version__)
print("dinfer:", dinfer.__file__)
print("CUDA available:", torch.cuda.is_available())
PY

printf '\nEnvironment ready: %s\n' "${VENV_DIR}"
printf 'Run: %s/script/run_caps.sh --limit 1\n' "${ROOT_DIR}"
