#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Prefer python3.11 (what the repo targets), but fall back to the system python3
# (>=3.11 required). e.g. Ubuntu 24.04 ships 3.12 and has no python3.11 package.
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3.11 || command -v python3.12 || command -v python3 || true)}"
CUSTOM_TOOLS_REPO="${CUSTOM_TOOLS_REPO:-https://github.com/Franri3008/Custom-Tools.git}"
CUSTOM_TOOLS_DIR="${CUSTOM_TOOLS_DIR:-$PROJECT_DIR/../Custom-Tools}"
VLLM_MODEL="${VLLM_MODEL:-google/gemma-4-E2B-it}"
VLLM_SERVED_NAME="${VLLM_SERVED_NAME:-gemma4}"
VLLM_PORT="${VLLM_PORT:-8001}"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.85}"
VLLM_MAX_LEN="${VLLM_MAX_LEN:-8192}"
VLLM_MAX_SEQS="${VLLM_MAX_SEQS:-32}"
VLLM_QUANTIZATION="${VLLM_QUANTIZATION:-fp8}"
VLLM_LOG="${VLLM_LOG:-/tmp/vllm.log}"

say() { printf "\n\033[1;36m==>\033[0m %s\n" "$*"; }
die() { printf "\n\033[1;31merror:\033[0m %s\n" "$*" >&2; exit 1; }

say "[1/5] OS packages"
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq git build-essential curl jq || true
  # Install venv/dev headers for whichever python3 we'll use. python3.11 isn't in
  # every distro's repos, so detect the version and fall back to the generic names.
  pyver="$("${PYTHON_BIN:-python3}" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo 3)"
  sudo apt-get install -y -qq "python${pyver}" "python${pyver}-venv" "python${pyver}-dev" \
    || sudo apt-get install -y -qq python3 python3-venv python3-dev || true
else
  echo "(non-apt system — assuming python3 + git + curl are already present)"
fi

command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "no usable python3 found on PATH (set PYTHON_BIN=…)"

say "[2/5] Custom-Tools sibling checkout"
if [[ ! -d "$CUSTOM_TOOLS_DIR" ]]; then
  git clone --depth 1 "$CUSTOM_TOOLS_REPO" "$CUSTOM_TOOLS_DIR"
else
  echo "(found $CUSTOM_TOOLS_DIR — leaving as is)"
fi

say "[3/5] Python venv"
if [[ ! -d .venv ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
source .venv/bin/activate
pip install -q -U pip wheel

say "[4/5] Project + Custom-Tools (editable)"
pip install -q -r requirements-dev.txt
pip install -q -e "$CUSTOM_TOOLS_DIR"
pip install -q -e .

# Load .env early so we can tell which LLM backend you actually use.
if [[ -f .env ]]; then
  set -a; source .env; set +a
fi

# vLLM is only needed for the local gemma4 backend. With the OpenAI backend it is
# a large, GPU-oriented install that goes unused — skip it unless explicitly asked.
if [[ "${LLM__BACKEND:-openai}" == "vllm" || -n "${INSTALL_VLLM:-}" ]]; then
  say "[5/5] vLLM nightly + transformers-from-source (required for gemma4)"
  pip install -q -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly
  pip install -q --upgrade --force-reinstall --no-deps git+https://github.com/huggingface/transformers.git
  pip install -q --upgrade 'huggingface_hub>=1.0'
  pip install -q --no-deps 'compressed-tensors==0.14.0.1'
else
  say "[5/5] skipping vLLM (LLM__BACKEND=${LLM__BACKEND:-openai}); set INSTALL_VLLM=1 to install it"
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "(logging into huggingface)"
  huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential >/dev/null 2>&1 || true
fi

say "done"
cat <<EOF

  Setup complete (LLM backend: ${LLM__BACKEND:-openai}, taxonomy: ${TAXONOMY:-nace}).

  Next steps:

  1.  Make sure .env has DROPBOX_TOKEN and OPENAI_API_KEY set (OpenAI is used for
      embeddings, and for the LLM when LLM__BACKEND=openai). Pick the taxonomy with
      TAXONOMY=nace|nvidia.

  2.  (Only for LLM__BACKEND=vllm) re-run with INSTALL_VLLM=1 to install vLLM, then
      start the gemma4 server in a separate tmux window — see README "Running vLLM".

  3.  Run the pipeline (use the venv: source .venv/bin/activate):
         python main.py sync && python main.py run-all
EOF
