#!/usr/bin/env bash
set -euo pipefail

VLLM_CONDA_ENV="${VLLM_CONDA_ENV:-python3}"
VLLM_CACHE_HOME="${VLLM_CACHE_HOME:-$HOME/.cache/opgg-ai-agent-vllm}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_MODEL="${VLLM_MODEL:-BAAI/bge-m3}"
VLLM_SERVED_MODEL_NAME="${VLLM_SERVED_MODEL_NAME:-bge-m3}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.60}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
HF_HOME="${HF_HOME:-$VLLM_CACHE_HOME/huggingface}"

# Default served model flag resolves to: --served-model-name bge-m3
if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required in WSL." >&2
  exit 1
fi

if ! conda env list | awk '{print $1}' | grep -qx "$VLLM_CONDA_ENV"; then
  echo "Conda environment $VLLM_CONDA_ENV not found." >&2
  echo "Run scripts/vllm/install_bge_m3_wsl.ps1 first." >&2
  exit 1
fi

export HF_HOME

exec conda run --no-capture-output -n "$VLLM_CONDA_ENV" python -m vllm.entrypoints.cli.main serve "$VLLM_MODEL" \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  --runner pooling \
  --served-model-name "$VLLM_SERVED_MODEL_NAME" \
  --hf-overrides '{"architectures": ["BgeM3EmbeddingModel"]}' \
  --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
  --max-model-len "$VLLM_MAX_MODEL_LEN"
