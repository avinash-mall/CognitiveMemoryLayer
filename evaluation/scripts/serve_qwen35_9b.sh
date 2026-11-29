#!/usr/bin/env bash
# Serve official LongMemEval-V2 reader/controller model Qwen/Qwen3.5-9B locally via llama-server
# Uses Q8_0 weights + GPU-offloaded F16 multimodal vision projector on 16 GB+ GPUs.
set -euo pipefail

LLAMA_ROOT="${LLAMA_ROOT:-/nvme/qwen3.8}"
BIN="${LLAMA_BIN:-${LLAMA_ROOT}/llama.cpp/build/bin/llama-server}"
MODEL_DIR="${QWEN35_9B_DIR:-${LLAMA_ROOT}/models/qwen3.5-9b}"
MODEL="${MODEL_DIR}/Qwen3.5-9B-Q8_0.gguf"
MMPROJ="${MODEL_DIR}/mmproj-F16.gguf"

export LD_LIBRARY_PATH="${LLAMA_ROOT}/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}"

HOST="${QWEN_HOST:-127.0.0.1}"
PORT="${QWEN_PORT:-8023}"
ALIAS="${QWEN_ALIAS:-Qwen/Qwen3.5-9B}"
CTX="${QWEN_CTX:-65536}"
PARALLEL="${QWEN_PARALLEL:-2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)     HOST="$2"; shift 2 ;;
    --port)     PORT="$2"; shift 2 ;;
    --alias)    ALIAS="$2"; shift 2 ;;
    --ctx)      CTX="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    *)          shift ;;
  esac
done

echo "Starting ${ALIAS} (Q8_0 + GPU mmproj-F16, ctx=${CTX}, parallel=${PARALLEL}) on http://${HOST}:${PORT}/v1"
exec "$BIN" \
  -m "$MODEL" \
  --mmproj "$MMPROJ" \
  --image-min-tokens 1024 \
  --image-max-tokens 1638 \
  --alias "$ALIAS" \
  --host "$HOST" \
  --port "$PORT" \
  -ngl 99 \
  -fa on \
  --ctx-size "$CTX" \
  --parallel "$PARALLEL" \
  --batch-size 1024 \
  --ubatch-size 512 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --jinja \
  --reasoning-format deepseek \
  --temp 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0 \
  --metrics \
  --fit off
