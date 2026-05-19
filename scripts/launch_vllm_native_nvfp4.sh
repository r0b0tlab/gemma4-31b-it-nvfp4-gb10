#!/usr/bin/env bash
set -euo pipefail
ROOT="."
MODEL="${MODEL:-/path/to/Gemma-4-31B-IT-NVFP4}"
VLLM="${VLLM:-vllm}"
RUN_DIR="${RUN_DIR:-$ROOT/runs/$(date -u +%Y%m%dT%H%M%SZ)-gemma4-31b-it-native-vllm}"
mkdir -p "$RUN_DIR"
echo "$RUN_DIR" > "$ROOT/current_run.txt"
pkill -f 'vllm serve|VLLM::EngineCore' 2>/dev/null || true
fuser -k 8000/tcp 2>/dev/null || true
sleep 3
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$PWD/.cache/vllm}"
export VLLM_NVFP4_GEMM_BACKEND="${VLLM_NVFP4_GEMM_BACKEND:-flashinfer-cutlass}"
export VLLM_USE_FLASHINFER_MOE_FP4="${VLLM_USE_FLASHINFER_MOE_FP4:-1}"
unset VLLM_TEST_FORCE_FP8_MARLIN VLLM_MOE_FORCE_MARLIN || true
{
  echo "RUN_DIR=$RUN_DIR"
  echo "MODEL=$MODEL"
  date -u
  free -h
} | tee "$RUN_DIR/preflight.log"
exec "$VLLM" serve "$MODEL" \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name gemma4-31b-it-nvfp4-native \
  --trust-remote-code \
  --quantization modelopt \
  --language-model-only \
  --max-model-len "${MAX_MODEL_LEN:-8192}" \
  --max-num-seqs "${MAX_NUM_SEQS:-8}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-8192}" \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization "${GPU_UTIL:-0.72}" \
  2>&1 | tee "$RUN_DIR/server.log"
