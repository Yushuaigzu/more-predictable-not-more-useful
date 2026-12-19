#!/usr/bin/env bash
# Server only. Supply validated interpreters and one idle GPU index.
# Run from the dedicated copy. Default stops after M1. THROUGH=M6 runs in order
# and stops at any failed gate. Never starts the full A1 run.
set -euo pipefail
: "${CLIENT_PYTHON:?}" "${SERVING_PYTHON:?}" "${GPU_INDEX:?}"
cd -- "$(dirname -- "$0")/.."
base="$(cd ../.. && pwd -P)"
[[ "$base" -ef "$PWD/../.." && "$PWD" == "$base/code/idiolects" ]]
export IDIOLECTS_DATA="$base/data"
export IDIOLECTS_RESULTS="$base/data/results"
[[ "$CLIENT_PYTHON" = /* && "$SERVING_PYTHON" = /* && "$GPU_INDEX" =~ ^[0-9]+$ ]]
[[ -d "$IDIOLECTS_DATA/tokenizers" && -d "$IDIOLECTS_RESULTS/dialects_v2/test-d" ]]
[[ ! -L "$base/runtime" ]]
mkdir -p "$base/runtime"
cache="$(mktemp -d "$base/runtime/XXXXXX")"
export TMPDIR="$cache" HF_HOME="$cache/hf" XDG_CACHE_HOME="$cache/xdg" XDG_CONFIG_HOME="$cache/conf"
export VLLM_CACHE_ROOT="$cache/vllm" VLLM_CONFIG_ROOT="$cache/vllm-conf" TRITON_CACHE_DIR="$cache/triton"
export TORCH_HOME="$cache/torch" CUDA_CACHE_PATH="$cache/cuda" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false NO_PROXY=localhost no_proxy=localhost
unset IDIOLECTS_MODEL_RUNTIME
[[ -x "$CLIENT_PYTHON" && -x "$SERVING_PYTHON" ]]
exec "${CLIENT_PYTHON:?}" -B -m graph_notes.smoke --gpu "$GPU_INDEX" --through "${THROUGH:-M1}"
