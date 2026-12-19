#!/usr/bin/env bash
# Source at the WORK root. Each job gets private, disposable work files.
set -euo pipefail
umask 077
[[ -d code/idiolects && -d data/scores && "$(pwd -P)" == "$PWD" ]]
[[ ! -L runtime && ! -L data && ! -L data/scores && ! -L logs ]]
[[ ! -L results && ! -L results/scoring_reports && ! -L work ]]
export CLIENT_PYTHON="$HOME/project/environments/client/bin/python"
export SERVING_PYTHON="$HOME/project/runtime/bin/python"
export PATH="$HOME/project/environments/client/bin:$PATH"
export IDIOLECTS_DATA="$PWD/data"
export IDIOLECTS_RESULTS="$PWD/data/results"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
[[ ! -L ipc ]]
mkdir -p ipc runtime work logs results/scoring_reports
# A UUID-named local vLLM socket must fit in 107 bytes even after HOME expansion.
export VLLM_RPC_BASE_PATH="$PWD/ipc"
[[ $(("${#VLLM_RPC_BASE_PATH}"+37)) -le 107 ]]
unset IDIOLECTS_MODEL_RUNTIME PYTHONPATH
scratch="$(mktemp -d "$PWD/runtime/XXXXXX")"
export TMPDIR="$scratch" HF_HOME="$scratch/hf" XDG_CACHE_HOME="$scratch/xdg" XDG_CONFIG_HOME="$scratch/conf"
export VLLM_CACHE_ROOT="$scratch/vllm" VLLM_CONFIG_ROOT="$scratch/vllm-conf" TRITON_CACHE_DIR="$scratch/triton"
export TORCH_HOME="$scratch/torch" CUDA_CACHE_PATH="$scratch/cuda" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export IDIOLECTS_CACHE="$scratch/disabled.sqlite" NUMBA_CACHE_DIR="$scratch/numba" MPLCONFIGDIR="$scratch/mpl"
export TORCH_EXTENSIONS_DIR="$scratch/ext" PYTORCH_KERNEL_CACHE_PATH="$scratch/kernels"
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export VLLM_HOST_IP=127.0.0.1
