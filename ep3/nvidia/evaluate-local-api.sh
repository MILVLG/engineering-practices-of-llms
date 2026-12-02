#!/usr/bin/env bash
set -euo pipefail
# Evaluate GSM8K + IFEval on 1 GPU (auto-uses vLLM when available + gcc present, else PyTorch llm_ckpt).
# Usage: bash evaluate-local-api.sh <out_dir> <model_path> <model_id> <gpu> [port]

lesson="$(cd "$(dirname "$0")" && pwd)"
out="$(realpath -m "$1")"
checkpoint="$(realpath "$2")"
model_id="$3"
gpu="$4"
port="${5:-18710}"

if [[ -z "${EP3_SHARED_DIR:-}" ]]; then
  for cand in /data/ep3-shared /data/admin1/ep3-shared /data/admin1/ep3; do
    if [[ -d "$cand" ]]; then EP3_SHARED_DIR="$cand"; break; fi
  done
fi
: "${EP3_SHARED_DIR:?Set EP3_SHARED_DIR}"

if [[ -n "${EP3_PYTHON:-}" ]]; then
  PY="$EP3_PYTHON"
elif [[ -x "$EP3_SHARED_DIR/venv/bin/python" ]]; then
  PY="$EP3_SHARED_DIR/venv/bin/python"
elif [[ -x "$EP3_SHARED_DIR/.venv/bin/python" ]]; then
  PY="$EP3_SHARED_DIR/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

ds_cache="${EP3_EVAL_DATASETS:-$EP3_SHARED_DIR/cache/evalscope-datasets}"
[[ -d "$ds_cache" ]] || ds_cache="$EP3_SHARED_DIR/.cache/evalscope-datasets"
nltk_dir="${NLTK_DATA:-$EP3_SHARED_DIR/cache/nltk-data}"
[[ -d "$nltk_dir" ]] || nltk_dir="$EP3_SHARED_DIR/.cache/nltk-data"

directory="$out/accelerated"
cache_root="$out/.cache"
mkdir -p "$directory" "$cache_root/huggingface/datasets" "$cache_root/modelscope" "$cache_root/tmp"

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HOME="$cache_root/huggingface" HF_DATASETS_CACHE="$cache_root/huggingface/datasets" XDG_CACHE_HOME="$cache_root" HF_HUB_DISABLE_XET=1
export MODELSCOPE_CACHE="$cache_root/modelscope" TMPDIR="$cache_root/tmp" NLTK_DATA="$nltk_dir"

server=
trap 'code=$?; if test -n "$server"; then kill -TERM "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi; printf "%s\n" "$code" >"$directory/exit-code"' EXIT

used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
test "$used" -lt 1000

vllm_py="${EP3_VLLM_PYTHON:-$EP3_SHARED_DIR/.cache/venvs/pocket-vllm/bin/python}"
backend="${EVAL_BACKEND:-auto}"
if [[ "$backend" == "auto" ]]; then
  if [[ -x "$vllm_py" ]] && command -v gcc >/dev/null 2>&1; then
    backend="vllm"
  else
    backend="ckpt"
  fi
fi

if [[ "$backend" == "vllm" ]]; then
  python_dev="${EP3_PYTHON_DEV:-$EP3_SHARED_DIR/evaluations/pocket-dolci-20261120-174016/python-dev}"
  if [[ -d "$python_dev/usr/include/python3.10" ]]; then
    export CPATH="$python_dev/usr/include/python3.10:$python_dev/usr/include"
  fi
  export TRITON_CACHE_DIR="$cache_root/vllm-triton" VLLM_CACHE_ROOT="$cache_root/vllm" VLLM_NO_USAGE_STATS=1
  "$vllm_py" -m vllm.entrypoints.openai.api_server \
      --host 127.0.0.1 --port "$port" --model "$checkpoint" --served-model-name "$model_id" \
      --dtype bfloat16 --max-model-len 4096 --max-num-seqs 96 --gpu-memory-utilization .55 \
      --disable-log-requests >"$directory/server.log" 2>&1 &
  server=$!

  for _ in $(seq 1 100); do
      if "$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2)" >/dev/null 2>&1; then
          break
      fi
      kill -0 "$server"
      sleep 2
  done
  "$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$port/health', timeout=2)" >/dev/null

  "$PY" "$lesson/rescore-ifeval.py" eval --model "$model_id" --api-url "http://127.0.0.1:$port/v1/chat/completions" \
      --api-key local --eval-type openai_api --datasets gsm8k ifeval \
      --dataset-hub huggingface --dataset-dir "$ds_cache" \
      --generation-config '{"do_sample":false,"temperature":0,"max_tokens":2048}' \
      --eval-batch-size 96 --work-dir "$directory" --no-timestamp --seed 42 >"$directory/eval.log" 2>&1
else
  "$PY" "$lesson/rescore-ifeval.py" eval --model "$checkpoint" --model-id "$model_id" --eval-type llm_ckpt \
      --model-args '{"precision":"bfloat16","attn_implementation":"sdpa"}' \
      --datasets gsm8k ifeval --dataset-hub huggingface --dataset-dir "$ds_cache" \
      --generation-config '{"do_sample":false,"max_tokens":2048}' \
      --eval-batch-size 32 --work-dir "$directory" --no-timestamp --seed 42 >"$directory/eval.log" 2>&1
fi
