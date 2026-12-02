#!/usr/bin/env bash
set -euo pipefail
# Evaluate HumanEval on 1 GPU using isolated sandbox (bwrap+seccomp on host, prlimit+seccomp in Docker).
# Usage: bash evaluate-humaneval.sh <out_dir> <model_path> <model_id> <gpu>

lesson="$(cd "$(dirname "$0")" && pwd)"
out="$(realpath -m "$1")"
checkpoint="$(realpath "$2")"
model_id="$3"
gpu="$4"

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

directory="$out/humaneval"
cache_root="$out/.cache"
mkdir -p "$directory" "$cache_root/huggingface/datasets" "$cache_root/modelscope" "$cache_root/tmp"

export HF_HOME="$cache_root/huggingface" HF_DATASETS_CACHE="$cache_root/huggingface/datasets" HF_HUB_DISABLE_XET=1
export XDG_CACHE_HOME="$cache_root" MODELSCOPE_CACHE="$cache_root/modelscope" TMPDIR="$cache_root/tmp"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1

trap 'status=$?; printf "%s\n" "$status" >"$directory/exit-code"' EXIT

used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
test "$used" -lt 1000

"$PY" "$lesson/evalscope_humaneval.py" eval \
    --model "$checkpoint" --model-id "$model_id" --eval-type llm_ckpt \
    --model-args '{"precision":"bfloat16","attn_implementation":"sdpa"}' \
    --datasets humaneval --dataset-hub huggingface --dataset-dir "$ds_cache" \
    --generation-config '{"do_sample":false,"max_tokens":1024}' --eval-batch-size 32 \
    --work-dir "$directory" --no-timestamp --seed 42 >"$directory/eval.log" 2>&1
