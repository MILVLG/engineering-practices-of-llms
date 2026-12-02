#!/usr/bin/env bash
# Stage 4: Evaluate a MindSpeed-LLM checkpoint on full validation loss + C-Eval / HellaSwag / ARC-Easy.
# Usage: bash scripts/run_eval.sh <checkpoint_dir>
# Optional env overrides:
#   EVAL_TASKS="ceval hellaswag arc_easy"  SKIP_VAL_LOSS=0  SKIP_BENCHMARKS=0  EVAL_SMOKE=0
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <checkpoint_dir>" >&2
  exit 1
fi

CKPT_DIR="$1"
if [[ ! -d "$CKPT_DIR" ]]; then
  echo "[ERROR] 检查点目录不存在: $CKPT_DIR" >&2
  exit 1
fi

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
export COMBINED_ENABLE=${COMBINED_ENABLE:-1}
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}

GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6001}

TOKENIZER_MODEL=${TOKENIZER_MODEL:-/data/ep1/tokenizers/deepseek-coder-1.3b-base}
EVAL_DATA_DIR=${EVAL_DATA_DIR:-/data/ep1/datasets/eval}
EVAL_TASKS=${EVAL_TASKS:-"ceval hellaswag arc_easy"}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-32}
EVAL_SMOKE=${EVAL_SMOKE:-0}
SKIP_VAL_LOSS=${SKIP_VAL_LOSS:-0}
SKIP_BENCHMARKS=${SKIP_BENCHMARKS:-0}

# Model architecture (must match pretrain_model.sh)
NUM_LAYERS=${NUM_LAYERS:-20}
HIDDEN_SIZE=${HIDDEN_SIZE:-768}
NUM_ATTN_HEADS=${NUM_ATTN_HEADS:-12}
NUM_QUERY_GROUPS=${NUM_QUERY_GROUPS:-4}
FFN_HIDDEN_SIZE=${FFN_HIDDEN_SIZE:-1536}
MOE_INTERMEDIATE_SIZE=${MOE_INTERMEDIATE_SIZE:-384}
NUM_EXPERTS=${NUM_EXPERTS:-16}
MOE_TOPK=${MOE_TOPK:-2}
N_SHARED_EXPERTS=${N_SHARED_EXPERTS:-1}
BATCH_LENGTH=${BATCH_LENGTH:-4096}
PADDED_VOCAB_SIZE=${PADDED_VOCAB_SIZE:-32128}
USE_MOE_GROUPED_GEMM=${USE_MOE_GROUPED_GEMM:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}

LOG_DIR=${LOG_DIR:-logs/eval_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOG_DIR"

VAL_JSON="${LOG_DIR}/val_loss.json"
BENCH_JSON="${LOG_DIR}/benchmarks_summary.json"

if [[ "${SKIP_VAL_LOSS}" != "1" ]]; then
  LOG_DIR="${LOG_DIR}" bash scripts/eval_val_loss.sh "${CKPT_DIR}" "${VAL_JSON}"
fi

if [[ "${SKIP_BENCHMARKS}" != "1" ]]; then
  GROUPED_GEMM_ARGS=""
  if [[ "${USE_MOE_GROUPED_GEMM}" == "1" ]]; then
    GROUPED_GEMM_ARGS="--moe-grouped-gemm"
  fi
  SMOKE_ARGS=""
  if [[ "${EVAL_SMOKE}" == "1" ]]; then
    SMOKE_ARGS="--eval-smoke"
  fi

  torchrun \
      --nproc_per_node "$GPUS_PER_NODE" \
      --nnodes 1 \
      --node_rank 0 \
      --master_addr "$MASTER_ADDR" \
      --master_port "$MASTER_PORT" \
      scripts/eval_benchmarks.py \
      --use-mcore-models \
      --tensor-model-parallel-size 1 \
      --pipeline-model-parallel-size 1 \
      --expert-model-parallel-size 1 \
      --num-layers "${NUM_LAYERS}" \
      --hidden-size "${HIDDEN_SIZE}" \
      --num-attention-heads "${NUM_ATTN_HEADS}" \
      --group-query-attention \
      --num-query-groups "${NUM_QUERY_GROUPS}" \
      --ffn-hidden-size "${FFN_HIDDEN_SIZE}" \
      --moe-intermediate-size "${MOE_INTERMEDIATE_SIZE}" \
      --num-experts "${NUM_EXPERTS}" \
      --moe-router-topk "${MOE_TOPK}" \
      --n-shared-experts "${N_SHARED_EXPERTS}" \
      --shared-expert-gate \
      --norm-topk-prob \
      --moe-router-load-balancing-type aux_loss \
      --moe-aux-loss-coeff 0.01 \
      --moe-token-dispatcher-type allgather \
      ${GROUPED_GEMM_ARGS} \
      --use-flash-attn \
      --no-masked-softmax-fusion \
      --attention-softmax-in-fp32 \
      --attention-dropout 0.0 \
      --hidden-dropout 0.0 \
      --swiglu \
      --use-fused-swiglu \
      --position-embedding-type rope \
      --rotary-base 10000 \
      --use-fused-rotary-pos-emb \
      --disable-bias-linear \
      --add-qkv-bias \
      --normalization RMSNorm \
      --norm-epsilon 1e-6 \
      --use-fused-rmsnorm \
      --tokenizer-type PretrainedFromHF \
      --tokenizer-name-or-path "${TOKENIZER_MODEL}" \
      --padded-vocab-size "${PADDED_VOCAB_SIZE}" \
      --make-vocab-size-divisible-by 128 \
      --seq-length "${BATCH_LENGTH}" \
      --max-position-embeddings "${BATCH_LENGTH}" \
      --micro-batch-size 1 \
      --global-batch-size "${GPUS_PER_NODE}" \
      --bf16 \
      --no-gradient-accumulation-fusion \
      --load "${CKPT_DIR}" \
      --no-load-optim \
      --no-load-rng \
      --eval-data-dir "${EVAL_DATA_DIR}" \
      --eval-output-dir "${LOG_DIR}" \
      --eval-tasks ${EVAL_TASKS} \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      ${SMOKE_ARGS} \
      ${EXTRA_ARGS} \
      --distributed-backend nccl \
      2>&1 | tee "${LOG_DIR}/benchmarks.log"
fi

python - "${LOG_DIR}" "${VAL_JSON}" "${BENCH_JSON}" <<'PY'
import json, sys
from pathlib import Path

log_dir, val_p, bench_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
merged = {}
if val_p.is_file():
    merged["validation"] = json.loads(val_p.read_text(encoding="utf-8"))
if bench_p.is_file():
    merged["benchmarks"] = json.loads(bench_p.read_text(encoding="utf-8"))

summary_path = log_dir / "eval_summary.json"
summary_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print("\n=================== Evaluation Summary ===================")
if "validation" in merged:
    v = merged["validation"]
    print(f"  Val Loss (NTP)       : {v['val_loss']:.6f}  (PPL {v['val_ppl']:.4f}, {v['val_seqs']:,} seqs)")
if "benchmarks" in merged:
    tasks = merged["benchmarks"].get("tasks", {})
    if "ceval" in tasks:
        t = tasks["ceval"]
        print(f"  C-Eval (val, 5-shot) : {t['scores']['acc']*100:.2f}%  ({t['correct']['acc']}/{t['n']})")
    if "hellaswag" in tasks:
        t = tasks["hellaswag"]
        print(
            f"  HellaSwag (10-shot)  : acc_norm={t['scores']['acc_norm']*100:.2f}% "
            f"({t['correct']['acc_norm']}/{t['n']}), acc={t['scores']['acc']*100:.2f}%"
        )
    if "arc_easy" in tasks:
        t = tasks["arc_easy"]
        print(
            f"  ARC-Easy (0-shot)    : acc={t['scores']['acc']*100:.2f}% ({t['correct']['acc']}/{t['n']}), "
            f"acc_norm={t['scores']['acc_norm']*100:.2f}% ({t['correct']['acc_norm']}/{t['n']})"
        )
print(f"  Saved summary        : {summary_path}")
print("==========================================================")
PY
