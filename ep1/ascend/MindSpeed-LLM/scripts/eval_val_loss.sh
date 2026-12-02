#!/usr/bin/env bash
# Evaluate pure next-token prediction validation loss (val loss & PPL) on the full validation set.
# Usage: bash scripts/eval_val_loss.sh <checkpoint_dir> [output_json]
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <checkpoint_dir> [output_json]" >&2
  exit 1
fi

CKPT_DIR="$1"
OUT_JSON="${2:-}"

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
export COMBINED_ENABLE=${COMBINED_ENABLE:-1}
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export ACLNN_CACHE_LIMIT=${ACLNN_CACHE_LIMIT:-100000}

GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6001}
TP=${TP:-1}
PP=${PP:-1}
CP=${CP:-1}
EP=${EP:-1}

VAL_DATA_PATH=${VAL_DATA_PATH:-/data/ep1/datasets/pretrain_preprocessed/val/mmap_data_text_document}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-/data/ep1/tokenizers/deepseek-coder-1.3b-base}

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
USE_RESET_EOD=${USE_RESET_EOD:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}

EVAL_MBS=${EVAL_MBS:-8}
DP=$((GPUS_PER_NODE / (TP * PP * CP)))
EVAL_GBS=${EVAL_GBS:-$((EVAL_MBS * DP))}

# Auto-compute full validation iterations from .idx file if EVAL_ITERS is not explicitly set
if [[ -z "${EVAL_ITERS:-}" ]]; then
  EVAL_ITERS=$(python - "$VAL_DATA_PATH" "$BATCH_LENGTH" "$EVAL_GBS" <<'PY'
import struct, sys
import numpy as np
prefix, seq_len, gbs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with open(prefix + ".idx", "rb") as f:
    header = f.read(9)
    assert header == b"MMIDIDX\x00\x00", f"Invalid Megatron idx: {prefix}.idx"
    _ver = struct.unpack("<Q", f.read(8))[0]
    _dtype = struct.unpack("<B", f.read(1))[0]
    seq_count = struct.unpack("<Q", f.read(8))[0]
    _doc_count = struct.unpack("<Q", f.read(8))[0]
    lens = np.frombuffer(f.read(seq_count * 4), dtype=np.int32)
total_tokens = int(lens.sum(dtype=np.int64))
total_seqs = max(1, total_tokens // seq_len)
iters = max(1, total_seqs // gbs)
print(iters)
PY
  )
fi

LOG_DIR=${LOG_DIR:-logs/eval_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/val_loss.log"

GROUPED_GEMM_ARGS=""
if [[ "${USE_MOE_GROUPED_GEMM}" == "1" ]]; then
  GROUPED_GEMM_ARGS="--moe-grouped-gemm"
fi

EOD_ARGS=""
if [[ "${USE_RESET_EOD}" == "1" ]]; then
  EOD_ARGS="--reset-position-ids --reset-attention-mask --eod-mask-loss"
fi

SP_ARGS=""
if (( TP > 1 )); then
  SP_ARGS="--sequence-parallel"
fi

echo "[VAL-EVAL] ckpt=${CKPT_DIR} | val=${VAL_DATA_PATH} | gbs=${EVAL_GBS} | eval_iters=${EVAL_ITERS}"

torchrun \
    --nproc_per_node "$GPUS_PER_NODE" \
    --nnodes 1 \
    --node_rank 0 \
    --master_addr "$MASTER_ADDR" \
    --master_port "$MASTER_PORT" \
    pretrain_gpt.py \
    --use-mcore-models \
    --tensor-model-parallel-size "${TP}" \
    --pipeline-model-parallel-size "${PP}" \
    --expert-model-parallel-size "${EP}" \
    ${SP_ARGS} \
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
    --micro-batch-size "${EVAL_MBS}" \
    --global-batch-size "${EVAL_GBS}" \
    --train-iters 1 \
    --lr 1e-4 \
    --min-lr 1e-5 \
    --lr-decay-style cosine \
    --seed 42 \
    --no-gradient-accumulation-fusion \
    --bf16 \
    ${EOD_ARGS} \
    --valid-data-path 1.0 "${VAL_DATA_PATH}" \
    --load "${CKPT_DIR}" \
    --no-load-optim \
    --no-load-rng \
    --skip-train \
    --eval-iters "${EVAL_ITERS}" \
    --distributed-backend nccl \
    ${EXTRA_ARGS} \
    2>&1 | tee "${LOG_FILE}"

python - "${LOG_FILE}" "${CKPT_DIR}" "${EVAL_ITERS}" "${EVAL_GBS}" "${BATCH_LENGTH}" "${OUT_JSON}" <<'PY'
import json, math, re, sys
from pathlib import Path

log_file, ckpt_dir, eval_iters, eval_gbs, seq_len, out_json = sys.argv[1:]
text = Path(log_file).read_text(encoding="utf-8", errors="ignore")
matches = re.findall(r"lm loss value:\s*([0-9.+\-Ee]+)", text)
if not matches:
    raise SystemExit(f"[ERROR] 未在 {log_file} 中解析到验证集 lm loss")
val_loss = float(matches[-1])
val_ppl = math.exp(min(val_loss, 20.0))
payload = {
    "checkpoint": ckpt_dir,
    "val_seqs": int(eval_iters) * int(eval_gbs),
    "seq_length": int(seq_len),
    "val_loss": round(val_loss, 6),
    "val_ppl": round(val_ppl, 4),
}
print(f"[VAL-EVAL RESULT] val_loss={payload['val_loss']:.6f} | val_ppl={payload['val_ppl']:.4f} | seqs={payload['val_seqs']:,}")
if out_json:
    p = Path(out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY
