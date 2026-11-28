#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# === Hardware & Distributed Settings (4-card default) ===
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6002}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}

# === Data, Checkpoint & Tokenizer Settings ===
DATA_PATH=${DATA_PATH:-/data/ep1/datasets/pretrain_preprocessed/train/mmap_data_text_document}
VAL_DATA_PATH=${VAL_DATA_PATH:-/data/ep1/datasets/pretrain_preprocessed/val/mmap_data_text_document}
CKPT_DIR=${CKPT_DIR:-outputs/zen_250m_20k}
CKPT_LOAD_ITER=${CKPT_LOAD_ITER:-10000}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-assets/zen_tokenizer}

# === Parallelism Settings ===
TP=${TP:-1}
PP=${PP:-1}
CP=${CP:-1}

# === Model Architecture (must match original pretrain_model.sh) ===
NUM_LAYERS=${NUM_LAYERS:-16}
HIDDEN_SIZE=${HIDDEN_SIZE:-768}
NUM_ATTN_HEADS=${NUM_ATTN_HEADS:-12}
FFN_HIDDEN_SIZE=${FFN_HIDDEN_SIZE:-3072}

# === Training Budget & Batch Settings ===
TOKENS_PER_STEP=${TOKENS_PER_STEP:-262144}
TRAIN_ITERS=${TRAIN_ITERS:-20000}
BATCH_LENGTH=${BATCH_LENGTH:-4096}
BATCH_SIZE_PER_DEVICE=${BATCH_SIZE_PER_DEVICE:-4}
LR=${LR:-3e-4}
MIN_LR=${MIN_LR:-3e-5}
SAVE_INTERVAL=${SAVE_INTERVAL:-5000}
EVAL_INTERVAL=${EVAL_INTERVAL:-1000}
EVAL_ITERS=${EVAL_ITERS:-10}

GBS=$((TOKENS_PER_STEP / BATCH_LENGTH))
CKPT_SAVE_DIR=${CKPT_SAVE_DIR:-${CKPT_DIR}_resume_$((CKPT_LOAD_ITER / 1000))k}
LOG_FILE="logs/zen_250m_$((CKPT_LOAD_ITER / 1000))k_resume_$((TRAIN_ITERS / 1000))k_$(date +%Y%m%d_%H%M%S).log"

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

CP_ARGS=""
if (( CP > 1 )); then
  CP_ARGS="
    --context-parallel-size ${CP} \
    --context-parallel-algo ulysses_cp_algo
  "
fi

GPT_ARGS="
    --use-mcore-models \
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    ${CP_ARGS} \
    --sequence-parallel \
    --make-vocab-size-divisible-by 128 \
    --num-layers ${NUM_LAYERS} \
    --hidden-size ${HIDDEN_SIZE} \
    --hidden-dropout 0.0 \
    --num-attention-heads ${NUM_ATTN_HEADS} \
    --use-flash-attn \
    --no-masked-softmax-fusion \
    --attention-softmax-in-fp32 \
    --attention-dropout 0.0 \
    --ffn-hidden-size ${FFN_HIDDEN_SIZE} \
    --swiglu \
    --use-fused-swiglu \
    --position-embedding-type rope \
    --use-fused-rotary-pos-emb \
    --disable-bias-linear \
    --normalization RMSNorm \
    --use-fused-rmsnorm \
    --untie-embeddings-and-output-weights \
    --tokenizer-type PretrainedFromHF \
    --tokenizer-name-or-path ${TOKENIZER_MODEL} \
    --seq-length ${BATCH_LENGTH} \
    --max-position-embeddings ${BATCH_LENGTH} \
    --micro-batch-size ${BATCH_SIZE_PER_DEVICE} \
    --global-batch-size ${GBS} \
    --lr ${LR} \
    --train-iters ${TRAIN_ITERS} \
    --lr-decay-style cosine \
    --init-method-std 0.01 \
    --min-lr ${MIN_LR} \
    --weight-decay 1e-1 \
    --lr-warmup-fraction 0.01 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --initial-loss-scale 65536 \
    --adam-beta2 0.95 \
    --no-gradient-accumulation-fusion \
    --use-distributed-optimizer \
    --overlap-grad-reduce \
    --bf16
"

DATA_ARGS="
    --train-data-path 1.0 $DATA_PATH \
    --valid-data-path 1.0 $VAL_DATA_PATH \
    --test-data-path 1.0 $VAL_DATA_PATH
"

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval ${SAVE_INTERVAL} \
    --eval-interval ${EVAL_INTERVAL} \
    --eval-iters ${EVAL_ITERS}
"

mkdir -p logs "$CKPT_SAVE_DIR"

CKPT_SUBDIR=$(printf "iter_%07d" "$CKPT_LOAD_ITER")
if [[ ! -d "${CKPT_DIR}/${CKPT_SUBDIR}" ]]; then
  echo "[ERROR] 检查点目录不存在: ${CKPT_DIR}/${CKPT_SUBDIR}" >&2
  exit 1
fi

TMP_LOAD_DIR=$(mktemp -d "/tmp/zen_resume_load.XXXXXX")
cleanup() {
    rm -rf "$TMP_LOAD_DIR"
}
trap cleanup EXIT

ln -s "$(readlink -f "${CKPT_DIR}/${CKPT_SUBDIR}")" "${TMP_LOAD_DIR}/${CKPT_SUBDIR}"
echo "$CKPT_LOAD_ITER" > "${TMP_LOAD_DIR}/latest_checkpointed_iteration.txt"

torchrun $DISTRIBUTED_ARGS pretrain_gpt.py \
    $GPT_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    --distributed-backend nccl \
    --jit-compile \
    --load "$TMP_LOAD_DIR" \
    --save "$CKPT_SAVE_DIR" \
    --ckpt-step "$CKPT_LOAD_ITER" \
    2>&1 | tee "$LOG_FILE"
