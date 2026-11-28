#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# === Hardware & Distributed Settings (4-card default) ===
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6001}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$((GPUS_PER_NODE * NNODES))

# === Data & Tokenizer Settings ===
DATA_PATH=${DATA_PATH:-/data/ep1/datasets/pretrain_preprocessed/train/mmap_data_text_document}
VAL_DATA_PATH=${VAL_DATA_PATH:-/data/ep1/datasets/pretrain_preprocessed/val/mmap_data_text_document}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-assets/zen_tokenizer}

# === Parallelism Settings (TP * PP * CP * DP = GPUS_PER_NODE) ===
TP=${TP:-1}
PP=${PP:-1}
CP=${CP:-1}

# === Model Architecture (~252M params; divisible by 1/2/4 for TP/PP/CP ablation) ===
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

RUN_TAG=${RUN_TAG:-zen_250m_$((TRAIN_ITERS / 1000))k}
CKPT_SAVE_DIR=${CKPT_SAVE_DIR:-outputs/${RUN_TAG}}
LOG_FILE="logs/${RUN_TAG}_$(date +%Y%m%d_%H%M%S).log"

# === Validate Parallelism & Batch Divisibility ===
MODEL_PARALLEL=$((TP * PP * CP))
if (( GPUS_PER_NODE % MODEL_PARALLEL != 0 )); then
  echo "[ERROR] GPUS_PER_NODE ($GPUS_PER_NODE) 必须能被 TP*PP*CP ($MODEL_PARALLEL) 整除。" >&2
  exit 1
fi
DP=$((GPUS_PER_NODE / MODEL_PARALLEL))
GBS=$((TOKENS_PER_STEP / BATCH_LENGTH))
BFP=$((BATCH_SIZE_PER_DEVICE * DP))
if (( TOKENS_PER_STEP % BATCH_LENGTH != 0 )) || (( GBS % BFP != 0 )); then
  echo "[ERROR] Batch 配置无法整除: TOKENS_PER_STEP=$TOKENS_PER_STEP, L=$BATCH_LENGTH, GBS=$GBS, BFP=$BFP (B=$BATCH_SIZE_PER_DEVICE * DP=$DP)。" >&2
  exit 1
fi
GAS=$((GBS / BFP))
TOTAL_TOKENS_B=$(awk "BEGIN {printf \"%.2f\", ($TOKENS_PER_STEP * $TRAIN_ITERS) / 1e9}")

echo "=================== Training Config ==============================================="
echo "- Data paths: train=$DATA_PATH"
echo "              val=$VAL_DATA_PATH"
echo "- Model: layers=$NUM_LAYERS, hidden=$HIDDEN_SIZE, heads=$NUM_ATTN_HEADS, ffn=$FFN_HIDDEN_SIZE, seq=$BATCH_LENGTH"
echo "- Parallel settings: TP=$TP, PP=$PP, CP=$CP, DP=$DP, total=$GPUS_PER_NODE NPUs"
echo "- Training tokens: TPS=$TOKENS_PER_STEP, iters=$TRAIN_ITERS, total=${TOTAL_TOKENS_B}B tokens"
echo "- Batch settings: L=$BATCH_LENGTH, GBS=$GBS, B=$BATCH_SIZE_PER_DEVICE, BFP=$BFP, GAS=$GAS"
echo "- Checkpoint save dir: $CKPT_SAVE_DIR"
echo "- Log file: $LOG_FILE"
echo "=================== Training Config ==============================================="

mkdir -p logs "$CKPT_SAVE_DIR"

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
    --no-load-optim \
    --no-load-rng \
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

torchrun $DISTRIBUTED_ARGS pretrain_gpt.py \
    $GPT_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    --distributed-backend nccl \
    --jit-compile \
    --save "$CKPT_SAVE_DIR" \
    2>&1 | tee "$LOG_FILE"
