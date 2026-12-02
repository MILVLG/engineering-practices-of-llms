#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
export COMBINED_ENABLE=${COMBINED_ENABLE:-1}
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export ACLNN_CACHE_LIMIT=${ACLNN_CACHE_LIMIT:-100000}

# === Hardware & Distributed Settings (4-card default) ===
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6001}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}

# === Parallelism Settings (TP * PP * CP * DP = GPUS_PER_NODE) ===
TP=${TP:-1}
PP=${PP:-1}
CP=${CP:-1}
EP=${EP:-1}

# === Data & Tokenizer Settings ===
DATA_PATH=${DATA_PATH:-/data/ep1/datasets/pretrain_preprocessed/train/mmap_data_text_document}
VAL_DATA_PATH=${VAL_DATA_PATH:-/data/ep1/datasets/pretrain_preprocessed/val/mmap_data_text_document}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-/data/ep1/tokenizers/deepseek-coder-1.3b-base}

# === Model Architecture (~357M total / ~110M active MoE) ===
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

# === Training Budget & Hyperparameters (30B tokens, GBS=512) ===
BATCH_SIZE_PER_DEVICE=${BATCH_SIZE_PER_DEVICE:-8}
GBS=${GBS:-512}
TRAIN_ITERS=${TRAIN_ITERS:-14305}
LR=${LR:-1e-4}
MIN_LR_RATIO=${MIN_LR_RATIO:-0.1}
if [[ -z "${MIN_LR:-}" ]]; then
  MIN_LR=$(python -c "print(f'{float(\"${LR}\") * float(\"${MIN_LR_RATIO}\"):.6g}')")
fi
LR_DECAY_STYLE=${LR_DECAY_STYLE:-cosine}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-400}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.1}
MOE_AUX_LOSS_COEFF=${MOE_AUX_LOSS_COEFF:-0.01}
SEED=${SEED:-42}

LOG_INTERVAL=${LOG_INTERVAL:-25}
EVAL_INTERVAL=${EVAL_INTERVAL:-250}
EVAL_ITERS=${EVAL_ITERS:-4}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}

USE_MOE_GROUPED_GEMM=${USE_MOE_GROUPED_GEMM:-1}
USE_RESET_EOD=${USE_RESET_EOD:-1}
USE_RECOMPUTE=${USE_RECOMPUTE:-0}

LOAD_DIR=${LOAD_DIR:-}
CKPT_STEP=${CKPT_STEP:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

RUN_TAG=${RUN_TAG:-moe_350m_30b}
CKPT_SAVE_DIR=${CKPT_SAVE_DIR:-outputs/${RUN_TAG}}
LOG_DIR=${LOG_DIR:-logs}
TB_DIR=${TB_DIR:-${CKPT_SAVE_DIR}/tensorboard}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/${RUN_TAG}_$(date +%Y%m%d_%H%M%S).log}

# === Validate Parallelism & Batch Divisibility ===
MODEL_PARALLEL=$((TP * PP * CP))
if (( GPUS_PER_NODE % MODEL_PARALLEL != 0 )); then
  echo "[ERROR] GPUS_PER_NODE ($GPUS_PER_NODE) 必须能被 TP*PP*CP ($MODEL_PARALLEL) 整除。" >&2
  exit 1
fi
DP=$((GPUS_PER_NODE / MODEL_PARALLEL))
if (( DP % EP != 0 )); then
  echo "[ERROR] DP ($DP) 必须能被 EP ($EP) 整除。" >&2
  exit 1
fi
BFP=$((BATCH_SIZE_PER_DEVICE * DP))
if (( GBS % BFP != 0 )); then
  echo "[ERROR] GBS ($GBS) 必须能被 MBS*DP ($BFP) 整除。" >&2
  exit 1
fi
GAS=$((GBS / BFP))
TOKENS_PER_STEP=$((GBS * BATCH_LENGTH))
TOTAL_TOKENS_B=$(python -c "print(f'{${TOKENS_PER_STEP} * ${TRAIN_ITERS} / 1e9:.2f}')")

mkdir -p "$LOG_DIR" "$CKPT_SAVE_DIR" "$TB_DIR"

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

SP_ARGS=""
if (( TP > 1 )); then
  SP_ARGS="--sequence-parallel"
fi

RECOMPUTE_ARGS=""
if [[ "${USE_RECOMPUTE}" == "1" ]]; then
  RECOMPUTE_ARGS="
    --recompute-granularity full \
    --recompute-method uniform \
    --recompute-num-layers 1
  "
fi

GROUPED_GEMM_ARGS=""
if [[ "${USE_MOE_GROUPED_GEMM}" == "1" ]]; then
  GROUPED_GEMM_ARGS="--moe-grouped-gemm"
fi

EOD_ARGS=""
if [[ "${USE_RESET_EOD}" == "1" ]]; then
  EOD_ARGS="
    --reset-position-ids \
    --reset-attention-mask \
    --eod-mask-loss
  "
fi

LOAD_ARGS=""
if [[ -n "${LOAD_DIR}" ]]; then
  LOAD_ARGS="--load ${LOAD_DIR}"
  if [[ -n "${CKPT_STEP}" ]]; then
    LOAD_ARGS="${LOAD_ARGS} --ckpt-step ${CKPT_STEP}"
  fi
fi

SAVE_ARGS=""
if (( SAVE_INTERVAL > 0 )); then
  SAVE_ARGS="--save ${CKPT_SAVE_DIR} --save-interval ${SAVE_INTERVAL}"
fi

GPT_ARGS="
    --use-mcore-models \
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --expert-model-parallel-size ${EP} \
    ${CP_ARGS} \
    ${SP_ARGS} \
    ${RECOMPUTE_ARGS} \
    --num-layers ${NUM_LAYERS} \
    --hidden-size ${HIDDEN_SIZE} \
    --num-attention-heads ${NUM_ATTN_HEADS} \
    --group-query-attention \
    --num-query-groups ${NUM_QUERY_GROUPS} \
    --ffn-hidden-size ${FFN_HIDDEN_SIZE} \
    --moe-intermediate-size ${MOE_INTERMEDIATE_SIZE} \
    --num-experts ${NUM_EXPERTS} \
    --moe-router-topk ${MOE_TOPK} \
    --n-shared-experts ${N_SHARED_EXPERTS} \
    --shared-expert-gate \
    --norm-topk-prob \
    --moe-router-load-balancing-type aux_loss \
    --moe-aux-loss-coeff ${MOE_AUX_LOSS_COEFF} \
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
    --tokenizer-name-or-path ${TOKENIZER_MODEL} \
    --padded-vocab-size ${PADDED_VOCAB_SIZE} \
    --make-vocab-size-divisible-by 128 \
    --seq-length ${BATCH_LENGTH} \
    --max-position-embeddings ${BATCH_LENGTH} \
    --micro-batch-size ${BATCH_SIZE_PER_DEVICE} \
    --global-batch-size ${GBS} \
    --train-iters ${TRAIN_ITERS} \
    --lr ${LR} \
    --min-lr ${MIN_LR} \
    --lr-decay-style ${LR_DECAY_STYLE} \
    --lr-warmup-iters ${LR_WARMUP_ITERS} \
    --init-method-std 0.02 \
    --weight-decay ${WEIGHT_DECAY} \
    --clip-grad 1.0 \
    --optimizer adam \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --adam-eps 1e-8 \
    --use-distributed-optimizer \
    --seed ${SEED} \
    --no-gradient-accumulation-fusion \
    --overlap-grad-reduce \
    --bf16 \
    ${EOD_ARGS} \
    ${LOAD_ARGS}
"

DATA_ARGS="
    --train-data-path 1.0 ${DATA_PATH} \
    --valid-data-path 1.0 ${VAL_DATA_PATH} \
    --test-data-path 1.0 ${VAL_DATA_PATH}
"

OUTPUT_ARGS="
    --log-interval ${LOG_INTERVAL} \
    --eval-interval ${EVAL_INTERVAL} \
    --eval-iters ${EVAL_ITERS} \
    --tensorboard-dir ${TB_DIR} \
    --log-throughput \
    ${SAVE_ARGS}
"

echo "=================== Training Config ==================="
echo "- Model: ${NUM_LAYERS}L, H=${HIDDEN_SIZE}, ${NUM_ATTN_HEADS}Q/${NUM_QUERY_GROUPS}KV, ${NUM_EXPERTS} routed (top-${MOE_TOPK}) + ${N_SHARED_EXPERTS} shared"
echo "- Parallel: TP=${TP}, PP=${PP}, CP=${CP}, EP=${EP}, DP=${DP} (${GPUS_PER_NODE} NPUs)"
echo "- Batch: seq=${BATCH_LENGTH}, MBS=${BATCH_SIZE_PER_DEVICE}, GAS=${GAS}, GBS=${GBS} (${TOKENS_PER_STEP} tok/step)"
echo "- Budget: iters=${TRAIN_ITERS} (~${TOTAL_TOKENS_B}B tokens), LR=${LR} -> ${MIN_LR} (${LR_DECAY_STYLE}, warmup=${LR_WARMUP_ITERS})"
echo "- Data: train=${DATA_PATH}"
echo "        val=${VAL_DATA_PATH}"
echo "- Save: ${CKPT_SAVE_DIR} (interval=${SAVE_INTERVAL}) | Log: ${LOG_FILE}"
echo "======================================================="

torchrun $DISTRIBUTED_ARGS pretrain_gpt.py \
    $GPT_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    $EXTRA_ARGS \
    --distributed-backend nccl \
    2>&1 | tee "$LOG_FILE"
