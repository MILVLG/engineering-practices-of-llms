#!/usr/bin/env bash
# Usage: bash scripts/run_eval.sh /path/to/ckpt_dir
# Optional env overrides: TASK_TYPE (mmlu/cmmlu), TASK_FOLDER (mmlu_subset/cmmlu_subset), EVAL_LANG (en/zh)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT_BASE=${MASTER_PORT_BASE:-7500}
TOKENIZER=${TOKENIZER:-assets/zen_tokenizer}
DATA_ROOT=${DATA_ROOT:-/data/ep1/datasets/eval}
LOG_DIR=${LOG_DIR:-logs/eval_$(date +%Y%m%d_%H%M%S)}

NUM_LAYERS=${NUM_LAYERS:-16}
HIDDEN_SIZE=${HIDDEN_SIZE:-768}
FFN_HIDDEN_SIZE=${FFN_HIDDEN_SIZE:-3072}
NUM_ATTN_HEADS=${NUM_ATTN_HEADS:-12}
SEQ_LENGTH=${SEQ_LENGTH:-4096}

TASK_TYPE=${TASK_TYPE:-mmlu}
TASK_FOLDER=${TASK_FOLDER:-mmlu_subset}
EVAL_LANG=${EVAL_LANG:-en}

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/ckpt_dir"
  exit 1
fi

CKPT=$1

COMMON_ARGS=(
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --use-mcore-models
  --sequence-parallel
  --micro-batch-size 1
  --global-batch-size 1
  --seq-length "${SEQ_LENGTH}"
  --max-new-tokens 64
  --evaluation-batch-size 1
  --tokenizer-name-or-path "${TOKENIZER}"
  --num-layers "${NUM_LAYERS}"
  --hidden-size "${HIDDEN_SIZE}"
  --ffn-hidden-size "${FFN_HIDDEN_SIZE}"
  --num-attention-heads "${NUM_ATTN_HEADS}"
  --max-position-embeddings "${SEQ_LENGTH}"
  --hidden-dropout 0.0
  --attention-dropout 0.0
  --position-embedding-type rope
  --use-flash-attn
  --no-masked-softmax-fusion
  --attention-softmax-in-fp32
  --swiglu
  --use-fused-swiglu
  --disable-bias-linear
  --normalization RMSNorm
  --use-fused-rmsnorm
  --untie-embeddings-and-output-weights
  --tokenizer-type PretrainedFromHF
  --bf16
  --use-kv-cache
  --use-fused-rotary-pos-emb
)

mkdir -p "${LOG_DIR}"

ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0} torchrun \
  --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT_BASE}" \
  evaluation.py "${COMMON_ARGS[@]}" \
  --add-eos-token $'\n' $'\n\n' \
  --prompt-type zen \
  --load "${CKPT}" \
  --task "${TASK_TYPE}" --task-data-path "${EVAL_DATA:-${DATA_ROOT}/${TASK_FOLDER}/test}" --eval-language "${EVAL_LANG}" \
  2>&1 | tee "${LOG_DIR}/${TASK_FOLDER}.log"
