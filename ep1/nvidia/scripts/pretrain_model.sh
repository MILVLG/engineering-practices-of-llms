#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# === Hardware & Distributed Settings (4-card default) ===
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_PORT=${MASTER_PORT:-29500}

# === Data, Tokenizer & Model Paths ===
DATA_ROOT_PACKED=${DATA_ROOT_PACKED:-/data/ep1/datasets/pretrain_packed}
DATA_TRAIN=${DATA_TRAIN:-${DATA_ROOT_PACKED}/train}
DATA_VAL=${DATA_VAL:-${DATA_ROOT_PACKED}/val#2048}
TOKENIZER_DIR=${TOKENIZER_DIR:-/data/ep1/tokenizers/deepseek-coder-1.3b-base}
INIT_MODEL=${INIT_MODEL:-models/moe_350m_init}
PLUGIN_PATH=${PLUGIN_PATH:-${PROJECT_ROOT}/plugins/ep1_swift_plugins.py}

# === Training Budget & Hyperparameters (30B tokens, GBS=512) ===
MAX_LENGTH=${MAX_LENGTH:-4096}
BATCH_SIZE_PER_DEVICE=${BATCH_SIZE_PER_DEVICE:-8}
EVAL_BATCH_SIZE_PER_DEVICE=${EVAL_BATCH_SIZE_PER_DEVICE:-8}
GBS=${GBS:-512}
MAX_STEPS=${MAX_STEPS:-14308}
LR=${LR:-1e-4}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-cosine_with_min_lr}
MIN_LR_RATE=${MIN_LR_RATE:-0.1}
WARMUP_STEPS=${WARMUP_STEPS:-400}
OPTIM=${OPTIM:-adamw_torch}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.1}
ADAM_BETA1=${ADAM_BETA1:-0.9}
ADAM_BETA2=${ADAM_BETA2:-0.95}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}
ROUTER_AUX_LOSS_COEF=${ROUTER_AUX_LOSS_COEF:-0.01}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-false}
USE_LIGER_KERNEL=${USE_LIGER_KERNEL:-true}
SEED=${SEED:-42}

LOGGING_STEPS=${LOGGING_STEPS:-25}
EVAL_STRATEGY=${EVAL_STRATEGY:-steps}
EVAL_STEPS=${EVAL_STEPS:-250}
SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
SAVE_STEPS=${SAVE_STEPS:-1000}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-6}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}

RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

RUN_TAG=${RUN_TAG:-moe_350m_30b}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/${RUN_TAG}}
CKPT_DIR="${OUTPUT_DIR}/ckpt"
LOG_DIR=${LOG_DIR:-logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/${RUN_TAG}_$(date +%Y%m%d_%H%M%S).log}
BENCH_OUT=${BENCH_OUT:-${OUTPUT_DIR}/bench_metrics.json}

# === Validate Batch Divisibility ===
BFP=$((GPUS_PER_NODE * BATCH_SIZE_PER_DEVICE))
if (( GBS % BFP != 0 )); then
  echo "[ERROR] GBS ($GBS) 必须能被 GPUS_PER_NODE*MBS ($BFP) 整除。" >&2
  exit 1
fi
GA=$((GBS / BFP))
TOKENS_PER_STEP=$((GBS * MAX_LENGTH))
TOTAL_TOKENS_B=$(python -c "print(f'{${TOKENS_PER_STEP} * ${MAX_STEPS} / 1e9:.2f}')")

# === Auto-initialize random model if not present ===
if [[ -z "${RESUME_FROM_CHECKPOINT}" && ! -f "${INIT_MODEL}/config.json" ]]; then
  echo "[INFO] 初始化默认 357M MoE 模型权重 -> ${INIT_MODEL}"
  python scripts/init_model.py \
    --tokenizer-dir "${TOKENIZER_DIR}" \
    --output-dir "${INIT_MODEL}" \
    --seed "${SEED}"
fi

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}" "${CKPT_DIR}"

# Save run config for visualization & reproducibility
python - "${OUTPUT_DIR}/RUN_CONFIG.json" \
  "${RUN_TAG}" "${INIT_MODEL}" "${DATA_TRAIN}" "${DATA_VAL}" \
  "${GPUS_PER_NODE}" "${BATCH_SIZE_PER_DEVICE}" "${GA}" "${GBS}" "${MAX_LENGTH}" \
  "${MAX_STEPS}" "${LR}" "${LR_SCHEDULER_TYPE}" "${MIN_LR_RATE}" "${WARMUP_STEPS}" \
  "${OPTIM}" "${WEIGHT_DECAY}" "${ROUTER_AUX_LOSS_COEF}" "${SEED}" <<'PY'
import json, sys
from pathlib import Path
(
    out_p, run_tag, init_model, data_train, data_val,
    gpus, mbs, ga, gbs, max_len, max_steps, lr, sched, min_lr_rate, warmup,
    optim, wd, aux_coef, seed
) = sys.argv[1:]
cfg = {
    "run_tag": run_tag,
    "init_model": init_model,
    "data_train": data_train,
    "data_val": data_val,
    "gpus_per_node": int(gpus),
    "mbs": int(mbs),
    "ga": int(ga),
    "gbs": int(gbs),
    "max_length": int(max_len),
    "max_steps": int(max_steps),
    "lr": lr,
    "lr_scheduler_type": sched,
    "min_lr_rate": float(min_lr_rate),
    "warmup_steps": int(warmup),
    "optim": optim,
    "weight_decay": float(wd),
    "router_aux_loss_coef": float(aux_coef),
    "seed": int(seed),
}
Path(out_p).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY

MODEL_ARG="${RESUME_FROM_CHECKPOINT:-${INIT_MODEL}}"

CMD=(
  swift pt
  --model "${MODEL_ARG}"
  --model_type qwen2_moe
  --template default
  --tuner_type full
  --use_chat_template false
  --loss_scale all
  --cached_dataset "${DATA_TRAIN}"
  --cached_val_dataset "${DATA_VAL}"
  --truncation_strategy split
  --max_length "${MAX_LENGTH}"
  --padding_free true
  --packing false
  --attn_impl flash_attn
  --use_liger_kernel "${USE_LIGER_KERNEL}"
  --router_aux_loss_coef "${ROUTER_AUX_LOSS_COEF}"
  --torch_dtype bfloat16
  --per_device_train_batch_size "${BATCH_SIZE_PER_DEVICE}"
  --per_device_eval_batch_size "${EVAL_BATCH_SIZE_PER_DEVICE}"
  --gradient_accumulation_steps "${GA}"
  --gradient_checkpointing "${GRADIENT_CHECKPOINTING}"
  --optim "${OPTIM}"
  --learning_rate "${LR}"
  --lr_scheduler_type "${LR_SCHEDULER_TYPE}"
  --warmup_steps "${WARMUP_STEPS}"
  --weight_decay "${WEIGHT_DECAY}"
  --adam_beta1 "${ADAM_BETA1}"
  --adam_beta2 "${ADAM_BETA2}"
  --max_grad_norm "${MAX_GRAD_NORM}"
  --seed "${SEED}"
  --data_seed "${SEED}"
  --max_steps "${MAX_STEPS}"
  --logging_steps "${LOGGING_STEPS}"
  --eval_strategy "${EVAL_STRATEGY}"
  --save_strategy "${SAVE_STRATEGY}"
  --save_total_limit "${SAVE_TOTAL_LIMIT}"
  --save_only_model false
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
  --ddp_find_unused_parameters false
  --external_plugins "${PLUGIN_PATH}"
  --callbacks ep1_step_timer
  --output_dir "${CKPT_DIR}"
  --add_version false
  --report_to tensorboard
)

if [[ "${LR_SCHEDULER_TYPE}" == "cosine_with_min_lr" ]]; then
  CMD+=(--lr_scheduler_kwargs "{\"min_lr_rate\": ${MIN_LR_RATE}}")
fi
if [[ "${EVAL_STRATEGY}" == "steps" ]]; then
  CMD+=(--eval_steps "${EVAL_STEPS}")
fi
if [[ "${SAVE_STRATEGY}" == "steps" ]]; then
  CMD+=(--save_steps "${SAVE_STEPS}")
fi
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
  CMD+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi
if [[ -n "${EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_ARGS})
  CMD+=("${EXTRA_ARR[@]}")
fi

echo "=================== Training Config ==================="
echo "- Model: ${MODEL_ARG} (Qwen2MoE ~357M total / ~110M active)"
echo "- Parallel: DP=${GPUS_PER_NODE} GPUs (MASTER_PORT=${MASTER_PORT})"
echo "- Batch: seq=${MAX_LENGTH}, MBS=${BATCH_SIZE_PER_DEVICE}, GA=${GA}, GBS=${GBS} (~${TOKENS_PER_STEP} tok/step)"
echo "- Budget: steps=${MAX_STEPS} (~${TOTAL_TOKENS_B}B tokens), LR=${LR} (${LR_SCHEDULER_TYPE}, warmup=${WARMUP_STEPS})"
echo "- Data: train=${DATA_TRAIN}"
echo "        val=${DATA_VAL}"
echo "- Save: ${CKPT_DIR} (strategy=${SAVE_STRATEGY}, steps=${SAVE_STEPS}) | Log: ${LOG_FILE}"
echo "======================================================="

export NPROC_PER_NODE="${GPUS_PER_NODE}"
export MASTER_PORT="${MASTER_PORT}"
export EP1_BENCH_OUT="${BENCH_OUT}"

"${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
