#!/usr/bin/env bash
# Stage 2: Smoke test script (verify 4-NPU environment & explore hyperparameters by overriding env vars).
# Example:
#   bash scripts/smoke_test.sh
#   LR=1e-3 RUN_TAG=smoke_lr_1e-3 bash scripts/smoke_test.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATA_ROOT_PREPROCESSED=${DATA_ROOT_PREPROCESSED:-/data/ep1/datasets/pretrain_preprocessed}

export DATA_PATH="${DATA_PATH:-${DATA_ROOT_PREPROCESSED}/smoke_test/train/mmap_data_text_document}"
export VAL_DATA_PATH="${VAL_DATA_PATH:-${DATA_ROOT_PREPROCESSED}/smoke_test/val/mmap_data_text_document}"
export GBS="${GBS:-512}"
export LR="${LR:-1e-4}"
export TRAIN_ITERS="${TRAIN_ITERS:-10}"
export LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-2}"
export LOG_INTERVAL="${LOG_INTERVAL:-2}"
export EVAL_INTERVAL="${EVAL_INTERVAL:-10}"
export EVAL_ITERS="${EVAL_ITERS:-1}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
export RUN_TAG="${RUN_TAG:-smoke_test}"

exec bash "${SCRIPT_DIR}/pretrain_model.sh" "$@"
