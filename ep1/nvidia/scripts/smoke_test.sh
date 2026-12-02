#!/usr/bin/env bash
# Stage 2: Smoke test script (verify 4-GPU environment & explore hyperparameters by overriding env vars).
# Example:
#   bash scripts/smoke_test.sh
#   LR=1e-3 RUN_TAG=smoke_lr_1e-3 bash scripts/smoke_test.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATA_ROOT_PACKED=${DATA_ROOT_PACKED:-/data/ep1/datasets/pretrain_packed}

export DATA_TRAIN="${DATA_TRAIN:-${DATA_ROOT_PACKED}/smoke_test/train}"
export DATA_VAL="${DATA_VAL:-${DATA_ROOT_PACKED}/smoke_test/val}"
export GBS="${GBS:-512}"
export LR="${LR:-1e-4}"
export MAX_STEPS="${MAX_STEPS:-10}"
export WARMUP_STEPS="${WARMUP_STEPS:-2}"
export LOGGING_STEPS="${LOGGING_STEPS:-2}"
export EVAL_STEPS="${EVAL_STEPS:-10}"
export SAVE_STRATEGY="${SAVE_STRATEGY:-steps}"
export SAVE_STEPS="${SAVE_STEPS:-10}"
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-1}"
export RUN_TAG="${RUN_TAG:-smoke_test}"

exec bash "${SCRIPT_DIR}/pretrain_model.sh" "$@"
