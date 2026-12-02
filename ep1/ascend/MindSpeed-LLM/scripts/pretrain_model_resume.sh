#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# === Checkpoint Resume Settings ===
CKPT_DIR=${CKPT_DIR:-outputs/moe_350m_30b}
CKPT_LOAD_ITER=${CKPT_LOAD_ITER:-}

if [[ ! -d "$CKPT_DIR" ]]; then
  echo "[ERROR] 检查点目录不存在: $CKPT_DIR" >&2
  exit 1
fi

if [[ -n "$CKPT_LOAD_ITER" ]]; then
  CKPT_SUBDIR=$(printf "iter_%07d" "$CKPT_LOAD_ITER")
  if [[ ! -d "${CKPT_DIR}/${CKPT_SUBDIR}" ]]; then
    echo "[ERROR] 指定步数的检查点不存在: ${CKPT_DIR}/${CKPT_SUBDIR}" >&2
    exit 1
  fi
  TMP_LOAD_DIR=$(mktemp -d "/tmp/ep1_resume_load.XXXXXX")
  cleanup() { rm -rf "$TMP_LOAD_DIR"; }
  trap cleanup EXIT
  ln -s "$(readlink -f "${CKPT_DIR}/${CKPT_SUBDIR}")" "${TMP_LOAD_DIR}/${CKPT_SUBDIR}"
  echo "$CKPT_LOAD_ITER" > "${TMP_LOAD_DIR}/latest_checkpointed_iteration.txt"
  export LOAD_DIR="$TMP_LOAD_DIR"
  export CKPT_STEP="$CKPT_LOAD_ITER"
else
  if [[ ! -f "${CKPT_DIR}/latest_checkpointed_iteration.txt" ]]; then
    echo "[ERROR] 未找到 ${CKPT_DIR}/latest_checkpointed_iteration.txt，请指定 CKPT_LOAD_ITER。" >&2
    exit 1
  fi
  export LOAD_DIR="$CKPT_DIR"
fi

export CKPT_SAVE_DIR="${CKPT_SAVE_DIR:-$CKPT_DIR}"
export RUN_TAG="${RUN_TAG:-$(basename "$CKPT_SAVE_DIR")_resume}"

exec bash "${SCRIPT_DIR}/pretrain_model.sh" "$@"
