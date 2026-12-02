#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# === Checkpoint Resume Settings ===
OUTPUT_DIR=${OUTPUT_DIR:-outputs/moe_350m_30b}
CKPT_DIR=${CKPT_DIR:-${OUTPUT_DIR}/ckpt}
CKPT_LOAD_STEP=${CKPT_LOAD_STEP:-}

if [[ ! -d "${CKPT_DIR}" ]]; then
  echo "[ERROR] 检查点根目录不存在: ${CKPT_DIR}" >&2
  exit 1
fi

if [[ -n "${CKPT_LOAD_STEP}" ]]; then
  RESUME_CKPT="${CKPT_DIR}/checkpoint-${CKPT_LOAD_STEP}"
else
  RESUME_CKPT=$(python - "${CKPT_DIR}" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
ckpts = sorted(
    [p for p in root.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()],
    key=lambda p: int(p.name.split("-")[-1]),
)
if not ckpts:
    raise SystemExit(1)
print(ckpts[-1].as_posix())
PY
  ) || { echo "[ERROR] 未在 ${CKPT_DIR} 中找到 checkpoint-* 目录。" >&2; exit 1; }
fi

if [[ ! -d "${RESUME_CKPT}" ]]; then
  echo "[ERROR] 检查点目录不存在: ${RESUME_CKPT}" >&2
  exit 1
fi

echo "[INFO] 从检查点续训: ${RESUME_CKPT}"
export OUTPUT_DIR="${OUTPUT_DIR}"
export RESUME_FROM_CHECKPOINT="${RESUME_CKPT}"
export RUN_TAG="${RUN_TAG:-$(basename "${OUTPUT_DIR}")_resume}"

exec bash "${SCRIPT_DIR}/pretrain_model.sh" "$@"
