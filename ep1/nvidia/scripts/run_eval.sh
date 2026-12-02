#!/usr/bin/env bash
# Stage 4: Evaluate a trained HuggingFace checkpoint on full validation loss + C-Eval / HellaSwag / ARC-Easy.
# Usage: bash scripts/run_eval.sh <checkpoint_dir>
# Note: <checkpoint_dir> can be either a specific `checkpoint-XXXXX` folder or a parent run/ckpt folder
#       (in which case the latest numeric `checkpoint-*` is selected automatically).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <checkpoint_dir>" >&2
  exit 1
fi

INPUT_PATH="$1"
if [[ ! -d "${INPUT_PATH}" ]]; then
  echo "[ERROR] 检查点目录不存在: ${INPUT_PATH}" >&2
  exit 1
fi

# Auto-resolve latest checkpoint-* if user passed outputs/<run> or outputs/<run>/ckpt
CKPT_DIR=$(python - "${INPUT_PATH}" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
if (p / "config.json").is_file():
    print(p.as_posix())
    raise SystemExit(0)
search_root = (p / "ckpt") if (p / "ckpt").is_dir() else p
ckpts = sorted(
    [c for c in search_root.glob("checkpoint-*") if (c / "config.json").is_file() and c.name.split("-")[-1].isdigit()],
    key=lambda c: int(c.name.split("-")[-1]),
)
if not ckpts:
    raise SystemExit(1)
print(ckpts[-1].as_posix())
PY
) || { echo "[ERROR] 未在 ${INPUT_PATH} 中找到有效模型检查点 (config.json)。" >&2; exit 1; }

GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_PORT=${MASTER_PORT:-29600}

VAL_DIR=${VAL_DIR:-/data/ep1/datasets/pretrain_packed/val}
EVAL_DATA_DIR=${EVAL_DATA_DIR:-/data/ep1/datasets/eval}
EVAL_TASKS=${EVAL_TASKS:-"ceval hellaswag arc_easy"}
VAL_BATCH_SEQS=${VAL_BATCH_SEQS:-8}
VAL_MAX_SEQS=${VAL_MAX_SEQS:-0}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-48}
EVAL_SMOKE=${EVAL_SMOKE:-0}
SKIP_VAL_LOSS=${SKIP_VAL_LOSS:-0}
SKIP_BENCHMARKS=${SKIP_BENCHMARKS:-0}

LOG_DIR=${LOG_DIR:-logs/eval_$(date +%Y%m%d_%H%M%S)}
mkdir -p "${LOG_DIR}"

VAL_JSON="${LOG_DIR}/val_loss.json"
BENCH_JSON="${LOG_DIR}/benchmarks_summary.json"

echo "[INFO] 评估检查点: ${CKPT_DIR} (输出目录: ${LOG_DIR})"

if [[ "${SKIP_VAL_LOSS}" != "1" ]]; then
  MAX_SEQS_VAL="${VAL_MAX_SEQS}"
  if [[ "${EVAL_SMOKE}" == "1" && "${MAX_SEQS_VAL}" == "0" ]]; then
    MAX_SEQS_VAL=32
  fi
  torchrun \
    --nproc_per_node="${GPUS_PER_NODE}" \
    --master_port="${MASTER_PORT}" \
    scripts/eval_val_loss.py \
    --ckpt-dir "${CKPT_DIR}" \
    --val-dir "${VAL_DIR}" \
    --batch-seqs "${VAL_BATCH_SEQS}" \
    --max-seqs "${MAX_SEQS_VAL}" \
    --output-json "${VAL_JSON}" \
    2>&1 | tee "${LOG_DIR}/val_loss.log"
fi

if [[ "${SKIP_BENCHMARKS}" != "1" ]]; then
  SMOKE_ARGS=""
  if [[ "${EVAL_SMOKE}" == "1" ]]; then
    SMOKE_ARGS="--smoke"
  fi
  torchrun \
    --nproc_per_node="${GPUS_PER_NODE}" \
    --master_port="$((MASTER_PORT + 1))" \
    scripts/eval_benchmarks.py \
    --ckpt-dir "${CKPT_DIR}" \
    --data-dir "${EVAL_DATA_DIR}" \
    --output-dir "${LOG_DIR}" \
    --tasks ${EVAL_TASKS} \
    --batch-size "${EVAL_BATCH_SIZE}" \
    ${SMOKE_ARGS} \
    2>&1 | tee "${LOG_DIR}/benchmarks.log"
fi

python - "${LOG_DIR}" "${VAL_JSON}" "${BENCH_JSON}" <<'PY'
import json, sys
from pathlib import Path

log_dir, val_p, bench_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
merged = {}
if val_p.is_file():
    merged["validation"] = json.loads(val_p.read_text(encoding="utf-8"))
if bench_p.is_file():
    merged["benchmarks"] = json.loads(bench_p.read_text(encoding="utf-8"))

summary_path = log_dir / "eval_summary.json"
summary_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print("\n=================== Evaluation Summary ===================")
if "validation" in merged:
    v = merged["validation"]
    print(f"  Val Loss (NTP)       : {v['val_loss']:.6f}  (PPL {v['val_ppl']:.4f}, {v['val_seqs']:,} seqs)")
if "benchmarks" in merged:
    tasks = merged["benchmarks"].get("tasks", {})
    if "ceval" in tasks:
        t = tasks["ceval"]
        print(f"  C-Eval (val, 5-shot) : {t['scores']['acc']*100:.2f}%  ({t['correct']['acc']}/{t['n']})")
    if "hellaswag" in tasks:
        t = tasks["hellaswag"]
        print(
            f"  HellaSwag (10-shot)  : acc_norm={t['scores']['acc_norm']*100:.2f}% "
            f"({t['correct']['acc_norm']}/{t['n']}), acc={t['scores']['acc']*100:.2f}%"
        )
    if "arc_easy" in tasks:
        t = tasks["arc_easy"]
        print(
            f"  ARC-Easy (0-shot)    : acc={t['scores']['acc']*100:.2f}% ({t['correct']['acc']}/{t['n']}), "
            f"acc_norm={t['scores']['acc_norm']*100:.2f}% ({t['correct']['acc_norm']}/{t['n']})"
        )
print(f"  Saved summary        : {summary_path}")
print("==========================================================")
PY
