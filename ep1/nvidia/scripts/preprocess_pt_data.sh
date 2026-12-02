#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# === Configurable parameters ===
DATA_ROOT=${DATA_ROOT:-/data/ep1/datasets/pretrain_mixed}
TOKENIZER_DIR=${TOKENIZER_DIR:-/data/ep1/tokenizers/deepseek-coder-1.3b-base}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/ep1/datasets/pretrain_packed}
MAX_LENGTH=${MAX_LENGTH:-4096}
WORKERS=${WORKERS:-32}
BATCH_SIZE=${BATCH_SIZE:-4096}
SPLITS=${SPLITS:-"smoke_test/val smoke_test/train val train"}

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "[ERROR] DATA_ROOT '$DATA_ROOT' 不存在，请检查预训练语料目录。" >&2
  exit 1
fi

if [[ ! -f "$TOKENIZER_DIR/tokenizer.json" ]]; then
  echo "[ERROR] 未在 TOKENIZER_DIR '$TOKENIZER_DIR' 中找到 tokenizer.json。" >&2
  exit 1
fi

python scripts/preprocess_data.py \
  --data-root "$DATA_ROOT" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --out-root "$OUTPUT_ROOT" \
  --max-length "$MAX_LENGTH" \
  --workers "$WORKERS" \
  --batch-size "$BATCH_SIZE" \
  --splits $SPLITS
