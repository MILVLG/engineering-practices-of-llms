#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# === Configurable parameters ===
DATA_ROOT=${DATA_ROOT:-/data/ep1/datasets/pretrain_mixed}
TOKENIZER_DIR=${TOKENIZER_DIR:-/data/ep1/tokenizers/deepseek-coder-1.3b-base}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/ep1/datasets/pretrain_preprocessed}
WORKERS=${WORKERS:-32}
BATCH_SIZE=${BATCH_SIZE:-4096}
SPLITS=${SPLITS:-"smoke_test/train smoke_test/val val train"}

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "[ERROR] DATA_ROOT '$DATA_ROOT' 不存在，请检查预训练语料目录。" >&2
  exit 1
fi

if [[ ! -f "$TOKENIZER_DIR/tokenizer.json" ]]; then
  echo "[ERROR] 未在 TOKENIZER_DIR '$TOKENIZER_DIR' 中找到 tokenizer.json。" >&2
  exit 1
fi

for split in $SPLITS; do
  input_path="$DATA_ROOT/$split"
  out_prefix="$OUTPUT_ROOT/$split/mmap_data_text_document"
  if [[ ! -d "$input_path" ]]; then
    echo "[WARN] 跳过不存在的子集: $input_path" >&2
    continue
  fi
  echo "[INFO] 开始预处理 $split -> ${out_prefix}.{bin,idx} (workers=${WORKERS})"
  python scripts/fast_preprocess_data.py \
    --input-dir "$input_path" \
    --output-prefix "$out_prefix" \
    --tokenizer-dir "$TOKENIZER_DIR" \
    --workers "$WORKERS" \
    --batch-size "$BATCH_SIZE" \
    --dtype uint16 \
    --verify-megatron
done

echo "[INFO] 预分词全部完成，产物位于: $OUTPUT_ROOT"
