#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# === User configurable knobs ===
DATA_ROOT=${DATA_ROOT:-/data/ep1/datasets/pretrain_mixed_20GB}
TOKENIZER_DIR=${TOKENIZER_DIR:-assets/zen_tokenizer}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/ep1/datasets/pretrain_preprocessed}
JSON_KEYS=${JSON_KEYS:-text}
SEQ_LEN=${SEQ_LEN:-1000000000}
WORKERS=${WORKERS:-32}
TRAIN_SUBS=${TRAIN_SUBS:-8}
VAL_SUBS=${VAL_SUBS:-1}

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "[ERROR] DATA_ROOT '$DATA_ROOT' 不存在，请检查预训练混合数据集路径。" >&2
  exit 1
fi

if [[ ! -f "$TOKENIZER_DIR/tokenizer.json" ]]; then
  echo "[ERROR] 未在 TOKENIZER_DIR '$TOKENIZER_DIR' 中找到 tokenizer.json。" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT/train" "$OUTPUT_ROOT/val"

run_preprocess() {
  local split=$1
  local n_subsets=$2
  local input_path="$DATA_ROOT/$split"
  local out_prefix="$OUTPUT_ROOT/$split/mmap_data"

  if [[ ! -e "$input_path" ]]; then
    echo "[WARN] 跳过 split '$split'，路径 '$input_path' 不存在" >&2
    return
  fi

  echo "[INFO] 开始处理 $split -> $out_prefix (key=$JSON_KEYS, workers=$WORKERS, n_subs=$n_subsets)"
  python ./preprocess_data.py \
    --input "$input_path" \
    --handler-name GeneralPretrainHandler \
    --json-keys "$JSON_KEYS" \
    --n-subs "$n_subsets" \
    --cache-dir "$out_prefix.cache" \
    --tokenizer-type PretrainedFromHF \
    --tokenizer-name-or-path "$TOKENIZER_DIR" \
    --seq-length "$SEQ_LEN" \
    --append-eod \
    --dataset-impl mmap \
    --output-prefix "$out_prefix" \
    --workers "$WORKERS" \
    --log-interval 200
}

run_preprocess train "$TRAIN_SUBS"
run_preprocess val "$VAL_SUBS"

echo "[INFO] 预处理完成，产物位于 $OUTPUT_ROOT/{train,val}/mmap_data_${JSON_KEYS}_document.{bin,idx}"
