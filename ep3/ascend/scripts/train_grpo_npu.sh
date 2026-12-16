#!/usr/bin/env bash
set -euo pipefail
# 4-NPU GRPO training launcher for Huawei Ascend 910B (ms-swift + torch_npu).
#
# Expected container layout (aligned with EP2 Ascend):
#   /work/grpo-env        : Python venv (--system-site-packages) with ms-swift==4.6.1
#   /work/init-model      : Read-only EP2 SFT checkpoint (e.g. checkpoint-28863)
#   /work/datasets/rlvr-prepared : Preprocessed RLVR parquet files
#   /work/cache/nltk-data : Offline NLTK punkt_tab for IFEval reward
#
# Checkpoints are strictly isolated under:
#   /work/${USER_TAG}/ep3/ckpt/<run_name>  (never written into init-model or shared datasets)
#
# Usage:
#   bash train_grpo_npu.sh <smoke|train> <math|ifeval|code|all> [run_name] [init_model]

lesson="$(cd "$(dirname "$0")" && pwd)"

mode="${1:?Usage: bash train_grpo_npu.sh <smoke|train> <math|ifeval|code|all> [run_name] [init_model]}"
domain="${2:?Usage: bash train_grpo_npu.sh <smoke|train> <math|ifeval|code|all> [run_name] [init_model]}"
run_arg="${3:-ep3-grpo-${domain}}"

# 1. Source CANN environment (supports both ascend-toolkit and cann layouts inside vllm-ascend)
set +u
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
elif [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
  source /usr/local/Ascend/cann/set_env.sh
fi
set -u

# 2. Locate work root & Python interpreter
WORK_ROOT="${EP3_WORK_ROOT:-/work}"
if [[ -n "${EP3_PYTHON:-}" ]]; then
  PY="$EP3_PYTHON"
elif [[ -x "$WORK_ROOT/grpo-env/bin/python" ]]; then
  PY="$WORK_ROOT/grpo-env/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  PY="$VIRTUAL_ENV/bin/python"
else
  PY="$(command -v python3)"
fi

# 3. Resolve USER_TAG and isolated output path
if [[ -z "${USER_TAG:-}" ]]; then
  if [[ -r "$WORK_ROOT/.ep3-user-tag" ]]; then
    USER_TAG="$(tr -d '\r\n' < "$WORK_ROOT/.ep3-user-tag")"
  else
    USER_TAG="${USER:-ascend}_$(hostname -s)"
  fi
fi

if [[ "$run_arg" == /* ]]; then
  run="$(realpath -m "$run_arg")"
else
  out_root="${EP3_OUT_ROOT:-$WORK_ROOT/${USER_TAG}/ep3/ckpt}"
  run="$(realpath -m "${out_root}/${run_arg}")"
fi

# 4. Resolve read-only initial SFT model & prepared datasets
if [[ -n "${4:-}" ]]; then
  init_model="$(realpath "$4")"
elif [[ -d "$WORK_ROOT/init-model" ]]; then
  init_model="$(realpath "$WORK_ROOT/init-model")"
elif [[ -d /data/admin1/ep2/formal/run/checkpoint-28863 ]]; then
  init_model="$(realpath /data/admin1/ep2/formal/run/checkpoint-28863)"
else
  echo "ERROR: Could not locate EP2 SFT checkpoint; pass it as 4th argument or mount /work/init-model." >&2
  exit 2
fi

data_dir="${EP3_DATA_DIR:-$WORK_ROOT/datasets/rlvr-prepared}"
data_real="$(realpath -m "$data_dir")"

# Hard guardrail: never write checkpoints into init_model or datasets dir
for protected in "$init_model" "$data_real"; do
  if [[ "$run" == "$protected" || "$run" == "$protected"/* ]]; then
    echo "ERROR: Refusing to save checkpoints inside read-only source path: $run" >&2
    exit 2
  fi
done

case "$domain" in
  math|ifeval|code|all) ;;
  *) echo "ERROR: domain must be math|ifeval|code|all (got: $domain)" >&2; exit 2 ;;
esac

# 5. Template alignment mode:
#    legacy : EP2 checkpoint trained with MindSpeed-LLM `template: qwen3, enable_thinking: false`
#             (inserts `<think>\n\n</think>\n\n` via ms-swift `qwen3` + `enable_thinking=false`)
#    pocket : EP2 checkpoint trained with PR#10 `pocket-template.patch` (no `<think>` prefix)
template_mode="${EP3_TEMPLATE_MODE:-legacy}"
case "$template_mode" in
  legacy)
    template_opts=(--template qwen3 --enable_thinking false --add_non_thinking_prefix true)
    ;;
  pocket)
    template_opts=(--template qwen3_nothinking)
    ;;
  *)
    echo "ERROR: EP3_TEMPLATE_MODE must be legacy|pocket (got: $template_mode)" >&2
    exit 2
    ;;
esac

# 6. Configure NPUs (strictly <= 4 NPUs)
npus="${EP3_NPUS:-${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}}"
IFS=',' read -r -a npu_arr <<< "$npus"
nproc="${#npu_arr[@]}"
if (( nproc < 1 || nproc > 4 )); then
  echo "ERROR: EP3_NPUS must specify 1 to 4 NPUs (got: $npus)" >&2
  exit 2
fi

# 7. Writable caches & Ascend/HCCL environment variables
cache_root="$(dirname "$run")/.cache"
mkdir -p "$run" "$cache_root/huggingface/datasets" "$cache_root/modelscope" "$cache_root/tmp" "$cache_root/swanlab"
trap 'code=$?; printf "%s\n" "$code" > "$run/exit-code"' EXIT

export ASCEND_RT_VISIBLE_DEVICES="$npus"
export NPROC_PER_NODE="$nproc"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export HCCL_WHITELIST_DISABLE=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export COMBINED_ENABLE=1
export HF_HOME="$cache_root/huggingface"
export HF_DATASETS_CACHE="$cache_root/huggingface/datasets"
export MODELSCOPE_CACHE="$cache_root/modelscope"
export XDG_CACHE_HOME="$cache_root"
export TMPDIR="$cache_root/tmp"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TRL_EXPERIMENTAL_SILENCE=1
export SWANLAB_LOG_DIR="$run/swanlog"
export SWANLAB_CONFIG_DIR="$cache_root/swanlab"
export SWANLAB_SAVE_DIR="$cache_root/swanlab"

if [[ -z "${NLTK_DATA:-}" ]]; then
  for nk in "$WORK_ROOT/cache/nltk-data" "$WORK_ROOT/eval/nltk" /data/admin1/ep3/cache/nltk-data; do
    if [[ -d "$nk" ]]; then export NLTK_DATA="$nk"; break; fi
  done
fi

case "$mode" in
  smoke)
    dataset="${data_dir}/smoke_${domain}.parquet"
    options=(
      --per_device_train_batch_size 4
      --gradient_accumulation_steps 1
      --num_generations 4
      --max_completion_length 256
      --max_steps 2
      --logging_steps 1
      --save_steps 2
      --save_total_limit 1
      --dataset_num_proc 1
      --report_to none
    )
    ;;
  train)
    dataset="${data_dir}/${domain}.parquet"
    report_opts=(--report_to tensorboard)
    if [[ -n "${SWANLAB_API_KEY:-}" && "${USE_SWANLAB:-0}" == "1" ]]; then
      export SWANLAB_API_KEY
      report_opts=(
        --report_to swanlab
        --swanlab_project "${SWANLAB_PROJECT:-pocket-ep3-grpo-ascend}"
        --swanlab_exp_name "${USER_TAG}-$(basename "$run")"
        --swanlab_mode cloud
      )
    fi
    options=(
      --per_device_train_batch_size "${PER_DEVICE_BS:-8}"
      --gradient_accumulation_steps "${GRAD_ACC:-4}"
      --num_generations "${NUM_GENERATIONS:-8}"
      --max_completion_length "${MAX_COMPLETION_LEN:-1024}"
      --max_steps "${MAX_STEPS:-500}"
      --logging_steps 5
      --save_steps "${SAVE_STEPS:-100}"
      --save_total_limit "${SAVE_TOTAL_LIMIT:-5}"
      --dataset_num_proc 4
      "${report_opts[@]}"
    )
    ;;
  *) echo "ERROR: mode must be smoke|train (got: $mode)" >&2; exit 2 ;;
esac

test -f "$dataset" || { echo "ERROR: dataset not found: $dataset" >&2; exit 2; }
test -d "$init_model" || { echo "ERROR: init_model not found: $init_model" >&2; exit 2; }

echo "=== EP3 Ascend GRPO Launch Summary ==="
echo "  USER_TAG      : $USER_TAG"
echo "  INIT_MODEL    : $init_model"
echo "  TEMPLATE_MODE : $template_mode"
echo "  DATASET       : $dataset"
echo "  OUTPUT_DIR    : $run/checkpoints"
echo "  NPUS          : $npus (nproc=$nproc)"
echo "  PYTHON        : $PY"

"$PY" -m torch.distributed.run \
  --master_addr "$MASTER_ADDR" \
  --master_port "${MASTER_PORT:-29600}" \
  --nproc_per_node "$nproc" \
  -m swift.cli.rlhf \
  --rlhf_type grpo \
  --model "$init_model" \
  --model_type qwen3 \
  "${template_opts[@]}" \
  --attn_impl "${ATTN_IMPL:-sdpa}" \
  --tuner_type full \
  --torch_dtype "${TORCH_DTYPE:-float32}" \
  --fp16 false \
  --bf16 true \
  --use_vllm false \
  --dataset "$dataset" \
  --split_dataset_ratio 0 \
  --dataset_shuffle true \
  --remove_unused_columns false \
  --external_plugins "$lesson/rlvr_rewards.py" \
  --reward_funcs rlvr_accuracy \
  --beta "${BETA:-0.04}" \
  --temperature "${TEMPERATURE:-1.0}" \
  --top_p 0.95 \
  --learning_rate "${LR:-1e-6}" \
  --warmup_ratio 0.05 \
  --lr_scheduler_type cosine \
  --gradient_checkpointing true \
  --ddp_find_unused_parameters false \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-2}" \
  --log_completions true \
  --output_dir "$run/checkpoints" \
  --add_version false \
  --save_strategy steps \
  --seed 42 \
  "${options[@]}"
