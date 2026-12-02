#!/usr/bin/env bash
set -euo pipefail
# 4-GPU GRPO training launcher for NVIDIA GPUs (Docker & Host compatible).
#
# Shared assets (read-only) are read from EP3_SHARED_DIR:
#   default auto-detection order: /data/ep3-shared -> /data/admin1/ep3-shared -> /data/admin1/ep3
# Checkpoints are strictly isolated per login port / user under:
#   /data/${USER_TAG}/ep3/ckpt/<run_name>   (when /data or /data/${USER_TAG} is writable)
#   or /workspace/${USER_TAG}/ep3/ckpt/<run_name> (inside containers without /data rw mount)
#
# Usage:
#   USER_TAG=181_2222 bash train_grpo.sh <smoke|train> <math|ifeval|code|all> [run_name] [init_model]

lesson="$(cd "$(dirname "$0")" && pwd)"

mode="${1:?Usage: USER_TAG=<port_tag> bash train_grpo.sh <smoke|train> <math|ifeval|code|all> [run_name] [init_model]}"
domain="${2:?Usage: USER_TAG=<port_tag> bash train_grpo.sh <smoke|train> <math|ifeval|code|all> [run_name] [init_model]}"
run_arg="${3:-ep3-grpo-${domain}}"

# 1. Detect shared read-only asset directory
if [[ -z "${EP3_SHARED_DIR:-}" ]]; then
  for cand in /data/ep3-shared /data/admin1/ep3-shared /data/admin1/ep3; do
    if [[ -d "$cand" ]]; then
      EP3_SHARED_DIR="$cand"
      break
    fi
  done
fi
: "${EP3_SHARED_DIR:?Set EP3_SHARED_DIR to the shared directory containing models/ and datasets/}"
EP3_SHARED_DIR="$(realpath "$EP3_SHARED_DIR")"

# 2. Detect Python interpreter (works regardless of where shared venv is mounted)
if [[ -n "${EP3_PYTHON:-}" ]]; then
  PY="$EP3_PYTHON"
elif [[ -x "$EP3_SHARED_DIR/venv/bin/python" ]]; then
  PY="$EP3_SHARED_DIR/venv/bin/python"
elif [[ -x "$EP3_SHARED_DIR/.venv/bin/python" ]]; then
  PY="$EP3_SHARED_DIR/.venv/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  PY="$VIRTUAL_ENV/bin/python"
else
  PY="$(command -v python3)"
fi

# 3. Resolve per-port USER_TAG and isolated output directory (NEVER inside EP3_SHARED_DIR!)
if [[ -z "${USER_TAG:-}" ]]; then
  if [[ -r /etc/ep3-user-tag ]]; then
    USER_TAG="$(tr -d '\r\n' < /etc/ep3-user-tag)"
  elif [[ -n "${EP3_USER_TAG:-}" ]]; then
    USER_TAG="$EP3_USER_TAG"
  else
    USER_TAG="${USER:-gpuuser}_$(hostname -s)"
    echo "[WARN] USER_TAG not set; defaulting to '${USER_TAG}'. Recommend setting USER_TAG (e.g. USER_TAG=port2222)." >&2
  fi
fi

if [[ "$run_arg" == /* ]]; then
  run="$(realpath -m "$run_arg")"
else
  if [[ -n "${EP3_OUT_ROOT:-}" ]]; then
    out_root="$EP3_OUT_ROOT"
  elif [[ -d "/data/${USER_TAG}" && -w "/data/${USER_TAG}" ]] || [[ -w /data ]]; then
    out_root="/data/${USER_TAG}/ep3/ckpt"
  elif [[ -d /workspace && -w /workspace ]]; then
    out_root="/workspace/${USER_TAG}/ep3/ckpt"
  else
    out_root="$HOME/${USER_TAG}/ep3/ckpt"
  fi
  run="$(realpath -m "${out_root}/${run_arg}")"
fi

# 4. Resolve read-only model & dataset paths
if [[ -n "${4:-}" ]]; then
  init_model="$(realpath "$4")"
elif [[ -d "$EP3_SHARED_DIR/models/MNN-Pocket-0.3B-SFT" ]]; then
  init_model="$(realpath "$EP3_SHARED_DIR/models/MNN-Pocket-0.3B-SFT")"
elif [[ -d "$EP3_SHARED_DIR/runs/pocket-dolci-no-reasoning-gbs128-20261123-103202/checkpoints/checkpoint-28863" ]]; then
  init_model="$(realpath "$EP3_SHARED_DIR/runs/pocket-dolci-no-reasoning-gbs128-20261123-103202/checkpoints/checkpoint-28863")"
else
  echo "ERROR: Could not locate SFT initial model under $EP3_SHARED_DIR; pass it as 4th argument." >&2
  exit 2
fi

data_dir="${EP3_DATA_DIR:-$EP3_SHARED_DIR/datasets/rlvr-prepared}"

# Hard safety guardrail: refuse to write checkpoints inside shared assets or source model dir
if [[ "$run" == "$EP3_SHARED_DIR" || "$run" == "$EP3_SHARED_DIR"/* || "$run" == "$init_model" || "$run" == "$init_model"/* ]]; then
  echo "ERROR: Refusing to save checkpoints inside shared/source path: $run" >&2
  exit 2
fi

case "$domain" in
  math|ifeval|code|all) ;;
  *) echo "ERROR: domain must be math|ifeval|code|all (got: $domain)" >&2; exit 2 ;;
esac

# 5. Configure GPUs (strictly <= 4 GPUs; inside Docker containers GPUs are always 0,1,2,3)
gpus="${EP3_GPUS:-0,1,2,3}"
IFS=',' read -r -a gpu_arr <<< "$gpus"
nproc="${#gpu_arr[@]}"
if (( nproc < 1 || nproc > 4 )); then
  echo "ERROR: EP3_GPUS must specify 1 to 4 GPUs (got: $gpus)" >&2
  exit 2
fi

for g in "${gpu_arr[@]}"; do
  used="$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  echo "GPU $g: ${used} MiB in use"
  if (( used > 1000 )); then
    echo "ERROR: GPU $g is busy (${used} MiB in use)" >&2
    exit 1
  fi
done

# 6. Writable per-run cache directories (so shared directory can stay strictly read-only)
cache_root="$(dirname "$run")/.cache"
mkdir -p "$run" "$cache_root/huggingface/datasets" "$cache_root/modelscope" "$cache_root/tmp" "$cache_root/swanlab"
trap 'code=$?; printf "%s\n" "$code" > "$run/exit-code"' EXIT

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpus"
export NPROC_PER_NODE="$nproc"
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
  for nk in "$EP3_SHARED_DIR/cache/nltk-data" "$EP3_SHARED_DIR/.cache/nltk-data"; do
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
        --swanlab_project "${SWANLAB_PROJECT:-pocket-ep3-grpo}"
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

echo "=== EP3 GRPO Launch Summary ==="
echo "  USER_TAG    : $USER_TAG"
echo "  SHARED_DIR  : $EP3_SHARED_DIR (read-only)"
echo "  INIT_MODEL  : $init_model"
echo "  DATASET     : $dataset"
echo "  OUTPUT_DIR  : $run/checkpoints"
echo "  GPUS        : $gpus (nproc=$nproc)"
echo "  PYTHON      : $PY"

"$PY" -m torch.distributed.run --nproc_per_node "$nproc" \
  --master_port "${MASTER_PORT:-29500}" \
  -m swift.cli.rlhf \
  --rlhf_type grpo \
  --model "$init_model" \
  --model_type qwen3 \
  --template qwen3_nothinking \
  --attn_impl sdpa \
  --tuner_type full \
  --torch_dtype float32 \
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
  --dataloader_num_workers 2 \
  --log_completions true \
  --output_dir "$run/checkpoints" \
  --add_version false \
  --save_strategy steps \
  --seed 42 \
  "${options[@]}"
