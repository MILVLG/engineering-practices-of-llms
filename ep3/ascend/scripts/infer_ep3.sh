#!/usr/bin/env bash
set -euo pipefail
# Single-NPU vLLM-Ascend + AISBench inference for EP3 checkpoints (GSM8K + IFEval + HumanEval).
# Run outside grpo-env (uses container system Python with vllm-ascend + /work/ais-env for ais_bench).
#
# Usage:
#   ASCEND_RT_VISIBLE_DEVICES=0 EP3_LEGACY_PREFIX=1 bash infer_ep3.sh <checkpoint_dir> <bench_dir> <out_dir> [port]

script_dir="$(cd "$(dirname "$0")" && pwd)"
ckpt="$(realpath "${1:?usage: infer_ep3.sh CHECKPOINT BENCH_DIR OUTPUT [PORT]}")"
data="$(realpath "${2:?}")"
mkdir -p "$3"
out="$(realpath "$3")"
port="${4:-${PORT:-18742}}"
model="$(basename "$ckpt")"

set +u
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
elif [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
  source /usr/local/Ascend/cann/set_env.sh
fi
set -u

test -s "$ckpt/model.safetensors"
if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
  echo "ERROR: Port $port already in use" >&2
  exit 1
fi

# Guardrail: refuse writing into checkpoint or benchmark directories
for protected in "$ckpt" "$data"; do
  if [[ "$out" == "$protected" || "$out" == "$protected"/* ]]; then
    echo "ERROR: Refusing to write inference outputs inside source path: $out" >&2
    exit 2
  fi
done

template_args=()
legacy_flag="${EP3_LEGACY_PREFIX:-${EP2_LEGACY_PREFIX:-1}}"
case "$legacy_flag" in
  0) ;;
  1)
    python3 "$script_dir/legacy_template.py" "$ckpt" "$out/legacy-inference.jinja"
    template_args=(--chat-template "$out/legacy-inference.jinja")
    ;;
  *) echo "ERROR: EP3_LEGACY_PREFIX must be 0 or 1 (got: $legacy_flag)" >&2; exit 2 ;;
esac

export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

vllm serve "$ckpt" "${template_args[@]}" \
  --host 127.0.0.1 --port "$port" \
  --served-model-name "$model" \
  --dtype bfloat16 --enforce-eager \
  --max-model-len 4096 --max-num-seqs 96 \
  --gpu-memory-utilization 0.55 >"$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT

for _ in $(seq 1 240); do
  kill -0 "$pid"
  curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
  sleep 2
done
curl -fsS "http://127.0.0.1:$port/health" >/dev/null

AIS_BIN="${EP3_AIS_BIN:-/work/ais-env/bin/ais_bench}"
for task in humaneval gsm8k ifeval; do
  echo "[infer_ep3] Running AISBench task=$task model=$model port=$port"
  python3 "$script_dir/infer_config.py" "$task" "$ckpt" "$data" "$port" >"$out/$task.py"
  "$AIS_BIN" "$out/$task.py" --mode infer --work-dir "$out/out-$task" --debug >"$out/$task.log" 2>&1
done
echo "[infer_ep3] Completed GSM8K + IFEval + HumanEval -> $out"
