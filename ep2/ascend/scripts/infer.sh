#!/usr/bin/env bash
set -eo pipefail
ckpt=$(realpath "${1:?usage: infer.sh CHECKPOINT DATA OUTPUT}")
data=$(realpath "${2:?}"); mkdir -p "$3"; out=$(realpath "$3")
test -s "$ckpt/model.safetensors"
port=${PORT:-18742}; model=$(basename "$ckpt")
if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then echo "Port $port already in use" >&2; exit 1; fi
template_args=()
case "${EP2_LEGACY_PREFIX:-0}" in
  0) ;;
  1) python3 "$(dirname "$0")/legacy_template.py" "$ckpt" "$out/legacy-inference.jinja"
     template_args=(--chat-template "$out/legacy-inference.jinja");;
  *) echo "EP2_LEGACY_PREFIX must be 0 or 1" >&2; exit 2;;
esac
vllm serve "$ckpt" "${template_args[@]}" --host 127.0.0.1 --port "$port" --served-model-name "$model" --dtype bfloat16 --enforce-eager --max-model-len 4096 --max-num-seqs 96 --gpu-memory-utilization .55 >"$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for i in $(seq 1 240); do kill -0 "$pid"; curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; sleep 2; done
curl -fsS "http://127.0.0.1:$port/health"
for task in humaneval gsm8k ifeval; do
  python3 "$(dirname "$0")/infer_config.py" "$task" "$ckpt" "$data" "$port" >"$out/$task.py"
  /work/ais-env/bin/ais_bench "$out/$task.py" --mode infer --work-dir "$out/out-$task" --debug >"$out/$task.log" 2>&1
done
