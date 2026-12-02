#!/usr/bin/env bash
set -euo pipefail
# Evaluate any EP3 checkpoint on GSM8K + IFEval + HumanEval in parallel using 2 GPUs (<= 4 GPUs).
# Usage: bash eval_ep3.sh <model_path> <out_dir> [model_id] [gpu_main] [gpu_humaneval] [port]

lesson="$(cd "$(dirname "$0")" && pwd)"
model_path="$(realpath "$1")"
out_dir="$(realpath -m "$2")"
model_id="${3:-$(basename "$(dirname "$model_path")")-$(basename "$model_path")}"
gpu_main="${4:-0}"
gpu_he="${5:-1}"
port="${6:-$((18710 + gpu_main))}"

if [[ -z "${EP3_SHARED_DIR:-}" ]]; then
  for cand in /data/ep3-shared /data/admin1/ep3-shared /data/admin1/ep3; do
    if [[ -d "$cand" ]]; then EP3_SHARED_DIR="$cand"; break; fi
  done
fi
if [[ -n "${EP3_PYTHON:-}" ]]; then
  PY="$EP3_PYTHON"
elif [[ -x "${EP3_SHARED_DIR:-}/venv/bin/python" ]]; then
  PY="$EP3_SHARED_DIR/venv/bin/python"
elif [[ -x "${EP3_SHARED_DIR:-}/.venv/bin/python" ]]; then
  PY="$EP3_SHARED_DIR/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

mkdir -p "$out_dir"
echo "Evaluating $model_path ($model_id) -> $out_dir [GSM8K+IFEval GPU=$gpu_main, HumanEval GPU=$gpu_he]"

bash "$lesson/evaluate-local-api.sh" "$out_dir" "$model_path" "$model_id" "$gpu_main" "$port" &
pid1=$!
bash "$lesson/evaluate-humaneval.sh" "$out_dir" "$model_path" "$model_id" "$gpu_he" &
pid2=$!

status=0
wait "$pid1" || status=1
wait "$pid2" || status=1

"$PY" - "$out_dir" "$model_id" << 'PY'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
mid = sys.argv[2]
summary = {"model_id": mid, "metrics": {}}
for kind, ds in [("accelerated", "gsm8k"), ("accelerated", "ifeval"), ("humaneval", "humaneval")]:
    p = out / kind / "reports" / mid / f"{ds}.json"
    if not p.exists():
        matches = list((out / kind / "reports").glob(f"*/{ds}.json"))
        p = matches[0] if matches else p
    if p.exists():
        data = json.loads(p.read_text())
        for m in data.get("metrics", []):
            mname = m.get("identity", {}).get("name") or "score"
            sc = m.get("score")
            if sc is not None:
                summary["metrics"][f"{ds}:{mname}"] = round(sc * 100, 2)
(out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY
exit "$status"
