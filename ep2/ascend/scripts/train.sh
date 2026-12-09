#!/usr/bin/env bash
set -eo pipefail
lesson=$(cd "$(dirname "$0")" && pwd)
mode=${1:?usage: train.sh smoke|train}
case "$mode" in smoke|train) ;; *) exit 2;; esac
cd /work/llm
export PYTHONPATH=/work/ms:/work/llm HF_HOME=/work/cache/hf
source examples/fsdp2/env_config.sh
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then source /usr/local/Ascend/ascend-toolkit/set_env.sh; else source /usr/local/Ascend/cann/set_env.sh; fi
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python -c 'import torch, torch_npu; assert torch.npu.device_count()==4, "Expected four assigned NPUs"'
test -s /work/formal/tokenized/dataset_dict.json
run=$(mktemp -d "/work/formal/${mode}-XXXXXX")
echo "Run directory: $run"
python - "$lesson/config.yaml" "$mode" "$run" <<'PY'
import pathlib,sys,yaml
src,mode,run=sys.argv[1:]
cfg=yaml.safe_load(pathlib.Path(src).read_text())
cfg['training']['output_dir']=run+'/weights'
if mode=='smoke': cfg['training'].update(max_steps=2,save_steps=2)
pathlib.Path(run,'config.yaml').write_text(yaml.safe_dump(cfg))
PY
if [[ $mode == train ]]; then
  : "${SWANLAB_API_KEY:?Enter your SwanLab key first}"
  python_monitor=/work/swan/bin/python
  "$python_monitor" -u "$lesson/monitor.py" "$run" >"$run/swan.log" 2>&1 &
  mon=$!
  trap 'touch "$run/finished"; wait "$mon" || true' EXIT
  until test -f "$run/monitor.ready"; do kill -0 "$mon" || { cat "$run/swan.log"; exit 1; }; sleep 1; done
fi
/work/train-env/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 train_fsdp2.py "$run/config.yaml" 2>&1 | tee "$run/train.log"
