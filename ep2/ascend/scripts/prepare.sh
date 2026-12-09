#!/usr/bin/env bash
set -eo pipefail
lesson=$(cd "$(dirname "$0")" && pwd)
cd /work
export TRAINING_BACKEND=mindspeed_fsdp HF_HOME=/work/cache/hf TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/work/ms:/work/llm OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p formal/data
hf download taobao-mnn/MNN-Pocket-0.3B-Base --revision 95184b69adca5614db311c47b15fb4c447f92f84 --local-dir base
hf download Fangzhewei/dolci-instruct-sft-pocket-4096-single-turn-no-reasoning --repo-type dataset --local-dir formal/data
(cd formal/data && sha256sum -c SHA256SUMS)
cd formal
python "$lesson/normalize.py"
python "$lesson/preprocess.py" "$lesson/config.yaml"
