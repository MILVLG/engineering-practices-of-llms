#!/usr/bin/env bash
set -eu
root=${1:?usage: fetch-benchmarks.sh DIRECTORY}
mkdir -p "$root/raw"
get() { curl --fail --location --retry 3 "$1" -o "$root/raw/$2"; }
for split in train test; do get "https://raw.githubusercontent.com/openai/grade-school-math/b0bb162abedc65e1fdd8e93ed090fd7598ee68bc/grade_school_math/data/$split.jsonl" "gsm-$split.jsonl"; done
get https://raw.githubusercontent.com/google-research/google-research/066e1eda43f4785922e3994e95429e496080231f/instruction_following_eval/data/input_data.jsonl ifeval.jsonl
get https://raw.githubusercontent.com/openai/human-eval/463c980b59e818ace59f6f9803cd92c749ceae61/data/HumanEval.jsonl.gz HumanEval.jsonl.gz
python3 "$(dirname "$0")/benchmarks.py" "$root"
