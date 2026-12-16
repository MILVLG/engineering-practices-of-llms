"""Score AISBench predictions for GSM8K, IFEval, and HumanEval with EvalScope 1.14.1 rules.

Matches the exact scoring rules of EP2 Ascend (`ep2/ascend/scripts/score.py`) and NVIDIA EP3,
while writing an aggregated `summary.json` alongside per-task `*-summary.json` & `*-scored.jsonl`.
"""

import json
import os
import pathlib
import random
import runpy
import sys
from langdetect import DetectorFactory

DetectorFactory.seed = 0
from evalscope.benchmarks.humaneval.humaneval_adapter import HumanevalAdapter
from evalscope.benchmarks.ifeval.utils import process_results
from evalscope.metrics.math.parser import extract_answer
from evalscope.metrics.nlp.metrics import Accuracy


def score_task(task: str, data_dir: pathlib.Path, out_dir: pathlib.Path, script_dir: pathlib.Path):
    if task == "ifeval":
        if not os.environ.get("NLTK_DATA"):
            for cand in ("/work/cache/nltk-data", "/work/eval/nltk", "/data/admin1/ep3/cache/nltk-data"):
                if (pathlib.Path(cand) / "tokenizers/punkt_tab/english").is_dir():
                    os.environ["NLTK_DATA"] = cand
                    break
        runpy.run_path(str(script_dir / "rescore-ifeval.py"))
    sandbox = runpy.run_path(str(script_dir / "evalscope_humaneval.py")) if task == "humaneval" else {}
    if task == "humaneval":
        sandbox["self_test"]()

    original = [
        x for x in map(json.loads, (data_dir / "all.jsonl").open())
        if x["task"] == task
    ]
    (file,) = (out_dir / ("out-" + task)).glob("*/predictions/*/" + task + ".jsonl")
    preds = sorted(map(json.loads, file.open()), key=lambda x: x["id"])
    assert len(original) == len(preds) == {"humaneval": 164, "gsm8k": 1319, "ifeval": 541}[task]

    metrics = {}
    tokens = []
    with (out_dir / (task + "-scored.jsonl")).open("w") as f:
        for j, (src, p) in enumerate(zip(original, preds)):
            assert p["success"] and p["id"] == j == src["index"] and int(p["gold"]) == j
            assert len(p["origin_prompt"]) == 1 and p["origin_prompt"][0]["prompt"] == src["question"]
            response = p["prediction"]
            assert isinstance(response, str)
            tokens.append(p["output_tokens"])
            weight = {}
            if task == "humaneval":
                res = sandbox["check_correctness"](
                    src["meta"], HumanevalAdapter._postprocess(response), 4
                )
                scores = {"pass@1": float(res["passed"])}
            elif task == "gsm8k":
                answer = extract_answer(response)
                scores = {"accuracy": Accuracy(numeric=True).apply([answer], [src["target"][0]])[0]}
            else:
                random.seed(42 + j)
                scores = process_results(src["meta"], [response])
                weight = {
                    k: len(src["meta"]["instruction_id_list"])
                    for k in scores if k.startswith("inst_")
                }
            for k, v in scores.items():
                a, b = metrics.get(k, (0, 0))
                w = weight.get(k, 1)
                metrics[k] = [a + v * w, b + w]
            f.write(json.dumps(dict(index=j, score=scores, weights=weight)) + "\n")

    summary = {
        k: {"correct": round(a), "total": b, "pct": round(a / b * 100, 4)}
        for k, (a, b) in metrics.items()
    }
    print(task, summary, "max generated tokens", max(tokens), flush=True)
    (out_dir / (task + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    if len(sys.argv) != 4:
        print("Usage: python score_ep3.py <gsm8k|ifeval|humaneval|all> <bench_dir> <out_dir>", file=sys.stderr)
        sys.exit(2)
    task_arg, data_s, out_s = sys.argv[1:]
    data_dir, out_dir = pathlib.Path(data_s), pathlib.Path(out_s)
    script_dir = pathlib.Path(__file__).resolve().parent
    tasks = ["gsm8k", "ifeval", "humaneval"] if task_arg == "all" else [task_arg]

    agg = {}
    for t in tasks:
        agg[t] = score_task(t, data_dir, out_dir, script_dir)

    if task_arg == "all":
        gsm = agg["gsm8k"]["accuracy"]["pct"]
        if_ps = agg["ifeval"]["prompt_level_strict"]["pct"]
        if_pl = agg["ifeval"]["prompt_level_loose"]["pct"]
        he = agg["humaneval"]["pass@1"]["pct"]
        combined = {
            "gsm8k": round(gsm, 2),
            "ifeval_prompt_strict": round(if_ps, 2),
            "ifeval_prompt_loose": round(if_pl, 2),
            "humaneval_pass1": round(he, 2),
            "avg3": round((gsm + if_ps + he) / 3.0, 2),
        }
        (out_dir / "summary.json").write_text(json.dumps(combined, indent=2) + "\n")
        print("=== SUMMARY ===", json.dumps(combined, indent=2), flush=True)


if __name__ == "__main__":
    main()
