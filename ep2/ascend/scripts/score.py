import json, pathlib, random, runpy, sys
from langdetect import DetectorFactory

DetectorFactory.seed = 0
from evalscope.benchmarks.humaneval.humaneval_adapter import HumanevalAdapter
from evalscope.benchmarks.ifeval.utils import process_results
from evalscope.metrics.math.parser import extract_answer
from evalscope.metrics.nlp.metrics import Accuracy

task, data, output = sys.argv[1:]
out = pathlib.Path(output)
shared = pathlib.Path(__file__).resolve().parents[2] / "nvidia"
if task == "ifeval":
    runpy.run_path(str(shared / "rescore-ifeval.py"))
sandbox = (
    runpy.run_path(str(shared / "evalscope_humaneval.py"))
    if task == "humaneval"
    else {}
)
if task == "humaneval":
    sandbox["self_test"]()
original = [
    x
    for x in map(json.loads, (pathlib.Path(data) / "all.jsonl").open())
    if x["task"] == task
]
(file,) = (out / ("out-" + task)).glob("*/predictions/*/" + task + ".jsonl")
preds = sorted(map(json.loads, file.open()), key=lambda x: x["id"])
assert (
    len(original)
    == len(preds)
    == {"humaneval": 164, "gsm8k": 1319, "ifeval": 541}[task]
)
metrics = {}
tokens = []
with (out / (task + "-scored.jsonl")).open("w") as f:
    for j, (src, p) in enumerate(zip(original, preds)):
        assert p["success"] and p["id"] == j == src["index"] and int(p["gold"]) == j
        assert (
            len(p["origin_prompt"]) == 1
            and p["origin_prompt"][0]["prompt"] == src["question"]
        )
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
            scores = {
                "accuracy": Accuracy(numeric=True).apply([answer], [src["target"][0]])[
                    0
                ]
            }
        else:
            # EvalScope 1.14.1 can sample a fallback letter for punctuation constraints.
            random.seed(42 + j)
            scores = process_results(src["meta"], [response])
            weight = {
                k: len(src["meta"]["instruction_id_list"])
                for k in scores
                if k.startswith("inst_")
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
print(task, summary, "max generated tokens", max(tokens))
(out / (task + "-summary.json")).write_text(json.dumps(summary, indent=2))
