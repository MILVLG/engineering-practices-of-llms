"""Build the three chat benchmark inputs from the original public datasets."""

import gzip
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
raw = root / "raw"
examples = []
for line in (raw / "gsm-train.jsonl").open():
    row = json.loads(line)
    reasoning, gold = row["answer"].rsplit("####", 1)
    examples.append(
        f"{row['question']}\n\nReasoning:\n{reasoning.strip()}\n\nANSWER: \\boxed{{{gold.strip()}}}"
    )
    if len(examples) == 4:
        break
prefix = (
    "Here are some examples of how to solve similar problems:\n\n"
    + "\n\n".join(examples)
    + "\n\n"
)
rows = []
for task, name, count in [
    ("gsm8k", "gsm-test.jsonl", 1319),
    ("ifeval", "ifeval.jsonl", 541),
    ("humaneval", "HumanEval.jsonl.gz", 164),
]:
    folder = root / task
    folder.mkdir(exist_ok=True)
    source = raw / name
    opener = gzip.open if source.suffix == ".gz" else open
    with (
        opener(source, "rt", encoding="utf8") as f,
        (folder / "test.jsonl").open("w") as out,
    ):
        group = list(map(json.loads, f))
        assert len(group) == count
        for i, row in enumerate(group):
            target = None
            if task == "gsm8k":
                prompt = (
                    prefix
                    + row["question"]
                    + "\nPlease reason step by step, and put your final answer within \\boxed{}."
                )
                target = [row["answer"].rsplit("####", 1)[1].strip()]
                meta = {}
            elif task == "humaneval":
                prompt = (
                    "Read the following function signature and docstring, and fully implement the function described. "
                    "Your response should only contain the code for this function.\n"
                    + row["prompt"]
                )
                meta = {k: row[k] for k in ("task_id", "entry_point", "prompt", "test")}
            else:
                prompt, meta = row["prompt"], row
            rows.append(
                dict(task=task, index=i, question=prompt, target=target, meta=meta)
            )
            out.write(json.dumps(dict(question=prompt, answer=str(i))) + "\n")
    # The AISBench JSONL loader opens both splits. ZeroRetriever uses no train examples.
    (folder / "train.jsonl").write_text(
        (folder / "test.jsonl").read_text().splitlines()[0] + "\n"
    )
(root / "all.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
