import re, sys, time
from pathlib import Path
import swanlab

root = Path(sys.argv[1])
run = swanlab.init(
    project="pocket-dolci-sft",
    experiment_name="pocket-ascend-" + root.name,
    mode="cloud",
    logdir=str(root / "swanlogs"),
    config=dict(
        model="MNN-Pocket-0.3B-Base",
        framework="MindSpeed-LLM FSDP2",
        dataset="Fangzhewei/dolci-instruct-sft-pocket-4096-single-turn-no-reasoning",
        examples=1231406,
        global_batch_size=128,
        epoch_count=3,
        npu_count=4,
        seed=42,
        lr=1e-5,
        warmup_ratio=0.05,
    ),
)


def parse(line):
    m = re.search(r"iteration\s+(\d+)\s*/\s*(\d+)\s*\|", line)
    if not m:
        return
    i = int(m[1])
    vals = {
        k: float(v)
        for k, v in re.findall(r"([^|]+?):\s*([-+0-9.Ee]+)\s*\|?", line[m.end() :])
    }
    vals = {k.strip(): v for k, v in vals.items()}
    out = {
        d: vals[k]
        for k, d in [
            ("lm loss", "train/loss"),
            ("grad norm", "train/grad_norm"),
            ("learning rate", "train/lr"),
            ("elapsed time per iteration (ms)", "train/step_ms"),
            ("consumed tokens", "train/tokens"),
        ]
        if k in vals
    }
    assert "train/loss" in out and "train/grad_norm" in out
    out["train/epoch"] = i / 9621
    swanlab.log(out, step=i)
    if i < 4 or i % 100 == 0:
        print("submitted step", i, out, flush=True)


root.joinpath("monitor.ready").touch()
p = root / "train.log"
while not p.exists():
    if (root / "finished").exists():
        swanlab.finish()
        sys.exit(0)
    time.sleep(1)
with p.open(errors="replace") as f:
    while True:
        line = f.readline()
        if line:
            parse(line)
            continue
        if (root / "finished").exists():
            break
        time.sleep(1)
swanlab.finish()
