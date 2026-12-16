"""Prepare and unify the 3 AllenAI RLVR datasets for EP3 (RLVR / GRPO).

Reads raw parquet files from --raw-dir and writes cleaned outputs to --out-dir
(never modifying shared read-only directories).
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

MAX_PROMPT_TOKENS = 1536
SEED = 42
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def _detect_shared_dir() -> Path:
    for cand in (
        os.environ.get("EP3_SHARED_DIR"),
        "/workspace/ep3-shared",
        "/data/ep3-shared",
        "/data/admin1/ep3-shared",
        "/data/admin1/ep3",
    ):
        if cand and Path(cand).is_dir():
            return Path(cand)
    return Path.cwd()


def strip_legacy_math_fewshot(prompt: str) -> str:
    """Extract the final Question from AllenAI's 4-shot MATH / 8-shot GSM8K prompt."""
    parts = re.split(r"(?:^|\n\n)Question:\s*", prompt.strip())
    q = parts[-1].strip() if len(parts) >= 2 else prompt.strip()
    q = re.sub(r"\n*Answer:\s*$", "", q).strip()
    if "\\boxed" not in q:
        q = q + MATH_SUFFIX
    return q


def build_schema() -> pa.Schema:
    msg_struct = pa.struct([("role", pa.string()), ("content", pa.string())])
    return pa.schema([
        ("messages", pa.list_(msg_struct)),
        ("rlvr_domain", pa.string()),
        ("sub_dataset", pa.string()),
        ("ground_truth", pa.string()),
        ("constraint_type", pa.string()),
        ("prompt_tokens", pa.int32()),
    ])


def write_rows(path: Path, rows: List[Dict[str, Any]], schema: pa.Schema) -> None:
    cols = {name: [r[name] for r in rows] for name in schema.names}
    table = pa.Table.from_pydict(cols, schema=schema)
    pq.write_table(table, path, compression="zstd")


def count_prompt_tokens(tok, prompts: List[str], batch_size: int = 1024) -> List[int]:
    lengths: List[int] = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        rendered = [
            tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in batch
        ]
        enc = tok(rendered, add_special_tokens=False, return_length=True,
                  return_attention_mask=False, truncation=False, verbose=False)
        lengths.extend(enc["length"])
    return lengths


def main():
    shared = _detect_shared_dir()
    parser = argparse.ArgumentParser(description="Prepare 3 AllenAI RLVR datasets for EP3 GRPO")
    parser.add_argument("--raw-dir", type=Path, default=shared / "datasets/raw")
    parser.add_argument("--out-dir", type=Path, default=Path.cwd() / "datasets/rlvr-prepared")
    parser.add_argument("--tokenizer", type=Path, default=shared / "models/MNN-Pocket-0.3B-SFT")
    parser.add_argument("--max-prompt-tokens", type=int, default=MAX_PROMPT_TOKENS)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rng = random.Random(SEED)

    math_raw: List[Tuple[str, str, str]] = []
    ifeval_raw: List[Tuple[str, str, str]] = []
    seen_ifeval = set()

    for repo_name in ("RLVR-GSM-MATH-IF-Mixed-Constraints", "RLVR-IFeval"):
        files = sorted((args.raw_dir / repo_name / "data").glob("*.parquet"))
        assert files, f"No parquet files found under {args.raw_dir / repo_name / 'data'}"
        for f in files:
            t = pq.read_table(f)
            for msgs, ds, gt, ct in zip(
                t["messages"].to_pylist(),
                t["dataset"].to_pylist(),
                t["ground_truth"].to_pylist(),
                t["constraint_type"].to_pylist(),
            ):
                if not msgs or gt is None:
                    continue
                user_text = msgs[0]["content"]
                if ds in ("MATH", "gsm8k"):
                    math_raw.append((strip_legacy_math_fewshot(user_text), str(ds), str(gt).strip()))
                elif ds == "ifeval":
                    key = (user_text, str(gt))
                    if key in seen_ifeval:
                        continue
                    seen_ifeval.add(key)
                    ifeval_raw.append((user_text, str(gt), str(ct or "")))

    code_files = sorted((args.raw_dir / "rlvr-code-data-python-r1-format-filtered" / "data").glob("*.parquet"))
    assert len(code_files) >= 1, f"No parquet files found under {args.raw_dir / 'rlvr-code-data-python-r1-format-filtered/data'}"
    code_raw: List[Tuple[str, str, str]] = []
    seen_code = set()
    skipped_code_gt = 0
    for f in code_files:
        t = pq.read_table(f)
        for msgs, gt, gp, diff in zip(
            t["messages"].to_pylist(),
            t["ground_truth"].to_pylist(),
            t["good_program"].to_pylist(),
            t["difficulty"].to_pylist(),
        ):
            if not msgs or not gt:
                skipped_code_gt += 1
                continue
            try:
                tests = json.loads(gt) if isinstance(gt, str) else gt
            except Exception:
                skipped_code_gt += 1
                continue
            if not isinstance(tests, list) or not tests:
                skipped_code_gt += 1
                continue
            user_text = msgs[0]["content"].strip()
            if not user_text or user_text in seen_code:
                continue
            seen_code.add(user_text)
            sub = f"code_good_d{diff}" if gp else f"code_d{diff}"
            code_raw.append((user_text, json.dumps(tests, ensure_ascii=False), sub))

    def materialize(raw_items, domain: str) -> Tuple[List[Dict[str, Any]], int]:
        lens = count_prompt_tokens(tok, [x[0] for x in raw_items])
        kept, dropped = [], 0
        for item, plen in zip(raw_items, lens):
            if plen > args.max_prompt_tokens:
                dropped += 1
                continue
            if domain == "math":
                prompt, sub, gt = item
                ct = ""
            elif domain == "ifeval":
                prompt, gt, ct = item
                sub = "ifeval"
            else:
                prompt, gt, sub = item
                ct = ""
            kept.append({
                "messages": [{"role": "user", "content": prompt}],
                "rlvr_domain": domain,
                "sub_dataset": sub,
                "ground_truth": gt,
                "constraint_type": ct,
                "prompt_tokens": int(plen),
            })
        rng.shuffle(kept)
        return kept, dropped

    print(f"Raw counts: math={len(math_raw)}, ifeval={len(ifeval_raw)}, code={len(code_raw)} (skipped_code_gt={skipped_code_gt})", flush=True)
    math_rows, math_drop = materialize(math_raw, "math")
    ifeval_rows, ifeval_drop = materialize(ifeval_raw, "ifeval")
    code_rows, code_drop = materialize(code_raw, "code")

    target_per_domain = min(len(math_rows), len(ifeval_rows), len(code_rows))
    code_good = [r for r in code_rows if r["sub_dataset"].startswith("code_good_")]
    code_other = [r for r in code_rows if not r["sub_dataset"].startswith("code_good_")]
    code_balanced = (code_good + code_other)[:target_per_domain]
    all_rows = math_rows[:target_per_domain] + ifeval_rows[:target_per_domain] + code_balanced
    rng.shuffle(all_rows)

    schema = build_schema()
    write_rows(args.out_dir / "math.parquet", math_rows, schema)
    write_rows(args.out_dir / "ifeval.parquet", ifeval_rows, schema)
    write_rows(args.out_dir / "code.parquet", code_rows, schema)
    write_rows(args.out_dir / "all.parquet", all_rows, schema)

    write_rows(args.out_dir / "smoke_math.parquet", math_rows[:32], schema)
    write_rows(args.out_dir / "smoke_ifeval.parquet", ifeval_rows[:32], schema)
    write_rows(args.out_dir / "smoke_code.parquet", code_rows[:32], schema)
    smoke_all = math_rows[:12] + ifeval_rows[:12] + code_balanced[:12]
    rng.shuffle(smoke_all)
    write_rows(args.out_dir / "smoke_all.parquet", smoke_all, schema)

    def summarize(rows):
        lens = sorted(r["prompt_tokens"] for r in rows)
        return {
            "count": len(rows),
            "sub_datasets": dict(Counter(r["sub_dataset"] for r in rows).most_common(10)),
            "prompt_tokens_p50": lens[len(lens) // 2],
            "prompt_tokens_p95": lens[int(len(lens) * 0.95)],
            "prompt_tokens_max": lens[-1],
        }

    stats = {
        "max_prompt_tokens": args.max_prompt_tokens,
        "code_shards_used": len(code_files),
        "dropped_overlong": {"math": math_drop, "ifeval": ifeval_drop, "code": code_drop},
        "math": summarize(math_rows),
        "ifeval": summarize(ifeval_rows),
        "code": summarize(code_rows),
        "all_balanced": {
            "count": len(all_rows),
            "per_domain": dict(Counter(r["rlvr_domain"] for r in all_rows)),
        },
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
