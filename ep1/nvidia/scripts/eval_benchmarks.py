#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4-GPU parallel log-likelihood benchmark evaluator for HuggingFace checkpoints.

Evaluates three standard benchmarks with one model replica per GPU:
  - C-Eval (val, 5-shot, 1,346 questions)      -> acc
  - HellaSwag (validation, 10-shot, 10,042)    -> acc_norm (and acc)
  - ARC-Easy (test, 0-shot, 2,376 questions)   -> acc and acc_norm
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HELLASWAG_FEWSHOT_SEED = 42
HELLASWAG_SHOTS = 10

CEVAL_DESCRIPTIONS: Dict[str, str] = {
    "accountant": "以下是中国关于注册会计师的单项选择题，请选出其中的正确答案。\n\n",
    "advanced_mathematics": "以下是中国关于高等数学的单项选择题，请选出其中的正确答案。\n\n",
    "art_studies": "以下是中国关于艺术学的单项选择题，请选出其中的正确答案。\n\n",
    "basic_medicine": "以下是中国关于基础医学的单项选择题，请选出其中的正确答案。\n\n",
    "business_administration": "以下是中国关于工商管理的单项选择题，请选出其中的正确答案。\n\n",
    "chinese_language_and_literature": "以下是中国关于中国语言文学的单项选择题，请选出其中的正确答案。\n\n",
    "civil_servant": "以下是中国关于公务员的单项选择题，请选出其中的正确答案。\n\n",
    "clinical_medicine": "以下是中国关于临床医学的单项选择题，请选出其中的正确答案。\n\n",
    "college_chemistry": "以下是中国关于大学化学的单项选择题，请选出其中的正确答案。\n\n",
    "college_economics": "以下是中国关于大学经济学的单项选择题，请选出其中的正确答案。\n\n",
    "college_physics": "以下是中国关于大学物理的单项选择题，请选出其中的正确答案。\n\n",
    "college_programming": "以下是中国关于大学编程的单项选择题，请选出其中的正确答案。\n\n",
    "computer_architecture": "以下是中国关于计算机组成的单项选择题，请选出其中的正确答案。\n\n",
    "computer_network": "以下是中国关于计算机网络的单项选择题，请选出其中的正确答案。\n\n",
    "discrete_mathematics": "以下是中国关于离散数学的单项选择题，请选出其中的正确答案。\n\n",
    "education_science": "以下是中国关于教育学的单项选择题，请选出其中的正确答案。\n\n",
    "electrical_engineer": "以下是中国关于注册电气工程师的单项选择题，请选出其中的正确答案。\n\n",
    "environmental_impact_assessment_engineer": "以下是中国关于环境影响评价工程师的单项选择题，请选出其中的正确答案。\n\n",
    "fire_engineer": "以下是中国关于注册消防工程师的单项选择题，请选出其中的正确答案。\n\n",
    "high_school_biology": "以下是中国关于高中生物的单项选择题，请选出其中的正确答案。\n\n",
    "high_school_chemistry": "以下是中国关于高中化学的单项选择题，请选出其中的正确答案。\n\n",
    "high_school_chinese": "以下是中国关于高中语文的单项选择题，请选出其中的正确答案。\n\n",
    "high_school_geography": "以下是中国关于高中地理的单项选择题，请选出其中的正确答案。\n\n",
    "high_school_history": "以下是中国关于高中历史的单项选择题，请选出其中的正确答案。\n\n",
    "high_school_mathematics": "以下是中国关于高中数学的单项选择题，请选出其中的正确答案。\n\n",
    "high_school_physics": "以下是中国关于高中物理的单项选择题，请选出其中的正确答案。\n\n",
    "high_school_politics": "以下是中国关于高中政治的单项选择题，请选出其中的正确答案。\n\n",
    "ideological_and_moral_cultivation": "以下是中国关于思想道德修养与法律基础的单项选择题，请选出其中的正确答案。\n\n",
    "law": "以下是中国关于法学的单项选择题，请选出其中的正确答案。\n\n",
    "legal_professional": "以下是中国关于法律职业资格的单项选择题，请选出其中的正确答案。\n\n",
    "logic": "以下是中国关于逻辑学的单项选择题，请选出其中的正确答案。\n\n",
    "mao_zedong_thought": "以下是中国关于毛泽东思想和中国特色社会主义理论体系概论的单项选择题，请选出其中的正确答案。\n\n",
    "marxism": "以下是中国关于马克思主义基本原理的单项选择题，请选出其中的正确答案。\n\n",
    "metrology_engineer": "以下是中国关于注册计量师的单项选择题，请选出其中的正确答案。\n\n",
    "middle_school_biology": "以下是中国关于初中生物的单项选择题，请选出其中的正确答案。\n\n",
    "middle_school_chemistry": "以下是中国关于初中化学的单项选择题，请选出其中的正确答案。\n\n",
    "middle_school_geography": "以下是中国关于初中地理的单项选择题，请选出其中的正确答案。\n\n",
    "middle_school_history": "以下是中国关于初中历史的单项选择题，请选出其中的正确答案。\n\n",
    "middle_school_mathematics": "以下是中国关于初中数学的单项选择题，请选出其中的正确答案。\n\n",
    "middle_school_physics": "以下是中国关于初中物理的单项选择题，请选出其中的正确答案。\n\n",
    "middle_school_politics": "以下是中国关于初中政治的单项选择题，请选出其中的正确答案。\n\n",
    "modern_chinese_history": "以下是中国关于近代史纲要的单项选择题，请选出其中的正确答案。\n\n",
    "operating_system": "以下是中国关于操作系统的单项选择题，请选出其中的正确答案。\n\n",
    "physician": "以下是中国关于医师资格的单项选择题，请选出其中的正确答案。\n\n",
    "plant_protection": "以下是中国关于植物保护的单项选择题，请选出其中的正确答案。\n\n",
    "probability_and_statistics": "以下是中国关于概率统计的单项选择题，请选出其中的正确答案。\n\n",
    "professional_tour_guide": "以下是中国关于导游资格的单项选择题，请选出其中的正确答案。\n\n",
    "sports_science": "以下是中国关于体育学的单项选择题，请选出其中的正确答案。\n\n",
    "tax_accountant": "以下是中国关于税务师的单项选择题，请选出其中的正确答案。\n\n",
    "teacher_qualification": "以下是中国关于教师资格的单项选择题，请选出其中的正确答案。\n\n",
    "urban_and_rural_planner": "以下是中国关于注册城乡规划师的单项选择题，请选出其中的正确答案。\n\n",
    "veterinary_medicine": "以下是中国关于兽医学的单项选择题，请选出其中的正确答案。\n\n",
}


def _read_parquet(candidates: List[Path]) -> List[Dict[str, Any]]:
    for p in candidates:
        if p.is_file():
            return pq.read_table(p).to_pylist()
    raise FileNotFoundError(f"Could not find parquet file among: {[str(c) for c in candidates]}")


def _preprocess_hellaswag(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def _hellaswag_prompt(row: Dict[str, Any]) -> str:
    ctx = row["ctx_a"] + " " + row["ctx_b"].capitalize()
    return _preprocess_hellaswag(row["activity_label"] + ": " + ctx)


def _ceval_prompt(row: Dict[str, Any], answer: str = "") -> str:
    choices = "\n".join(f"{letter}. {row[letter]}" for letter in "ABCD")
    return f"{row['question'].strip()}\n{choices}\n答案：{answer}"


def load_ceval(data_dir: Path) -> List[Dict[str, Any]]:
    root = data_dir / "ceval" / "ceval-exam"
    if not root.is_dir():
        root = data_dir / "ceval"
    if not root.is_dir():
        raise FileNotFoundError(f"C-Eval directory not found under {data_dir}")

    examples: List[Dict[str, Any]] = []
    for subj_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        subj = subj_dir.name
        desc = CEVAL_DESCRIPTIONS.get(
            subj, f"以下是中国关于{subj.replace('_', ' ')}的单项选择题，请选出其中的正确答案。\n\n"
        )
        dev_rows = _read_parquet([subj_dir / "dev-00000-of-00001.parquet", subj_dir / "dev.parquet"])
        val_rows = _read_parquet([subj_dir / "val-00000-of-00001.parquet", subj_dir / "val.parquet"])
        if len(dev_rows) != 5:
            raise ValueError(f"C-Eval {subj}: expected 5 dev rows, got {len(dev_rows)}")
        prefix = desc + "\n\n".join(_ceval_prompt(r, " " + r["answer"]) for r in dev_rows)
        for idx, r in enumerate(val_rows):
            examples.append({
                "id": f"{subj}/{idx}",
                "prompt": prefix + "\n\n" + _ceval_prompt(r),
                "choices": list("ABCD"),
                "labels": list("ABCD"),
                "target": r["answer"],
            })
    return examples


def load_hellaswag(data_dir: Path) -> List[Dict[str, Any]]:
    train_table = None
    for p in (
        data_dir / "hellaswag" / "train.parquet",
        data_dir / "hellaswag" / "hellaswag_train.parquet",
        data_dir / "hellaswag_train.parquet",
    ):
        if p.is_file():
            train_table = pq.read_table(p)
            break
    if train_table is None:
        raise FileNotFoundError(f"HellaSwag train parquet not found under {data_dir}")

    val_rows = _read_parquet([
        data_dir / "hellaswag" / "validation.parquet",
        data_dir / "hellaswag" / "hellaswag_validation.parquet",
        data_dir / "hellaswag_validation.parquet",
    ])
    fewshot_indices = random.Random(HELLASWAG_FEWSHOT_SEED).sample(range(train_table.num_rows), HELLASWAG_SHOTS)
    shots = train_table.take(fewshot_indices).to_pylist()
    prefix = "\n\n".join(
        _hellaswag_prompt(r) + " " + _preprocess_hellaswag(r["endings"][int(r["label"])])
        for r in shots
    )
    return [
        {
            "id": str(idx),
            "prompt": prefix + "\n\n" + _hellaswag_prompt(r),
            "choices": [_preprocess_hellaswag(e) for e in r["endings"]],
            "labels": list(range(len(r["endings"]))),
            "target": int(r["label"]),
        }
        for idx, r in enumerate(val_rows)
    ]


def load_arc_easy(data_dir: Path) -> List[Dict[str, Any]]:
    test_rows = _read_parquet([
        data_dir / "arc_easy" / "test.parquet",
        data_dir / "arc_easy" / "test-00000-of-00001.parquet",
        data_dir / "allenai" / "ai2_arc" / "ARC-Easy" / "test-00000-of-00001.parquet",
    ])
    return [
        {
            "id": r["id"],
            "prompt": f"Question: {r['question']}\nAnswer:",
            "choices": r["choices"]["text"],
            "labels": r["choices"]["label"],
            "target": r["answerKey"],
        }
        for r in test_rows
    ]


def encode_pair(tokenizer, context: str, continuation: str) -> Tuple[List[int], List[int]]:
    """Match lm-eval HFLM._encode_pair word-boundary tokenization."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole_enc = tokenizer.encode(context + continuation, add_special_tokens=False)
    context_enc = tokenizer.encode(context, add_special_tokens=False)
    return context_enc, whole_enc[len(context_enc):]


@torch.inference_mode()
def score_mc_examples(
    model,
    tokenizer,
    examples: List[Dict[str, Any]],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pad_id = int(pad_id)

    requests: List[Tuple[int, int, List[int], List[int]]] = []
    for ex_idx, row in enumerate(examples):
        for ch_idx, choice in enumerate(row["choices"]):
            ctx_ids, cont_ids = encode_pair(tokenizer, row["prompt"], " " + choice)
            if not cont_ids:
                requests.append((ex_idx, ch_idx, ctx_ids[-max_length:], []))
                continue
            full = (ctx_ids + cont_ids)[-(max_length + 1):]
            inp_ids = full[:-1]
            eff_cont = cont_ids[-len(inp_ids):] if len(cont_ids) > len(inp_ids) else cont_ids
            requests.append((ex_idx, ch_idx, inp_ids, eff_cont))

    order = sorted(range(len(requests)), key=lambda i: len(requests[i][2]), reverse=True)
    scores_flat = [0.0] * len(requests)

    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        bsz = len(batch_indices)
        max_s = max(len(requests[i][2]) for i in batch_indices)

        tokens = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
        for row_i, req_i in enumerate(batch_indices):
            ids = requests[req_i][2]
            tokens[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

        logits = model(input_ids=tokens, use_cache=False).logits  # [B, S, V]

        for row_i, req_i in enumerate(batch_indices):
            _, _, inp_ids, cont_ids = requests[req_i]
            if not cont_ids:
                scores_flat[req_i] = 0.0
                continue
            c_len = len(cont_ids)
            end_pos = len(inp_ids)
            start_pos = end_pos - c_len
            sub_logits = logits[row_i, start_pos:end_pos, :].float()
            log_probs = F.log_softmax(sub_logits, dim=-1)
            target_t = torch.tensor(cont_ids, dtype=torch.long, device=device)
            tok_ll = log_probs.gather(1, target_t.unsqueeze(1)).squeeze(1)
            scores_flat[req_i] = float(tok_ll.sum().item())

    per_ex: List[List[float]] = [[0.0] * len(row["choices"]) for row in examples]
    for req_i, (ex_idx, ch_idx, _, _) in enumerate(requests):
        per_ex[ex_idx][ch_idx] = scores_flat[req_i]

    results: List[Dict[str, Any]] = []
    for row, ll in zip(examples, per_ex):
        choices = row["choices"]
        labels = row["labels"]
        best = max(range(len(choices)), key=ll.__getitem__)
        norm_best = max(range(len(choices)), key=lambda i: ll[i] / max(len(choices[i]), 1))
        results.append({
            "id": row["id"],
            "target": row["target"],
            "prediction": labels[best],
            "normalized_prediction": labels[norm_best],
            "loglikelihood": ll,
        })
    return results


def summarize_task(task: str, predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(predictions)
    acc_correct = sum(r["prediction"] == r["target"] for r in predictions)
    norm_correct = sum(r["normalized_prediction"] == r["target"] for r in predictions)
    if task == "ceval":
        return {
            "n": n,
            "correct": {"acc": acc_correct},
            "scores": {"acc": acc_correct / max(n, 1)},
        }
    return {
        "n": n,
        "correct": {"acc": acc_correct, "acc_norm": norm_correct},
        "scores": {
            "acc": acc_correct / max(n, 1),
            "acc_norm": norm_correct / max(n, 1),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate C-Eval, HellaSwag, and ARC-Easy on HuggingFace checkpoints.")
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("/data/ep1/datasets/eval"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["ceval", "hellaswag", "arc_easy"],
        choices=["ceval", "hellaswag", "arc_easy"],
    )
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--smoke", action="store_true", help="Evaluate only 16 examples per task")
    args = ap.parse_args()

    is_dist = "LOCAL_RANK" in os.environ
    if is_dist:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("gloo")
        rank = dist.get_rank()
        world = dist.get_world_size()
        device = torch.device("cuda", local_rank)
    else:
        rank = 0
        world = 1
        device = torch.device("cuda:0")

    try:
        t_all = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            args.ckpt_dir,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(args.ckpt_dir, local_files_only=True)
        n_params = int(sum(p.numel() for p in model.parameters()))

        if rank == 0:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[EVAL-BENCH] ckpt={args.ckpt_dir} | params={n_params:,} | ranks={world} "
                f"| tasks={args.tasks} | bs={args.batch_size}",
                flush=True,
            )

        loaders = {
            "ceval": load_ceval,
            "hellaswag": load_hellaswag,
            "arc_easy": load_arc_easy,
        }
        shots_map = {"ceval": 5, "hellaswag": 10, "arc_easy": 0}
        summary: Dict[str, Any] = {
            "checkpoint": args.ckpt_dir.as_posix(),
            "parameters": n_params,
            "ranks": world,
            "shots": {t: shots_map[t] for t in args.tasks},
            "tasks": {},
        }

        for task in args.tasks:
            examples = loaders[task](args.data_dir)
            if args.smoke:
                examples = examples[:16]
            local = examples[rank::world]
            if is_dist:
                dist.barrier()
            t0 = time.perf_counter()
            local_preds = score_mc_examples(
                model=model,
                tokenizer=tokenizer,
                examples=local,
                max_length=args.max_length,
                batch_size=args.batch_size,
                device=device,
            )
            torch.cuda.synchronize()
            if is_dist:
                gathered = [None] * world if rank == 0 else None
                dist.gather_object(local_preds, gathered, dst=0)
            else:
                gathered = [local_preds]
            if rank == 0:
                indexed = {r["id"]: r for shard in gathered for r in shard}
                ordered = [indexed[ex["id"]] for ex in examples]
                res = summarize_task(task, ordered)
                res["wall_sec"] = round(time.perf_counter() - t0, 2)
                summary["tasks"][task] = res
                (args.output_dir / f"{task}_predictions.json").write_text(
                    json.dumps(ordered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                scores_str = ", ".join(
                    f"{k}={v*100:.2f}% ({res['correct'][k]}/{res['n']})" for k, v in res["scores"].items()
                )
                print(f"[EVAL-BENCH] {task:10s} | {scores_str} | {res['wall_sec']:.1f}s", flush=True)

        if rank == 0:
            summary["total_wall_sec"] = round(time.perf_counter() - t_all, 2)
            out_json = args.output_dir / "benchmarks_summary.json"
            out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[EVAL-BENCH DONE] saved -> {out_json} (total {summary['total_wall_sec']:.1f}s)", flush=True)
    finally:
        if is_dist:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
