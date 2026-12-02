#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full validation set pure next-token-prediction cross-entropy evaluation.

Supports both single-GPU (`python scripts/eval_val_loss.py ...`) and multi-GPU
(`torchrun --nproc_per_node=4 scripts/eval_val_loss.py ...`) execution.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLUGINS_DIR = PROJECT_ROOT / "plugins"
if str(PLUGINS_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGINS_DIR))

from ep1_swift_plugins import Ep1PackedDataset  # noqa: E402


def _extract_router_indices(out, top_k: int) -> torch.Tensor:
    if isinstance(out, tuple):
        if len(out) >= 3 and isinstance(out[2], torch.Tensor):
            return out[2]
        logits = out[0]
    else:
        logits = out
    probs = F.softmax(logits.float(), dim=-1)
    _, indices = torch.topk(probs, k=top_k, dim=-1)
    return indices


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate full validation pure NTP loss and perplexity.")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="HuggingFace checkpoint directory")
    ap.add_argument("--val-dir", type=Path, default=Path("/data/ep1/datasets/pretrain_packed/val"))
    ap.add_argument("--batch-seqs", type=int, default=8)
    ap.add_argument("--max-seqs", type=int, default=0, help="0 means evaluate all sequences")
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    is_dist = "LOCAL_RANK" in os.environ
    if is_dist:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        device = torch.device("cuda", local_rank)
    else:
        rank = 0
        world = 1
        device = torch.device("cuda:0")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.ckpt_dir,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            local_files_only=True,
        ).to(device).eval()

        ds = Ep1PackedDataset(args.val_dir)
        n_seqs = len(ds) if args.max_seqs <= 0 else min(args.max_seqs, len(ds))
        local_indices = list(range(rank, n_seqs, world))

        # Optional MoE router load balance telemetry on first 128 sequences (rank 0)
        n_experts = int(getattr(model.config, "num_experts", 0) or 0)
        top_k = int(getattr(model.config, "num_experts_per_tok", 2) or 2)
        hooks = []
        moe_eval_counts = None
        capture = [False]
        if rank == 0 and n_experts > 0 and hasattr(model, "model") and hasattr(model.model, "layers"):
            n_layers = len(model.model.layers)
            moe_eval_counts = np.zeros((n_layers, n_experts), dtype=np.int64)

            def make_hook(layer_i: int):
                def _rh(_mod, _inp, out):
                    if not capture[0]:
                        return
                    r_idx = _extract_router_indices(out, top_k)
                    moe_eval_counts[layer_i] += torch.bincount(
                        r_idx.reshape(-1), minlength=n_experts
                    ).cpu().numpy()

                return _rh

            for i, layer in enumerate(model.model.layers):
                gate = getattr(getattr(layer, "mlp", None), "gate", None)
                if gate is not None:
                    hooks.append(gate.register_forward_hook(make_hook(i)))

        total_nll = 0.0
        total_valid_tokens = 0
        t0 = time.perf_counter()

        try:
            with torch.inference_mode():
                for start in range(0, len(local_indices), args.batch_seqs):
                    batch_ids = local_indices[start : start + args.batch_seqs]
                    capture[0] = (rank == 0) and (start < 128)

                    flat_ids, flat_lbl, flat_pos = [], [], []
                    for idx in batch_ids:
                        item = ds[idx]
                        flat_ids.extend(item["input_ids"])
                        flat_lbl.extend(item["labels"])
                        flat_pos.extend(item["position_ids"])

                    ids_t = torch.tensor([flat_ids], dtype=torch.long, device=device)
                    pos_t = torch.tensor([flat_pos], dtype=torch.long, device=device)
                    lbl_t = torch.tensor([flat_lbl], dtype=torch.long, device=device)

                    logits = model(input_ids=ids_t, position_ids=pos_t, use_cache=False).logits
                    shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
                    shift_labels = lbl_t[:, 1:].contiguous().view(-1)
                    valid_mask = shift_labels != -100
                    n_valid = int(valid_mask.sum().item())
                    total_nll += F.cross_entropy(
                        shift_logits[valid_mask].float(), shift_labels[valid_mask], reduction="sum"
                    ).item()
                    total_valid_tokens += n_valid

                    if rank == 0 and (start // args.batch_seqs) % 200 == 0 and start > 0:
                        print(
                            f"  [VAL-EVAL] rank0 {min(start + args.batch_seqs, len(local_indices))}/{len(local_indices)} "
                            f"local seqs | running loss={total_nll / max(total_valid_tokens, 1):.5f} "
                            f"| elapsed={time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )
        finally:
            for h in hooks:
                h.remove()

        if is_dist:
            stats = torch.tensor([total_nll, float(total_valid_tokens)], dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            total_nll = float(stats[0].item())
            total_valid_tokens = int(round(stats[1].item()))

        if rank == 0:
            mean_loss = total_nll / max(total_valid_tokens, 1)
            payload = {
                "checkpoint": args.ckpt_dir.as_posix(),
                "parameters": int(sum(p.numel() for p in model.parameters())),
                "val_seqs": n_seqs,
                "valid_loss_tokens": total_valid_tokens,
                "val_loss": round(mean_loss, 6),
                "val_ppl": round(math.exp(min(mean_loss, 20.0)), 4),
                "eval_sec": round(time.perf_counter() - t0, 2),
                "ranks": world,
            }
            if moe_eval_counts is not None and hooks:
                moe_avg = np.maximum(moe_eval_counts.mean(axis=1, keepdims=True), 1.0)
                moe_ratios = moe_eval_counts / moe_avg
                payload.update({
                    "moe_mean_max_load_ratio": round(float(moe_ratios.max(axis=1).mean()), 4),
                    "moe_mean_load_cv": round(float(moe_ratios.std(axis=1).mean()), 4),
                    "moe_dead_experts": int((moe_eval_counts == 0).sum()),
                })
            print(
                f"[VAL-EVAL RESULT] val_loss={payload['val_loss']:.6f} | val_ppl={payload['val_ppl']:.4f} "
                f"| tokens={total_valid_tokens:,} | seqs={n_seqs:,} | {payload['eval_sec']:.1f}s",
                flush=True,
            )
            if args.output_json is not None:
                args.output_json.parent.mkdir(parents=True, exist_ok=True)
                args.output_json.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
    finally:
        if is_dist:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
