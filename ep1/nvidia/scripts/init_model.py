#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Initialize the default 357M Qwen2MoE random-weight model for EP1 pretraining.

Architecture (357,260,032 total params / 109.53M active params):
  - 20 layers, hidden_size=768, 12 attention heads, 4 KV heads (GQA)
  - 1 shared expert (I=384, sigmoid gate) + 16 routed experts (top-2, I=384)
  - Switch auxiliary load-balancing loss (router_aux_loss_coef=0.01)
  - Tied embeddings, padded vocab_size=32,128, max_position_embeddings=4096
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2MoeConfig, Qwen2MoeForCausalLM

VOCAB_SIZE = 32128


def init_model(tokenizer_dir: Path, out_dir: Path, seed: int = 42, force: bool = False) -> dict:
    if (
        not force
        and (out_dir / "config.json").is_file()
        and (out_dir / "model.safetensors").is_file()
    ):
        meta_path = out_dir / "EP1_MODEL_META.json"
        if meta_path.is_file():
            info = json.loads(meta_path.read_text(encoding="utf-8"))
            print(
                f"[SKIP] Initial model already exists: {out_dir} "
                f"(total={info['total_params']:,}, active={info['active_params']:,})"
            )
            return info
        print(f"[SKIP] Initial model already exists: {out_dir}")
        return {"path": out_dir.as_posix()}

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir.as_posix())

    torch.manual_seed(seed)
    cfg = Qwen2MoeConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=768,
        intermediate_size=1536,
        moe_intermediate_size=384,
        shared_expert_intermediate_size=384,
        num_hidden_layers=20,
        num_attention_heads=12,
        num_key_value_heads=4,
        num_experts=16,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        router_aux_loss_coef=0.01,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        initializer_range=0.02,
        tie_word_embeddings=True,
        use_cache=False,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )
    model = Qwen2MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
    total = sum(p.numel() for p in model.parameters())
    routed = sum(p.numel() for n, p in model.named_parameters() if ".mlp.experts." in n)
    shared = sum(p.numel() for n, p in model.named_parameters() if ".mlp.shared_expert" in n)
    active = total - int(routed * (14 / 16))
    emb = cfg.vocab_size * cfg.hidden_size

    model.save_pretrained(out_dir.as_posix(), safe_serialization=True)
    for fname in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        src = tokenizer_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    info = {
        "path": out_dir.as_posix(),
        "model_type": "qwen2_moe",
        "vocab_size": VOCAB_SIZE,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "num_experts": cfg.num_experts,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "moe_intermediate_size": cfg.moe_intermediate_size,
        "shared_expert_intermediate_size": cfg.shared_expert_intermediate_size,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": True,
        "seed": seed,
        "total_params": total,
        "active_params": active,
        "non_emb_total_params": total - emb,
        "non_emb_active_params": active - emb,
        "routed_expert_params": routed,
        "shared_expert_params": shared,
    }
    (out_dir / "EP1_MODEL_META.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(
        f"[INIT OK] {out_dir}: total={total:,} ({total/1e6:.2f}M), "
        f"active={active:,} ({active/1e6:.2f}M)"
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Initialize EP1 357M Qwen2MoE random-weight model")
    ap.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("/data/ep1/tokenizers/deepseek-coder-1.3b-base"),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/moe_350m_init"),
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="Overwrite existing model directory")
    args = ap.parse_args()
    init_model(args.tokenizer_dir, args.output_dir, seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()
