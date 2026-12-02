#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ms-swift external plugin for EP1 NVIDIA pretraining.

Provides three capabilities without modifying upstream ms-swift:
1. Compact offline pre-packed `uint16` mmap dataset loader (`Ep1PackedDataset`):
   Hooks `get_cached_dataset` so any directory passed to `--cached_dataset` or
   `--cached_val_dataset` (including `#N` subsampling, e.g. `val#2048`) that
   contains `ep1_packed_meta.json` loads via zero-copy mmap and emits per-document
   reset `position_ids` and `labels[doc_start] = -100` for FlashAttention-2 varlen
   cross-document isolation.
2. Qwen2MoE Liger kernel registration:
   Registers `qwen2_moe` in `liger_kernel.transformers.monkey_patch` so
   `--use_liger_kernel true` activates fused RMSNorm, RoPE, SwiGLU, Triton MoE
   experts, and FusedLinearCrossEntropy.
3. `ep1_step_timer` callback (`--callbacks ep1_step_timer`):
   Records steady-state step latency, peak GPU VRAM, and effective tokens/sec
   to `$EP1_BENCH_OUT` when set.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from types import MethodType
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset, Dataset
from transformers import TrainerControl, TrainerState

from swift.callbacks import TrainerCallback, callbacks_map
from swift.dataset import DatasetLoader
from swift.dataset.dataset_syntax import DatasetSyntax
from swift.pipelines import utils as _swift_pipe_utils
from swift.pipelines.train import sft as _swift_sft_mod


class Ep1PackedDataset(Dataset):
    """Zero-copy mmap dataset over offline pre-packed `uint16` token sequences."""

    def __init__(
        self,
        root_dir: str | Path,
        sample_n: Optional[int] = None,
        seed: int = 42,
        shuffle_sample: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        meta_path = self.root_dir / "ep1_packed_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing {meta_path}")
        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.num_total_seqs = int(self.meta["num_seqs"])
        self.num_total_tokens = int(self.meta["total_tokens"])
        self.num_total_docs = int(self.meta["num_chunks"])
        self.max_length = int(self.meta["max_length"])

        self._tokens: Optional[np.memmap] = None
        self._seq_offsets: Optional[np.memmap] = None
        self._doc_lens: Optional[np.memmap] = None
        self._seq_doc_offsets: Optional[np.memmap] = None

        seq_offsets = np.memmap(self.root_dir / "seq_offsets.bin", dtype=np.int64, mode="r")
        all_lens = (seq_offsets[1:] - seq_offsets[:-1]).astype(np.int32)
        del seq_offsets

        if sample_n is not None and sample_n < self.num_total_seqs:
            if shuffle_sample:
                rng = np.random.RandomState(seed)
                self._indices: Optional[np.ndarray] = np.sort(
                    rng.choice(self.num_total_seqs, size=sample_n, replace=False)
                ).astype(np.int64)
            else:
                self._indices = np.arange(sample_n, dtype=np.int64)
            self.packed_length: np.ndarray = all_lens[self._indices]
        else:
            self._indices = None
            self.packed_length = all_lens

    def _ensure_open(self) -> None:
        if self._tokens is None:
            self._tokens = np.memmap(self.root_dir / "tokens.bin", dtype=np.uint16, mode="r")
            self._seq_offsets = np.memmap(self.root_dir / "seq_offsets.bin", dtype=np.int64, mode="r")
            self._doc_lens = np.memmap(self.root_dir / "doc_lens.bin", dtype=np.uint16, mode="r")
            self._seq_doc_offsets = np.memmap(self.root_dir / "seq_doc_offsets.bin", dtype=np.int64, mode="r")

    def __len__(self) -> int:
        return int(len(self.packed_length))

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        self._ensure_open()
        real_idx = int(self._indices[idx]) if self._indices is not None else int(idx)
        t0 = int(self._seq_offsets[real_idx])
        t1 = int(self._seq_offsets[real_idx + 1])
        d0 = int(self._seq_doc_offsets[real_idx])
        d1 = int(self._seq_doc_offsets[real_idx + 1])

        ids = np.asarray(self._tokens[t0:t1], dtype=np.int64)
        dlens = self._doc_lens[d0:d1]
        seq_len = len(ids)

        labels = ids.copy()
        pos = np.empty(seq_len, dtype=np.int64)
        cursor = 0
        for d in dlens:
            di = int(d)
            labels[cursor] = -100
            pos[cursor : cursor + di] = np.arange(di, dtype=np.int64)
            cursor += di

        return {
            "input_ids": ids.tolist(),
            "labels": labels.tolist(),
            "position_ids": pos.tolist(),
            "length": seq_len,
        }

    def __repr__(self) -> str:
        avg_len = float(np.mean(self.packed_length)) if len(self.packed_length) else 0.0
        return (
            f"Ep1PackedDataset(root={self.root_dir}, seqs={len(self):,}, "
            f"avg_len={avg_len:.1f}, total_tokens={int(np.sum(self.packed_length)):,})"
        )


def _split_path_and_sample(raw_path: str) -> tuple[str, Optional[int]]:
    if os.path.exists(raw_path):
        return raw_path, None
    path, sample = DatasetSyntax._safe_split(raw_path, "#", True, "right")
    return path, (int(sample) if sample is not None else None)


def _is_ep1_packed_dir(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "ep1_packed_meta.json"))


_ORIG_GET_CACHED_DATASET = _swift_pipe_utils.get_cached_dataset


def _ep1_get_cached_dataset(args):
    """Drop-in wrapper around `get_cached_dataset` supporting `Ep1PackedDataset`."""
    train_specs = list(args.cached_dataset or [])
    val_specs = list(args.cached_val_dataset or [])

    has_compact = False
    for raw in train_specs + val_specs:
        base_path, _ = _split_path_and_sample(raw)
        if _is_ep1_packed_dir(base_path):
            has_compact = True
            break

    if not has_compact:
        return _ORIG_GET_CACHED_DATASET(args)

    train_datasets: List[Any] = []
    val_datasets: List[Any] = []
    for specs, out_list in ((train_specs, train_datasets), (val_specs, val_datasets)):
        for raw in specs:
            base_path, sample_n = _split_path_and_sample(raw)
            if _is_ep1_packed_dir(base_path):
                ds = Ep1PackedDataset(
                    base_path,
                    sample_n=sample_n,
                    seed=int(getattr(args, "data_seed", 42) or 42),
                    shuffle_sample=bool(getattr(args, "dataset_shuffle", True)),
                )
                out_list.append(ds)
            else:
                orig_t, orig_v = args.cached_dataset, args.cached_val_dataset
                try:
                    args.cached_dataset, args.cached_val_dataset = [raw], []
                    sub_t, _ = _ORIG_GET_CACHED_DATASET(args)
                    out_list.extend(sub_t)
                finally:
                    args.cached_dataset, args.cached_val_dataset = orig_t, orig_v
    return train_datasets, val_datasets


_ORIG_CONCAT_DATASETS = DatasetLoader.concat_datasets


@staticmethod
def _ep1_concat_datasets(datasets: List[Any]):
    if len(datasets) == 0:
        return None
    if len(datasets) == 1:
        return datasets[0]
    if any(isinstance(d, Ep1PackedDataset) for d in datasets):
        return ConcatDataset(datasets)
    return _ORIG_CONCAT_DATASETS(datasets)


_swift_pipe_utils.get_cached_dataset = _ep1_get_cached_dataset
_swift_sft_mod.get_cached_dataset = _ep1_get_cached_dataset
DatasetLoader.concat_datasets = _ep1_concat_datasets


def _register_qwen2_moe_liger() -> None:
    try:
        from liger_kernel.transformers import monkey_patch as _mp
        from liger_kernel.transformers.model.qwen3_moe import lce_forward as _moe_lce_forward
        from liger_kernel.transformers.rms_norm import LigerRMSNorm
        from liger_kernel.transformers.rope import liger_rotary_pos_emb
        from liger_kernel.transformers.swiglu import LigerExperts, LigerSwiGLUMLP
    except ImportError:
        return

    if "qwen2_moe" in _mp.MODEL_TYPE_TO_APPLY_LIGER_FN:
        return

    def apply_liger_kernel_to_qwen2_moe(
        rope: bool = True,
        cross_entropy: bool = False,
        fused_linear_cross_entropy: bool = True,
        rms_norm: bool = True,
        swiglu: bool = True,
        model=None,
    ) -> None:
        from transformers.models.qwen2_moe import modeling_qwen2_moe

        if rope:
            modeling_qwen2_moe.apply_rotary_pos_emb = liger_rotary_pos_emb
        if rms_norm:
            modeling_qwen2_moe.Qwen2MoeRMSNorm = LigerRMSNorm
        if fused_linear_cross_entropy:
            if model is not None:
                model.forward = MethodType(_moe_lce_forward, model)
            else:
                modeling_qwen2_moe.Qwen2MoeForCausalLM.forward = _moe_lce_forward
        if swiglu:
            modeling_qwen2_moe.Qwen2MoeExperts = LigerExperts
        if model is not None:
            base = getattr(model, model.base_model_prefix, model)
            if rms_norm:
                _mp._patch_rms_norm_module(base.norm)
            for layer in base.layers:
                if rms_norm:
                    _mp._patch_rms_norm_module(layer.input_layernorm)
                    _mp._patch_rms_norm_module(layer.post_attention_layernorm)
                if swiglu:
                    if hasattr(layer.mlp, "shared_expert"):
                        _mp._patch_swiglu_module(layer.mlp.shared_expert, LigerSwiGLUMLP)
                    if hasattr(layer.mlp, "experts"):
                        _mp._patch_swiglu_module(layer.mlp.experts, LigerExperts)

    _mp.MODEL_TYPE_TO_APPLY_LIGER_FN["qwen2_moe"] = apply_liger_kernel_to_qwen2_moe


_register_qwen2_moe_liger()


class Ep1StepTimerCallback(TrainerCallback):
    """Step latency, throughput, and peak VRAM logger."""

    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.step_times: List[float] = []
        self._t0: Optional[float] = None
        self.mean_tokens_per_sample: Optional[float] = None
        self.last_loss: Optional[float] = None
        self.last_aux_loss: Optional[float] = None
        self.train_start_wall: Optional[float] = None

    def on_train_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        ds = getattr(self.trainer, "train_dataset", None)
        if ds is not None:
            if hasattr(ds, "packed_length") and len(ds.packed_length) > 0:
                self.mean_tokens_per_sample = float(np.mean(ds.packed_length))
            elif hasattr(ds, "dataset") and "length" in getattr(ds.dataset, "column_names", []):
                lens = ds.dataset["length"]
                self.mean_tokens_per_sample = float(np.mean(lens)) if len(lens) else None
            elif hasattr(ds, "column_names") and "length" in ds.column_names:
                lens = ds["length"]
                self.mean_tokens_per_sample = float(np.mean(lens)) if len(lens) else None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.train_start_wall = time.perf_counter()

    def on_step_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if self._t0 is not None:
            self.step_times.append(time.perf_counter() - self._t0)
            self._t0 = None

    def on_log(self, args, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs:
            if "loss" in logs:
                try:
                    self.last_loss = float(logs["loss"])
                except Exception:
                    pass
            if "aux_loss" in logs:
                try:
                    self.last_aux_loss = float(logs["aux_loss"])
                except Exception:
                    pass

    def on_train_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        out_path = os.environ.get("EP1_BENCH_OUT")
        if not out_path:
            return
        total_wall = time.perf_counter() - self.train_start_wall if self.train_start_wall else 0.0

        peak_alloc = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        peak_res = torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0

        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0

        if dist.is_available() and dist.is_initialized():
            t = torch.tensor([peak_alloc, peak_res], device=torch.cuda.current_device(), dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            peak_alloc, peak_res = float(t[0].item()), float(t[1].item())

        if rank != 0:
            return

        sp_size = max(1, int(getattr(self.trainer.template, "sequence_parallel_size", 1)))
        dp_size = max(1, world_size // sp_size)
        mbs = int(args.per_device_train_batch_size)
        ga = int(args.gradient_accumulation_steps)
        eff_samples_per_step = mbs * ga * dp_size
        max_len = int(getattr(self.trainer.template, "max_length", 4096) or 4096)
        mean_tps = self.mean_tokens_per_sample or float(max_len)

        warmup = min(3, max(0, len(self.step_times) - 1))
        steady = self.step_times[warmup:] if len(self.step_times) > warmup else self.step_times
        steady_sec = float(statistics.mean(steady)) if steady else 0.0
        steady_std = float(statistics.stdev(steady)) if len(steady) > 1 else 0.0

        actual_tok_per_step = eff_samples_per_step * mean_tps
        nominal_tok_per_step = eff_samples_per_step * max_len

        payload = {
            "world_size": world_size,
            "dp_size": dp_size,
            "sp_size": sp_size,
            "per_device_train_batch_size": mbs,
            "gradient_accumulation_steps": ga,
            "effective_samples_per_step": eff_samples_per_step,
            "max_length": max_len,
            "mean_tokens_per_sample": round(mean_tps, 2),
            "actual_tokens_per_step": round(actual_tok_per_step, 1),
            "nominal_tokens_per_step": nominal_tok_per_step,
            "num_steps": len(self.step_times),
            "warmup_steps": warmup,
            "steady_steps": len(steady),
            "steady_sec_per_step": round(steady_sec, 4),
            "steady_std_sec": round(steady_std, 4),
            "actual_tokens_per_sec": round(actual_tok_per_step / steady_sec, 1) if steady_sec > 0 else 0.0,
            "nominal_tokens_per_sec": round(nominal_tok_per_step / steady_sec, 1) if steady_sec > 0 else 0.0,
            "peak_mem_alloc_gib": round(peak_alloc, 2),
            "peak_mem_reserved_gib": round(peak_res, 2),
            "total_train_wall_sec": round(total_wall, 2),
            "last_loss": self.last_loss,
            "last_aux_loss": self.last_aux_loss,
        }
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


callbacks_map["ep1_step_timer"] = Ep1StepTimerCallback
