#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parallel Parquet -> Megatron MMapIndexedDataset (`uint16`) pre-tokenizer.

Reads mixed Parquet shards with a `text` column, tokenizes using a HuggingFace
fast tokenizer, appends `eos_token_id` when missing, writes native Megatron
`MMIDIDX` `.bin`/`.idx` files, and optionally verifies the output with
`megatron.core.datasets.indexed_dataset.IndexedDataset`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

_INDEX_HEADER = b"MMIDIDX\x00\x00"
_DTYPE_CODE = {
    "uint16": (np.uint16, 8),
    "int32": (np.int32, 4),
}

_WORKER_TOK = None
_WORKER_EOS_ID = None
_WORKER_DTYPE = None
_WORKER_ADD_SPECIAL = False


def _init_worker(tokenizer_dir: str, dtype_name: str, add_special_tokens: bool) -> None:
    global _WORKER_TOK, _WORKER_EOS_ID, _WORKER_DTYPE, _WORKER_ADD_SPECIAL
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_TOK = AutoTokenizer.from_pretrained(tokenizer_dir)
    _WORKER_EOS_ID = int(_WORKER_TOK.eos_token_id)
    _WORKER_DTYPE = _DTYPE_CODE[dtype_name][0]
    _WORKER_ADD_SPECIAL = bool(add_special_tokens)
    if _WORKER_DTYPE == np.uint16 and len(_WORKER_TOK) > 65535:
        raise ValueError(f"Tokenizer vocab size {len(_WORKER_TOK)} exceeds uint16 max (65535)")


def _process_shard(task: Tuple[int, str, str, int]) -> Dict:
    shard_idx, parquet_path, tmp_prefix, batch_size = task
    tok = _WORKER_TOK
    eos_id = _WORKER_EOS_ID
    np_dtype = _WORKER_DTYPE
    add_special = _WORKER_ADD_SPECIAL

    t0 = time.perf_counter()
    pf = pq.ParquetFile(parquet_path)
    has_source = "source" in pf.schema_arrow.names
    cols = ["text", "source"] if has_source else ["text"]

    bin_part = Path(f"{tmp_prefix}.bin")
    lens_part = Path(f"{tmp_prefix}.lens.npy")

    lens_chunks: List[np.ndarray] = []
    n_docs = 0
    n_tokens = 0
    max_len = 0
    source_stats: Dict[str, List[int]] = {}

    with bin_part.open("wb") as fb:
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            texts = batch.column("text").to_pylist()
            sources = batch.column("source").to_pylist() if has_source else ["unknown"] * len(texts)

            clean_texts: List[str] = []
            clean_sources: List[str] = []
            for t, s in zip(texts, sources):
                if isinstance(t, str) and t:
                    clean_texts.append(t)
                    clean_sources.append(s if isinstance(s, str) else "unknown")
            if not clean_texts:
                continue

            encodings = [
                enc.ids
                for enc in tok._tokenizer.encode_batch(
                    clean_texts, add_special_tokens=add_special
                )
            ]

            flat_ids: List[int] = []
            batch_lens: List[int] = []
            for ids, src in zip(encodings, clean_sources):
                if not ids:
                    continue
                if ids[-1] != eos_id:
                    ids.append(eos_id)
                doc_len = len(ids)
                flat_ids.extend(ids)
                batch_lens.append(doc_len)
                if doc_len > max_len:
                    max_len = doc_len
                ss = source_stats.get(src)
                if ss is None:
                    ss = [0, 0]
                    source_stats[src] = ss
                ss[0] += 1
                ss[1] += doc_len

            if flat_ids:
                arr = np.asarray(flat_ids, dtype=np_dtype)
                fb.write(arr.tobytes(order="C"))
                lens_chunks.append(np.asarray(batch_lens, dtype=np.int32))
                n_docs += len(batch_lens)
                n_tokens += len(flat_ids)

    all_lens = np.concatenate(lens_chunks) if lens_chunks else np.empty(0, dtype=np.int32)
    np.save(lens_part, all_lens)

    return {
        "shard_idx": shard_idx,
        "parquet": os.path.basename(parquet_path),
        "bin_part": bin_part.as_posix(),
        "lens_part": lens_part.as_posix(),
        "docs": n_docs,
        "tokens": n_tokens,
        "max_len": max_len,
        "source_stats": source_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parquet -> Megatron MMapIndexedDataset builder")
    parser.add_argument("--input-dir", required=True, help="Directory containing *.parquet shards")
    parser.add_argument("--output-prefix", required=True, help="Output prefix (writes <prefix>.bin and <prefix>.idx)")
    parser.add_argument("--tokenizer-dir", required=True, help="HuggingFace tokenizer directory")
    parser.add_argument("--workers", type=int, default=32, help="Parallel worker processes")
    parser.add_argument("--batch-size", type=int, default=4096, help="Parquet rows per tokenize batch")
    parser.add_argument("--dtype", choices=["uint16", "int32"], default="uint16", help="Bin token dtype")
    parser.add_argument("--add-special-tokens", action="store_true", help="Prepend special tokens if configured")
    parser.add_argument("--verify-megatron", action="store_true", help="Verify with megatron IndexedDataset after build")
    args = parser.parse_args()

    t_start = time.perf_counter()
    in_dir = Path(args.input_dir)
    parquets = sorted(in_dir.glob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No *.parquet files found in {in_dir}")

    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_prefix.parent / f".tmp_tok_{out_prefix.name}_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    np_dtype, dtype_code = _DTYPE_CODE[args.dtype]
    itemsize = int(np_dtype().itemsize)
    n_workers = min(int(args.workers), len(parquets))

    print(
        f"[PREPROCESS] input={in_dir} ({len(parquets)} shards) -> {out_prefix}.{{bin,idx}} "
        f"| dtype={args.dtype} workers={n_workers}",
        flush=True,
    )

    tasks = [
        (i, p.as_posix(), (tmp_dir / f"part_{i:05d}").as_posix(), int(args.batch_size))
        for i, p in enumerate(parquets)
    ]

    results: List[Dict] = [None] * len(tasks)  # type: ignore[list-item]
    done = 0
    total_toks_so_far = 0

    try:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(args.tokenizer_dir, args.dtype, bool(args.add_special_tokens)),
        ) as ex:
            futs = {ex.submit(_process_shard, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                results[res["shard_idx"]] = res
                done += 1
                total_toks_so_far += res["tokens"]
                if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                    el = time.perf_counter() - t_start
                    rate = total_toks_so_far / max(el, 1e-6) / 1e6
                    print(
                        f"  [{done:3d}/{len(tasks)}] {total_toks_so_far/1e9:.4f}B tokens "
                        f"| {rate:.2f}M tok/s | elapsed={el:.1f}s",
                        flush=True,
                    )

        t_merge = time.perf_counter()
        bin_path = Path(f"{out_prefix}.bin")
        idx_path = Path(f"{out_prefix}.idx")

        all_lens_list: List[np.ndarray] = []
        total_docs = 0
        total_tokens = 0
        max_len = 0
        merged_sources: Dict[str, List[int]] = {}

        with bin_path.open("wb") as f_out:
            for res in results:
                with open(res["bin_part"], "rb") as f_in:
                    shutil.copyfileobj(f_in, f_out, length=16 * 1024 * 1024)
                lens_arr = np.load(res["lens_part"])
                all_lens_list.append(lens_arr)
                total_docs += int(res["docs"])
                total_tokens += int(res["tokens"])
                if int(res["max_len"]) > max_len:
                    max_len = int(res["max_len"])
                for k, (dc, tc) in res["source_stats"].items():
                    ms = merged_sources.get(k)
                    if ms is None:
                        ms = [0, 0]
                        merged_sources[k] = ms
                    ms[0] += dc
                    ms[1] += tc

        seq_lengths = np.concatenate(all_lens_list).astype(np.int32, copy=False)
        assert seq_lengths.shape[0] == total_docs
        assert int(seq_lengths.sum(dtype=np.int64)) == total_tokens

        seq_pointers = np.empty(total_docs, dtype=np.int64)
        if total_docs > 0:
            seq_pointers[0] = 0
            if total_docs > 1:
                np.cumsum(seq_lengths[:-1].astype(np.int64) * itemsize, out=seq_pointers[1:])
        doc_indices = np.arange(total_docs + 1, dtype=np.int64)

        with idx_path.open("wb") as fi:
            fi.write(_INDEX_HEADER)
            fi.write(struct.pack("<Q", 1))
            fi.write(struct.pack("<B", dtype_code))
            fi.write(struct.pack("<Q", total_docs))
            fi.write(struct.pack("<Q", total_docs + 1))
            fi.write(seq_lengths.tobytes(order="C"))
            fi.write(seq_pointers.tobytes(order="C"))
            fi.write(doc_indices.tobytes(order="C"))

        actual_bin_bytes = bin_path.stat().st_size
        expected_bin_bytes = total_tokens * itemsize
        assert actual_bin_bytes == expected_bin_bytes, (
            f"Bin size mismatch: {actual_bin_bytes} != {expected_bin_bytes}"
        )

        merge_sec = time.perf_counter() - t_merge
        total_sec = time.perf_counter() - t_start

        meta = {
            "input_dir": in_dir.as_posix(),
            "output_prefix": out_prefix.as_posix(),
            "tokenizer_dir": args.tokenizer_dir,
            "dtype": args.dtype,
            "num_shards": len(parquets),
            "total_docs": total_docs,
            "total_tokens": total_tokens,
            "max_doc_len": max_len,
            "avg_doc_len": round(total_tokens / max(total_docs, 1), 2),
            "bin_bytes": actual_bin_bytes,
            "idx_bytes": idx_path.stat().st_size,
            "sources": {
                k: {
                    "docs": v[0],
                    "tokens": v[1],
                    "token_pct": round(100.0 * v[1] / max(total_tokens, 1), 3),
                }
                for k, v in sorted(merged_sources.items())
            },
            "merge_sec": round(merge_sec, 2),
            "total_sec": round(total_sec, 2),
        }
        meta_path = out_prefix.parent / f"{out_prefix.name}_META.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        print(
            f"[DONE] docs={total_docs:,} | tokens={total_tokens:,} ({total_tokens/1e9:.4f}B) "
            f"| bin={actual_bin_bytes/1024**3:.3f} GiB | idx={idx_path.stat().st_size/1024**2:.1f} MiB "
            f"| total={total_sec:.1f}s (merge={merge_sec:.1f}s)",
            flush=True,
        )

        if args.verify_megatron:
            repo_root = Path(__file__).resolve().parent.parent
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            from megatron.core.datasets.indexed_dataset import IndexedDataset

            ds = IndexedDataset(out_prefix.as_posix(), multimodal=False)
            assert len(ds) == total_docs, f"Megatron len mismatch: {len(ds)} != {total_docs}"
            first_doc = ds[0]
            last_doc = ds[total_docs - 1]
            tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
            eos_id = int(tok.eos_token_id)
            assert int(first_doc[-1]) == eos_id and int(last_doc[-1]) == eos_id
            print(
                f"[VERIFY OK] dtype={ds.index.dtype} docs={len(ds):,} "
                f"| doc[0]={len(first_doc)} tokens | doc[-1]={len(last_doc)} tokens",
                flush=True,
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
