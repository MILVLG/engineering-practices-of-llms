#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parallel pre-tokenizer & offline Best-Fit packer into compact `uint16` mmap format.

Reads mixed Parquet splits (`smoke_test/val`, `smoke_test/train`, `val`, `train`)
with a `text` column, tokenizes with a HuggingFace fast tokenizer (`vocab <= 65535`),
appends EOS when missing, splits documents longer than `max_length`, packs chunks
via Best-Fit Decreasing (BFD) bin-packing, and writes zero-copy mmap binaries:
  - `tokens.bin`          (uint16, flat packed token IDs)
  - `seq_offsets.bin`     (int64, N_seqs + 1)
  - `doc_lens.bin`        (uint16, flat per-document/chunk lengths)
  - `seq_doc_offsets.bin` (int64, N_seqs + 1)
  - `ep1_packed_meta.json`
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

_WORKER_TOK = None
_WORKER_EOS_ID = None
_WORKER_MAX_LEN = None


def _init_worker(tokenizer_dir: str, max_length: int) -> None:
    global _WORKER_TOK, _WORKER_EOS_ID, _WORKER_MAX_LEN
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_TOK = AutoTokenizer.from_pretrained(tokenizer_dir)
    if len(_WORKER_TOK) > 65535:
        raise ValueError(f"Tokenizer vocab size {len(_WORKER_TOK)} exceeds uint16 max (65535)")
    _WORKER_EOS_ID = int(_WORKER_TOK.eos_token_id)
    _WORKER_MAX_LEN = int(max_length)


def _pack_window_bfd(
    chunks: List[List[int]],
    max_len: int,
    rng: random.Random,
    flush_all: bool,
) -> Tuple[List[List[List[int]]], List[List[int]]]:
    if not chunks:
        return [], []

    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]), reverse=True)
    bins: List[List[List[int]]] = []
    bin_rems: List[int] = []
    rem_index: List[Tuple[int, int]] = []

    for idx in order:
        ch = chunks[idx]
        clen = len(ch)
        if clen == max_len:
            bins.append([ch])
            bin_rems.append(0)
            continue

        pos = bisect.bisect_left(rem_index, (clen, -1))
        if pos < len(rem_index):
            old_rem, b_id = rem_index.pop(pos)
            bins[b_id].append(ch)
            new_rem = old_rem - clen
            bin_rems[b_id] = new_rem
            if new_rem > 0:
                bisect.insort(rem_index, (new_rem, b_id))
        else:
            b_id = len(bins)
            bins.append([ch])
            new_rem = max_len - clen
            bin_rems.append(new_rem)
            if new_rem > 0:
                bisect.insort(rem_index, (new_rem, b_id))

    if flush_all:
        rng.shuffle(bins)
        return bins, []

    done_bins: List[List[List[int]]] = []
    leftover: List[List[int]] = []
    full_thresh = max(1, int(max_len * 0.02))
    for b, rem in zip(bins, bin_rems):
        if rem <= full_thresh:
            done_bins.append(b)
        else:
            leftover.extend(b)
    rng.shuffle(done_bins)
    return done_bins, leftover


def _flush_bins_to_files(
    bins: List[List[List[int]]],
    f_tok,
    f_seq_len,
    f_doc_len,
    f_seq_dcount,
) -> Tuple[int, int, int]:
    if not bins:
        return 0, 0, 0
    tok_parts = []
    seq_lens = np.empty(len(bins), dtype=np.uint16)
    seq_dcounts = np.empty(len(bins), dtype=np.uint16)
    doc_lens_list: List[int] = []

    total_toks = 0
    for i, b in enumerate(bins):
        slen = 0
        for ch in b:
            clen = len(ch)
            tok_parts.append(np.asarray(ch, dtype=np.uint16))
            doc_lens_list.append(clen)
            slen += clen
        seq_lens[i] = slen
        seq_dcounts[i] = len(b)
        total_toks += slen

    np.concatenate(tok_parts).tofile(f_tok)
    seq_lens.tofile(f_seq_len)
    np.asarray(doc_lens_list, dtype=np.uint16).tofile(f_doc_len)
    seq_dcounts.tofile(f_seq_dcount)
    return len(bins), total_toks, len(doc_lens_list)


def _process_one_parquet(task: Tuple[int, str, str, int, int, int]) -> Dict:
    shard_idx, src_parquet, tmp_prefix, batch_size, pack_window, seed = task
    tok = _WORKER_TOK
    eos_id = _WORKER_EOS_ID
    max_len = _WORKER_MAX_LEN
    rng = random.Random(seed + shard_idx * 10007)

    pf = pq.ParquetFile(src_parquet)
    has_source = "source" in pf.schema_arrow.names
    cols = ["text", "source"] if has_source else ["text"]

    raw_docs = 0
    total_chunks = 0
    split_docs = 0
    total_tokens = 0
    loss_tokens = 0
    max_doc_len = 0
    chunk_len_hist = np.zeros(max_len + 1, dtype=np.int64)
    source_stats: Dict[str, List[int]] = {}

    p_tok = Path(f"{tmp_prefix}.tokens.bin")
    p_slen = Path(f"{tmp_prefix}.seq_lens.bin")
    p_dlen = Path(f"{tmp_prefix}.doc_lens.bin")
    p_scnt = Path(f"{tmp_prefix}.seq_doc_counts.bin")

    pending_chunks: List[List[int]] = []
    emitted_seqs = 0
    emitted_tokens = 0
    emitted_docs = 0

    with (
        p_tok.open("wb") as f_tok,
        p_slen.open("wb") as f_slen,
        p_dlen.open("wb") as f_dlen,
        p_scnt.open("wb") as f_scnt,
    ):
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            texts = batch.column("text").to_pylist()
            sources = batch.column("source").to_pylist() if has_source else ["unknown"] * len(texts)

            clean_texts = []
            clean_sources = []
            for t, s in zip(texts, sources):
                if isinstance(t, str) and t:
                    clean_texts.append(t)
                    clean_sources.append(s if isinstance(s, str) else "unknown")
            if not clean_texts:
                continue

            encodings = tok(
                clean_texts,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]

            for ids, src in zip(encodings, clean_sources):
                if not ids:
                    continue
                if ids[-1] != eos_id:
                    ids.append(eos_id)

                doc_len = len(ids)
                raw_docs += 1
                if doc_len > max_doc_len:
                    max_doc_len = doc_len
                if doc_len > max_len:
                    split_docs += 1

                ss = source_stats.get(src)
                if ss is None:
                    ss = [0, 0, 0]
                    source_stats[src] = ss
                ss[0] += 1

                for start in range(0, doc_len, max_len):
                    chunk = ids[start : start + max_len]
                    clen = len(chunk)
                    if clen == 0:
                        continue
                    pending_chunks.append(chunk)
                    total_chunks += 1
                    total_tokens += clen
                    loss_tokens += clen - 1
                    chunk_len_hist[clen] += 1
                    ss[1] += 1
                    ss[2] += clen

            if len(pending_chunks) >= pack_window:
                done_bins, pending_chunks = _pack_window_bfd(
                    pending_chunks, max_len=max_len, rng=rng, flush_all=False
                )
                ns, nt, nd = _flush_bins_to_files(done_bins, f_tok, f_slen, f_dlen, f_scnt)
                emitted_seqs += ns
                emitted_tokens += nt
                emitted_docs += nd

        if pending_chunks:
            done_bins, _ = _pack_window_bfd(
                pending_chunks, max_len=max_len, rng=rng, flush_all=True
            )
            ns, nt, nd = _flush_bins_to_files(done_bins, f_tok, f_slen, f_dlen, f_scnt)
            emitted_seqs += ns
            emitted_tokens += nt
            emitted_docs += nd

    assert emitted_tokens == total_tokens, f"Token mismatch {emitted_tokens} != {total_tokens}"
    assert emitted_docs == total_chunks, f"Chunk mismatch {emitted_docs} != {total_chunks}"

    return {
        "shard_idx": shard_idx,
        "tmp_prefix": tmp_prefix,
        "raw_docs": raw_docs,
        "total_chunks": total_chunks,
        "split_docs": split_docs,
        "total_tokens": total_tokens,
        "loss_tokens": loss_tokens,
        "num_seqs": emitted_seqs,
        "max_doc_len": max_doc_len,
        "source_stats": source_stats,
        "chunk_len_hist": chunk_len_hist.tolist(),
    }


def _percentiles_from_hist(hist: np.ndarray) -> Dict[str, int]:
    total = int(hist.sum())
    if total == 0:
        return {"p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
    cdf = np.cumsum(hist)
    res = {}
    for name, q in [("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99)]:
        res[name] = int(np.searchsorted(cdf, max(1, int(np.ceil(total * q)))))
    nz = np.nonzero(hist)[0]
    res["max"] = int(nz[-1]) if len(nz) else 0
    return res


def _concat_binary_files(src_paths: List[Path], dst_path: Path, buf_bytes: int = 16 * 1024 * 1024) -> int:
    total = 0
    with dst_path.open("wb") as out_f:
        for sp in src_paths:
            with sp.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=buf_bytes)
            total += sp.stat().st_size
    return total


def pack_split(
    split_name: str,
    src_dir: Path,
    dst_dir: Path,
    tokenizer_dir: Path,
    tok_meta: Dict,
    max_length: int,
    workers: int,
    batch_size: int,
    pack_window: int,
    seed: int,
) -> Dict:
    parquet_files = sorted(src_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst_dir / "_tmp_parts"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    n_shards = len(parquet_files)
    tasks = [
        (idx, pf.as_posix(), (tmp_dir / f"part_{idx:05d}").as_posix(), batch_size, pack_window, seed)
        for idx, pf in enumerate(parquet_files)
    ]

    t0 = time.perf_counter()
    actual_workers = min(workers, n_shards)
    print(
        f"[PREPROCESS] {split_name}: {n_shards} parquet shard(s) "
        f"with {actual_workers} worker(s) -> {dst_dir}",
        flush=True,
    )

    results: List[Dict] = []
    with ProcessPoolExecutor(
        max_workers=actual_workers,
        initializer=_init_worker,
        initargs=(tokenizer_dir.as_posix(), max_length),
    ) as ex:
        for done_i, res in enumerate(ex.map(_process_one_parquet, tasks), 1):
            results.append(res)
            if done_i == n_shards or done_i % max(1, n_shards // 10) == 0:
                elapsed = time.perf_counter() - t0
                tok_so_far = sum(r["total_tokens"] for r in results)
                seq_so_far = sum(r["num_seqs"] for r in results)
                print(
                    f"  [{split_name}] {done_i}/{n_shards} shards | "
                    f"tokens={tok_so_far:,} ({tok_so_far/1e9:.3f}B) | seqs={seq_so_far:,} | "
                    f"avg_len={tok_so_far/max(seq_so_far,1):.1f} | "
                    f"{tok_so_far/max(elapsed,1e-6)/1e6:.2f}M tok/s | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    t_tok = time.perf_counter() - t0
    t_merge0 = time.perf_counter()
    results.sort(key=lambda r: r["shard_idx"])

    tok_parts = [Path(f"{r['tmp_prefix']}.tokens.bin") for r in results]
    dlen_parts = [Path(f"{r['tmp_prefix']}.doc_lens.bin") for r in results]
    slen_parts = [Path(f"{r['tmp_prefix']}.seq_lens.bin") for r in results]
    scnt_parts = [Path(f"{r['tmp_prefix']}.seq_doc_counts.bin") for r in results]

    tok_bytes = _concat_binary_files(tok_parts, dst_dir / "tokens.bin")
    dlen_bytes = _concat_binary_files(dlen_parts, dst_dir / "doc_lens.bin")

    all_slens = np.concatenate([np.fromfile(p, dtype=np.uint16) for p in slen_parts])
    all_scnts = np.concatenate([np.fromfile(p, dtype=np.uint16) for p in scnt_parts])

    seq_offsets = np.empty(len(all_slens) + 1, dtype=np.int64)
    seq_offsets[0] = 0
    np.cumsum(all_slens, dtype=np.int64, out=seq_offsets[1:])
    seq_offsets.tofile(dst_dir / "seq_offsets.bin")

    seq_doc_offsets = np.empty(len(all_scnts) + 1, dtype=np.int64)
    seq_doc_offsets[0] = 0
    np.cumsum(all_scnts, dtype=np.int64, out=seq_doc_offsets[1:])
    seq_doc_offsets.tofile(dst_dir / "seq_doc_offsets.bin")

    total_tokens = sum(r["total_tokens"] for r in results)
    total_chunks = sum(r["total_chunks"] for r in results)
    num_seqs = len(all_slens)
    assert tok_bytes == total_tokens * 2
    assert dlen_bytes == total_chunks * 2
    assert int(seq_offsets[-1]) == total_tokens
    assert int(seq_doc_offsets[-1]) == total_chunks
    assert int(all_slens.min()) >= 1 and int(all_slens.max()) <= max_length

    dlens_mm = np.memmap(dst_dir / "doc_lens.bin", dtype=np.uint16, mode="r")
    check_rng = random.Random(seed)
    for idx in check_rng.sample(range(num_seqs), min(200, num_seqs)):
        s_len = int(seq_offsets[idx + 1] - seq_offsets[idx])
        d_sum = int(dlens_mm[int(seq_doc_offsets[idx]) : int(seq_doc_offsets[idx + 1])].sum())
        assert s_len == d_sum
    del dlens_mm

    shutil.rmtree(tmp_dir)
    t_merge = time.perf_counter() - t_merge0
    total_elapsed = time.perf_counter() - t0

    raw_docs = sum(r["raw_docs"] for r in results)
    split_docs = sum(r["split_docs"] for r in results)
    loss_tokens = sum(r["loss_tokens"] for r in results)
    max_doc_len = max((r["max_doc_len"] for r in results), default=0)
    hist = np.zeros(max_length + 1, dtype=np.int64)
    merged_sources: Dict[str, List[int]] = {}
    for r in results:
        hist += np.asarray(r["chunk_len_hist"], dtype=np.int64)
        for src, vals in r["source_stats"].items():
            cur = merged_sources.setdefault(src, [0, 0, 0])
            cur[0] += vals[0]
            cur[1] += vals[1]
            cur[2] += vals[2]

    src_breakdown = {}
    for src, (d_cnt, c_cnt, t_cnt) in sorted(merged_sources.items()):
        src_breakdown[src] = {
            "raw_docs": d_cnt,
            "chunks": c_cnt,
            "tokens": t_cnt,
            "token_ratio": round(t_cnt / max(total_tokens, 1), 4),
            "avg_tokens_per_doc": round(t_cnt / max(d_cnt, 1), 2),
        }

    disk_bytes = sum(
        (dst_dir / fn).stat().st_size
        for fn in ("tokens.bin", "seq_offsets.bin", "doc_lens.bin", "seq_doc_offsets.bin")
    )
    avg_seq_len = total_tokens / max(num_seqs, 1)

    split_meta = {
        "format": "ep1_packed_uint16_v1",
        "split": split_name,
        "src_dir": src_dir.as_posix(),
        "dst_dir": dst_dir.as_posix(),
        **tok_meta,
        "max_length": max_length,
        "truncation_strategy": "split",
        "packing_strategy": "bfd_window",
        "dtype": "uint16",
        "num_source_shards": n_shards,
        "num_seqs": num_seqs,
        "raw_docs": raw_docs,
        "num_chunks": total_chunks,
        "split_docs_over_max_len": split_docs,
        "total_tokens": total_tokens,
        "loss_tokens": loss_tokens,
        "avg_tokens_per_doc": round(total_tokens / max(raw_docs, 1), 2),
        "avg_tokens_per_chunk": round(total_tokens / max(total_chunks, 1), 2),
        "avg_tokens_per_seq": round(avg_seq_len, 2),
        "packing_efficiency": round(avg_seq_len / max_length, 5),
        "min_seq_len": int(all_slens.min()),
        "max_seq_len": int(all_slens.max()),
        "max_raw_doc_tokens": max_doc_len,
        "chunk_length_percentiles": _percentiles_from_hist(hist),
        "by_source": src_breakdown,
        "disk_bytes": disk_bytes,
        "disk_gib": round(disk_bytes / (1024**3), 3),
        "tokenize_sec": round(t_tok, 2),
        "merge_sec": round(t_merge, 2),
        "elapsed_sec": round(total_elapsed, 2),
    }
    (dst_dir / "ep1_packed_meta.json").write_text(
        json.dumps(split_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE] {split_name}: seqs={num_seqs:,} (avg {avg_seq_len:.1f}/{max_length} = {avg_seq_len/max_length*100:.2f}%), "
        f"tokens={total_tokens:,} ({total_tokens/1e9:.4f}B), disk={disk_bytes/(1024**3):.2f} GiB, "
        f"elapsed={total_elapsed:.1f}s",
        flush=True,
    )
    return split_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-tokenize & offline BFD-pack Parquet corpus into uint16 mmap.")
    ap.add_argument("--data-root", type=Path, default=Path("/data/ep1/datasets/pretrain_mixed"))
    ap.add_argument("--tokenizer-dir", type=Path, default=Path("/data/ep1/tokenizers/deepseek-coder-1.3b-base"))
    ap.add_argument("--out-root", type=Path, default=Path("/data/ep1/datasets/pretrain_packed"))
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--pack-window", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits", nargs="+", default=["smoke_test/val", "smoke_test/train", "val", "train"])
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir.as_posix())
    if len(tok) > 65535:
        raise ValueError(f"vocab_size {len(tok)} > 65535 (uint16 limit)")
    tok_meta = {
        "tokenizer_dir": args.tokenizer_dir.as_posix(),
        "vocab_size": len(tok),
        "eos_token": tok.eos_token,
        "eos_token_id": int(tok.eos_token_id),
        "bos_token": tok.bos_token,
        "bos_token_id": int(tok.bos_token_id) if tok.bos_token_id is not None else None,
    }

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "format": "ep1_packed_uint16_v1",
        **tok_meta,
        "max_length": args.max_length,
        "splits": {},
    }
    for sp in args.splits:
        src_dir = args.data_root / sp
        if not src_dir.is_dir():
            print(f"[WARN] Skip missing split: {src_dir}", flush=True)
            continue
        summary["splits"][sp] = pack_split(
            split_name=sp,
            src_dir=src_dir,
            dst_dir=args.out_root / sp,
            tokenizer_dir=args.tokenizer_dir,
            tok_meta=tok_meta,
            max_length=args.max_length,
            workers=args.workers,
            batch_size=args.batch_size,
            pack_window=args.pack_window,
            seed=args.seed,
        )

    meta_path = args.out_root / "META_PACKED.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[ALL DONE] Saved summary to {meta_path}", flush=True)


if __name__ == "__main__":
    main()
