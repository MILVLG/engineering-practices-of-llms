#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot training and validation loss curves from ms-swift `logging.jsonl` files."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


@dataclass
class CurveData:
    label: str
    tokens: List[float]
    train_loss: List[float]
    val_tokens: List[float]
    val_loss: List[float]
    tokens_per_step: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="可视化 ms-swift 训练日志 (logging.jsonl) 中的 train/val loss，并把横轴换算成 token 数"
    )
    parser.add_argument(
        "logs",
        nargs="+",
        help="一个或多个 logging.jsonl 路径（或包含 ckpt/logging.jsonl 的实验输出目录）",
    )
    parser.add_argument(
        "--output",
        default="outputs/training_curves.png",
        help="输出图像路径，默认 outputs/training_curves.png",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=20,
        help="train loss 平滑窗口大小，默认 20",
    )
    parser.add_argument(
        "--title",
        default="Training vs Validation Loss",
        help="图标题，默认 'Training vs Validation Loss'",
    )
    parser.add_argument(
        "--gbs",
        type=int,
        default=None,
        help="全局批大小（序列数），若不指定则优先从 RUN_CONFIG.json 读取，默认 512",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=None,
        help="序列长度，若不指定则优先从 RUN_CONFIG.json 读取，默认 4096",
    )
    parser.add_argument(
        "--aux-loss-coef",
        type=float,
        default=None,
        help="辅助损失系数（用于还原纯 NTP loss），默认自动读取 RUN_CONFIG.json 或 0.01",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="保存图像的 DPI，默认 200",
    )
    return parser.parse_args()


def moving_average(values: Iterable[float], window: int) -> List[float]:
    vals = list(values)
    if window <= 1 or not vals:
        return vals
    window = min(window, len(vals))
    prefix = [0.0]
    for v in vals:
        prefix.append(prefix[-1] + v)
    out: List[float] = []
    for idx in range(len(vals)):
        start = max(0, idx - window + 1)
        out.append((prefix[idx + 1] - prefix[start]) / (idx - start + 1))
    return out


def resolve_log_path(raw: str) -> Tuple[Path, str, dict]:
    p = Path(raw)
    if p.is_dir():
        for cand in (p / "ckpt" / "logging.jsonl", p / "logging.jsonl"):
            if cand.is_file():
                label = p.name
                cfg_p = p / "RUN_CONFIG.json"
                cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
                return cand, label, cfg
        raise FileNotFoundError(f"在目录 {p} 中未找到 logging.jsonl")
    if not p.is_file():
        raise FileNotFoundError(f"日志文件不存在: {p}")
    # Infer label and sibling RUN_CONFIG.json
    cfg = {}
    label = p.stem
    for ancestor in (p.parent, p.parent.parent):
        cfg_p = ancestor / "RUN_CONFIG.json"
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            label = cfg.get("run_tag") or ancestor.name
            break
    if label == "logging":
        label = p.parent.parent.name if p.parent.name == "ckpt" else p.parent.name
    return p, label, cfg


def _parse_step(rec: dict) -> Optional[int]:
    gs = rec.get("global_step/max_steps")
    if isinstance(gs, str) and "/" in gs:
        try:
            return int(gs.split("/", 1)[0])
        except ValueError:
            pass
    for key in ("global_step", "step"):
        if key in rec:
            try:
                return int(rec[key])
            except (TypeError, ValueError):
                pass
    return None


def parse_log(
    raw_path: str,
    gbs_override: Optional[int],
    seq_len_override: Optional[int],
    aux_coef_override: Optional[float],
) -> CurveData:
    log_path, label, cfg = resolve_log_path(raw_path)
    gbs = gbs_override if gbs_override is not None else int(cfg.get("gbs", 512))
    seq_len = seq_len_override if seq_len_override is not None else int(cfg.get("max_length", 4096))
    aux_coef = (
        aux_coef_override
        if aux_coef_override is not None
        else float(cfg.get("router_aux_loss_coef", 0.01))
    )
    tokens_per_step = float(gbs * seq_len)

    tokens: List[float] = []
    train_loss: List[float] = []
    val_tokens: List[float] = []
    val_loss: List[float] = []

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = _parse_step(rec)
            if step is None or step <= 0:
                continue
            tok_x = step * tokens_per_step
            if "eval_loss" in rec:
                v = float(rec["eval_loss"])
                if "eval_aux_loss" in rec and rec["eval_aux_loss"] is not None:
                    v = v - aux_coef * float(rec["eval_aux_loss"])
                val_tokens.append(tok_x)
                val_loss.append(v)
            elif "loss" in rec:
                v = float(rec["loss"])
                if "aux_loss" in rec and rec["aux_loss"] is not None:
                    v = v - aux_coef * float(rec["aux_loss"])
                tokens.append(tok_x)
                train_loss.append(v)

    if not tokens and not val_tokens:
        raise ValueError(f"未能从 {log_path} 中解析出任何 loss 数据点")
    return CurveData(
        label=label,
        tokens=tokens,
        train_loss=train_loss,
        val_tokens=val_tokens,
        val_loss=val_loss,
        tokens_per_step=tokens_per_step,
    )


def format_tokens(value: float, _pos: int) -> str:
    if value >= 1e9:
        return f"{value / 1e9:.2f}B"
    if value >= 1e6:
        return f"{value / 1e6:.1f}M"
    if value >= 1e3:
        return f"{value / 1e3:.0f}K"
    return f"{value:.0f}"


def main() -> None:
    args = parse_args()
    curves = [parse_log(p, args.gbs, args.seq_length, args.aux_loss_coef) for p in args.logs]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])

    for curve in curves:
        color = next(colors)
        if curve.tokens:
            smoothed = moving_average(curve.train_loss, args.smooth_window)
            ax.plot(curve.tokens, curve.train_loss, color=color, alpha=0.25, linewidth=0.9)
            ax.plot(
                curve.tokens,
                smoothed,
                color=color,
                linewidth=2.0,
                label=f"{curve.label} (train)",
            )
        if curve.val_tokens:
            ax.plot(
                curve.val_tokens,
                curve.val_loss,
                color=color,
                linestyle="--",
                marker="o",
                markersize=4,
                linewidth=1.6,
                label=f"{curve.label} (val)",
            )

    ax.set_xlabel("Consumed Tokens")
    ax.set_ylabel("Loss (NTP Cross-Entropy)")
    ax.set_title(args.title)
    ax.xaxis.set_major_formatter(FuncFormatter(format_tokens))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=args.dpi)
    print(f"[PLOT OK] 已保存训练曲线到 {out_path}")


if __name__ == "__main__":
    main()
