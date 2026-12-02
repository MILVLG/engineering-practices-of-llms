#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot exp(loss) (perplexity) curves after a token threshold from ms-swift `logging.jsonl` files."""

from __future__ import annotations

import argparse
import math
from itertools import cycle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from plot_training_curves import format_tokens, moving_average, parse_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="绘制 ms-swift 日志中指定 token 阈值之后的 exp(loss) 曲线"
    )
    parser.add_argument(
        "logs",
        nargs="+",
        help="一个或多个 logging.jsonl 路径（或实验输出目录）",
    )
    parser.add_argument(
        "--output",
        default="outputs/exp_loss_after_5B.png",
        help="输出图像路径，默认 outputs/exp_loss_after_5B.png",
    )
    parser.add_argument(
        "--token-threshold",
        type=float,
        default=5e9,
        help="起始 token 数阈值，默认 5e9",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=20,
        help="train loss 平滑窗口大小，默认 20",
    )
    parser.add_argument(
        "--title",
        default="exp(loss) after threshold",
        help="图标题，默认 'exp(loss) after threshold'",
    )
    parser.add_argument("--gbs", type=int, default=None, help="全局批大小（序列数）")
    parser.add_argument("--seq-length", type=int, default=None, help="序列长度")
    parser.add_argument("--aux-loss-coef", type=float, default=None, help="辅助损失系数")
    parser.add_argument("--dpi", type=int, default=200, help="保存图像的 DPI，默认 200")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    curves = [parse_log(p, args.gbs, args.seq_length, args.aux_loss_coef) for p in args.logs]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    plotted_any = False

    for curve in curves:
        color = next(colors)
        if curve.tokens:
            smoothed = moving_average(curve.train_loss, args.smooth_window)
            pairs = [
                (t, math.exp(min(raw, 20.0)), math.exp(min(sm, 20.0)))
                for t, raw, sm in zip(curve.tokens, curve.train_loss, smoothed)
                if t >= args.token_threshold
            ]
            if pairs:
                plotted_any = True
                xs = [p[0] for p in pairs]
                ys_raw = [p[1] for p in pairs]
                ys_sm = [p[2] for p in pairs]
                ax.plot(xs, ys_raw, color=color, alpha=0.25, linewidth=0.9)
                ax.plot(xs, ys_sm, color=color, linewidth=2.0, label=f"{curve.label} (train exp(loss))")
        if curve.val_tokens:
            vpairs = [
                (t, math.exp(min(v, 20.0)))
                for t, v in zip(curve.val_tokens, curve.val_loss)
                if t >= args.token_threshold
            ]
            if vpairs:
                plotted_any = True
                ax.plot(
                    [p[0] for p in vpairs],
                    [p[1] for p in vpairs],
                    color=color,
                    linestyle="--",
                    marker="o",
                    markersize=4,
                    linewidth=1.6,
                    label=f"{curve.label} (val exp(loss))",
                )

    if not plotted_any:
        raise SystemExit(
            f"[ERROR] 没有任何数据点达到 --token-threshold {args.token_threshold:g}，请调小该阈值。"
        )

    ax.set_xlabel("Consumed Tokens")
    ax.set_ylabel("exp(Loss) (Perplexity)")
    ax.set_title(args.title)
    ax.xaxis.set_major_formatter(FuncFormatter(format_tokens))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=args.dpi)
    print(f"[PLOT OK] 已保存 exp(loss) 曲线到 {out_path}")


if __name__ == "__main__":
    main()
