# 训练可视化脚本使用说明

## 环境依赖

容器环境已预装 `matplotlib`，可直接在克隆后的 `ep1/ascend/MindSpeed-LLM` 目录下运行。

## 1. plot_training_curves.py

位置：`scripts/plot_training_curves.py`

功能：
- 解析一个或多个 MindSpeed-LLM 训练日志，自动提取 `seq_length`、`global batch size`、train/val loss。
- 将横轴换算为已消耗的 token 数（`consumed samples * seq_length`）。
- 绘制原始与平滑后的 train loss 以及虚线标记的 val loss，便于同图对比多次实验（如不同学习率的收敛曲线）。

常用参数：
- `--output`：输出图像路径，默认 `outputs/training_curves.png`。
- `--smooth-window`：train loss 平滑窗口大小，默认 `50`。
- `--title`：图标题。
- `--seq-length`：若日志缺少 `seq_length`，可手动指定。

示例：

```bash
python scripts/plot_training_curves.py \
  logs/exp1.log \
  logs/exp2.log \
  --output outputs/training_curves.png \
  --smooth-window 50 \
  --title "Learning Rate Comparison"
```

## 2. plot_exp_loss_after_tokens.py

位置：`scripts/plot_exp_loss_after_tokens.py`

功能：
- 仅保留达到指定 token 阈值之后的数据点，并将 loss 转换为 `exp(loss)`（困惑度）绘图，用于对比训练中后期的收敛差异。

常用参数：
- `--token-threshold`：起始 token 数阈值，默认 `5e9`（5B）。
- 其余参数与 `plot_training_curves.py` 一致。

示例：

```bash
python scripts/plot_exp_loss_after_tokens.py \
  logs/exp1.log \
  logs/exp2.log \
  --token-threshold 5e9 \
  --smooth-window 50 \
  --output outputs/exp_loss_after_5B.png
```
