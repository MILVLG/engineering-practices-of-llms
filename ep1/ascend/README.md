# 实验一：小型 LLM 预训练与评估（华为昇腾版）

## 实验目标与项目介绍

本实验旨在帮助学生掌握大语言模型（LLM）预训练的基本技术和完整流程。通过本实验，学生将学习基于 Megatron-LM / MindSpeed-LLM 框架与生态的一系列大模型训练技术，掌握相关技能，包括预训练数据集 tokenize 与 mmap 预处理、模型预训练任务执行、训练吞吐效能分析，以及预训练后的模型评估。

本项目的实验代码基于 [MindSpeed-LLM 1.0.RC3](https://gitee.com/ascend/MindSpeed-LLM) 改造而成，针对本年度 4 卡昇腾 910B 实验环境优化了模型规模、并行配置与实验脚本（主要位于 `MindSpeed-LLM/scripts/`）。

**分组实验安排：每组分配 4 张昇腾 910B 加速卡。建议组内分工协作，一部分同学负责数据预处理（tokenize）与主模型预训练，另一部分同学负责效率消融实验与日志分析（注意同一时刻不要同时跑多个训练进程争抢显存和算力）。**

## 实验依赖与环境配置

### 1. 软硬件基础环境

本实验已通过 Docker 镜像预装完整依赖（镜像内置 CANN 8.0.RC3 与全部 Python 包，启动时挂载宿主机昇腾驱动与 4 张 NPU 设备）：

| 加速卡型号 | 容器内 CANN 版本 | Python 版本 | 主要 Python 包依赖 |
|------------|------------------|-------------|--------------------|
| 4 × 昇腾 910B | CANN 8.0.RC3（Toolkit + Kernels-910B + NNAL） | Python 3.10 | torch 2.5.1，torch-npu 2.5.1.post1，MindSpeed (4ea42a23)，apex，transformers 4.43.2 等 |

助教已在服务器上为大家启动好开箱即用的 4 卡容器 `ep1_lab`，无需手动安装依赖。若需了解手动环境配置细节，可参考 [docs/environment.md](./docs/environment.md)。

### 2. 文件资源

本实验所需的文件资源位于容器内的 `/data/ep1/` 目录（与宿主机 `/data/ep1/` 共享挂载）：

- `/data/ep1/MindSpeed-LLM/`：实验项目代码，与本仓库中的 `ep1/ascend/MindSpeed-LLM` 一致，后续操作均以该目录作为工作根目录。
- `/data/ep1/datasets/pretrain_mixed_20GB/`：助教已提前混合准备好的预训练原始语料（由 ClimbMix 约 75% 与完整 MiniMind `pretrain_t2t` 约 25% 混合而成，约 20 GB Snappy Parquet，含 `train/`、`val/` 及 `smoke_test/` 子目录，文本字段为 `text`）。学生直接从 **tokenize 预处理** 开始，无需自行采样。
- `/data/ep1/datasets/pretrain_preprocessed/`：tokenize 后生成的 mmap 格式数据集默认输出路径。
- `/data/ep1/datasets/eval/mmlu_subset` 与 `/data/ep1/datasets/eval/cmmlu_subset`：MMLU / CMMLU 评估数据集子集。

## 基础操作指南

### 1. 进入容器

登录服务器后，执行以下命令进入容器（容器内默认已加载 Python 3.10 虚拟环境及 CANN 8.0.RC3 环境变量，且工作目录默认为 `/data/ep1/MindSpeed-LLM`）：

```bash
docker exec -it ep1_lab /bin/bash
```

进入容器后，可执行 `npu-smi info` 确认当前可见的 4 张 NPU 状态正常，并确认当前目录为：

```bash
cd /data/ep1/MindSpeed-LLM
```

退出容器命令行窗口时，若要保持长时间训练任务不因 SSH 断连而中断，请务必在容器内配合 `screen`（或 `tmux`）工具运行训练任务。

### 2. screen 工具的使用

```bash
screen -S ep1_train        # 创建新的 screen 会话
# 在会话中按 Ctrl+A 再按 D 可分离会话，进程继续在后台运行
screen -rD ep1_train       # 重新连接之前的会话
screen -ls                 # 查看当前所有 screen 会话
```

## 实验设计与指导

*注：下述命令均在容器 `ep1_lab` 的 `/data/ep1/MindSpeed-LLM/` 目录下执行。*

### 1. 实验设定与流程

针对 4 卡昇腾 910B 环境，小型 LLM 从头预训练任务的参考设定如下：

- **模型设定**：采用类似 LLaMA2 的架构，默认约 250M 参数（`zen-250m`），具体参数配置见 `scripts/pretrain_model.sh`（各项维度均支持被 1/2/4 整除，便于 4 卡并行策略消融实验）。
- **Tokenizer**：使用 `assets/zen_tokenizer`（词表大小 65,536）。
- **预训练数据集**：使用助教准备好的混合语料 `/data/ep1/datasets/pretrain_mixed_20GB`（ClimbMix 75% + MiniMind `pretrain_t2t` 全量 25%，约 20 GB），学生使用 `scripts/preprocess_pt_data.sh` 完成 tokenize 与 mmap 转换。
- **评估数据集**：使用 `/data/ep1/datasets/eval/mmlu_subset`（及可选 `cmmlu_subset`）进行基线评估。
- **研究性任务**：针对预训练过程中的 *训练吞吐效率（必选）* 和 *模型性能（可选，加分项）* 进行消融实验与分析，详见 [消融实验](#5-消融实验)。效率消融实验可先对 `smoke_test` 数据集进行预处理并快速运行。

### 2. 数据预处理（Tokenize）

本实验已省去原始语料采样步骤，直接对助教准备好的混合数据集进行 tokenize 并转换为 MindSpeed-LLM / Megatron 所需的 mmap（`.bin` + `.idx`）格式：

```bash
bash scripts/preprocess_pt_data.sh
```

脚本主要可通过环境变量覆盖的参数如下：
- `DATA_ROOT`：输入混合 Parquet 数据目录（默认 `/data/ep1/datasets/pretrain_mixed_20GB`）
- `TOKENIZER_DIR`：tokenizer 目录（默认 `assets/zen_tokenizer`）
- `OUTPUT_ROOT`：输出 mmap 目录（默认 `/data/ep1/datasets/pretrain_preprocessed`）
- `JSON_KEYS`：提取文本的列名（默认 `text`）
- `WORKERS`：并行分词进程数（默认 `32`）

预处理完成后，将在 `$OUTPUT_ROOT/{train,val}/` 下生成 `mmap_data_text_document.bin` 与 `mmap_data_text_document.idx`。

若需快速准备冒烟/效率消融用的小数据集，可执行：

```bash
DATA_ROOT=/data/ep1/datasets/pretrain_mixed_20GB/smoke_test \
OUTPUT_ROOT=/data/ep1/datasets/smoke_test_preprocessed \
TRAIN_SUBS=1 VAL_SUBS=1 \
bash scripts/preprocess_pt_data.sh
```

### 3. 模型预训练

完成数据预处理后，使用 `scripts/pretrain_model.sh` 启动 4 卡预训练任务：

```bash
bash scripts/pretrain_model.sh
```

#### 3.1 默认模型架构配置（`zen-250m`，约 252M 参数）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `NUM_LAYERS` | 16 | Transformer 层数（可被 PP=1/2/4 整除） |
| `HIDDEN_SIZE` | 768 | 隐藏层维度 |
| `NUM_ATTN_HEADS` | 12 | 注意力头数（`head_dim=64`，可被 TP=1/2/4 整除） |
| `FFN_HIDDEN_SIZE` | 3072 | SwiGLU FFN 隐藏层维度 |
| `BATCH_LENGTH` | 4096 | 序列长度 |
| `position-embedding-type` | rope | 旋转位置编码 |
| `normalization` | RMSNorm | 归一化方式 |

#### 3.2 默认训练配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TRAIN_ITERS` | 20000 | 训练步数（约 5.24B tokens） |
| `TOKENS_PER_STEP` | 262144 | 每步训练 token 数（`GBS = 64`） |
| `BATCH_SIZE_PER_DEVICE` | 4 | 单卡 micro-batch size |
| `LR` | 3e-4 | 初始学习率（cosine 衰减，warmup 1%） |

#### 3.3 4 卡并行设置

默认使用 4 卡纯数据并行（`GPUS_PER_NODE=4`, `TP=1`, `PP=1`, `CP=1`, `DP=4`）。所有并行参数均支持通过环境变量快速覆盖以开展消融实验，例如：

```bash
# 示例：4 卡下测试 TP=2, DP=2 吞吐效率（使用 smoke_test 数据集跑 50 步）
DATA_PATH=/data/ep1/datasets/smoke_test_preprocessed/train/mmap_data_text_document \
VAL_DATA_PATH=/data/ep1/datasets/smoke_test_preprocessed/val/mmap_data_text_document \
TP=2 PP=1 CP=1 TRAIN_ITERS=50 RUN_TAG=ablation_tp2 \
bash scripts/pretrain_model.sh
```

#### 3.4 输出与日志

- **检查点目录**：`outputs/zen_250m_20k/`（可通过 `CKPT_SAVE_DIR` 或 `RUN_TAG` 自定义）
- **日志文件**：`logs/zen_250m_20k_<timestamp>.log`

训练过程中默认每 1000 步执行一次验证，每 5000 步保存一次检查点。

#### 3.5 断点续训

若训练中断或需从指定检查点继续训练，使用 `scripts/pretrain_model_resume.sh`：

```bash
CKPT_DIR=outputs/zen_250m_20k CKPT_LOAD_ITER=10000 bash scripts/pretrain_model_resume.sh
```

### 4. 模型评估

使用 `scripts/run_eval.sh` 在 MMLU（或 CMMLU）子集上评估预训练检查点：

```bash
bash scripts/run_eval.sh outputs/zen_250m_20k
```

如需评估 CMMLU 子集，可通过环境变量指定：

```bash
TASK_TYPE=cmmlu TASK_FOLDER=cmmlu_subset EVAL_LANG=zh \
bash scripts/run_eval.sh outputs/zen_250m_20k
```

评估日志默认保存在 `logs/eval_<timestamp>/<task_folder>.log` 中。

### 5. 消融实验

#### 5.1 训练吞吐效率消融实验（必选）

选择一个或多个因子在 4 卡环境下进行对比调研：

1. **Batch Size 配置**：调整 `BATCH_SIZE_PER_DEVICE` 或 `TOKENS_PER_STEP`
2. **并行策略**：调整 `TP`、`PP`、`CP`（需满足 `TP * PP * CP` 整除 `4`）

吞吐效率计算方式：`TOKENS_PER_STEP / sec_per_step`，其中 `sec_per_step` 为训练日志中 `elapsed time per iteration (ms)` 换算为秒后的值。

#### 5.2 模型性能消融实验（选做，加分项）

可选因子：学习率（`LR`）、训练步数（`TRAIN_ITERS`）、模型架构（`NUM_LAYERS` / `HIDDEN_SIZE` 等）、序列长度（`BATCH_LENGTH`）等。以最终验证集 `val loss` 为主要指标，以 MMLU/CMMLU 准确率为辅助指标。

### 6. 结果可视化

项目提供了两个训练曲线可视化脚本（详见 [MindSpeed-LLM/docs/visualize_tool.md](./MindSpeed-LLM/docs/visualize_tool.md)）：

```bash
# 绘制训练与验证 loss 曲线
python scripts/plot_training_curves.py logs/exp1.log logs/exp2.log \
    --output outputs/comparison.png \
    --smooth-window 50 \
    --title "Experiment Comparison"

# 绘制后期 exp(loss) 曲线
python scripts/plot_exp_loss_after_tokens.py logs/exp1.log logs/exp2.log \
    --output outputs/exp_loss_comparison.png \
    --token-threshold 1e9 \
    --smooth-window 50
```

## 实践作业提交内容

- 预训练 log 文件和评估 log 文件
- 实验报告（包括实验过程记录、预训练与评估结果分析、吞吐效率及可选性能消融实验分析等）
