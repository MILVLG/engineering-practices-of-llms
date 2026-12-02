# 实验一：小型 LLM 预训练与评估（NVIDIA 版）

## 实验目标与项目介绍

本实验旨在帮助学生掌握大语言模型（LLM）预训练的基本技术和完整流程。通过本实验，学生将基于 `ms-swift` 与 `Transformers` / `FlashAttention-2` / `Liger Kernel` 生态，在 4 卡 NVIDIA GPU 环境下独立完成一个约 357M 参数（激活参数约 110M）的稀疏专家混合（MoE）语言模型的从头预训练，涵盖预分词与离线打包、烟测与学习率探索、30B tokens 正式预训练以及多维度模型评估。

本项目的实验代码位于 `ep1/nvidia/`，基于 [ms-swift](https://github.com/modelscope/ms-swift) 封装了数据加载插件与各环节独立实验脚本（位于 `scripts/`）。

**分组实验安排：每组独占 4 张 NVIDIA GPU。运行正式训练时请先与组内同学确认设备空闲，同一时刻不要同时启动多个占用 GPU 的训练或评估进程。**

## 实验依赖与环境配置

### 1. 软硬件基础环境

每组独占 **4 × NVIDIA RTX 5880 Ada (48 GB)** GPU，助教已预先配置好可直接使用的 Docker 容器环境（内置 CUDA 12.4、Python 3.12、PyTorch 2.6.0、FlashAttention-2、ms-swift 等），无需手动安装依赖。环境配置详情见 [docs/environment.md](./docs/environment.md)。

### 2. 文件资源

本实验所需的大规模数据与分词器已预先放置在容器内的 `/data/ep1/` 目录下（只读共享，无需重复下载），说明如下：

- `/data/ep1/tokenizers/deepseek-coder-1.3b-base/`：本实验统一使用的分词器（基于 `deepseek-coder-1.3b-base`，词表填充对齐至 32,128）。
- `/data/ep1/datasets/pretrain_mixed/`：助教预先准备好的混合预训练原始语料（Parquet 格式，含 `train/`、`val/` 和 `smoke_test/` 子目录，文本字段为 `text`）。学生直接从预分词开始，无需自行下载和采样语料。
- `/data/ep1/datasets/pretrain_packed/`：预分词与离线打包生成的紧凑 `uint16` mmap 数据默认输出路径。
- `/data/ep1/datasets/eval/`：模型评估数据集目录，包含 `ceval/`、`hellaswag/` 和 `arc_easy/` 三个基准。

实验项目代码由同学登录容器后自行克隆至 `/data/ep1/engineering-practices-of-llms/`，后续命令均以其中的 `ep1/nvidia/` 作为工作根目录。

## 基础操作指南

### 1. 登录容器环境与克隆代码

各小组专属的服务器地址、登录密钥与 SSH 连接指南将由助教在课程群内单独下发。按照指南通过 SSH 登录即可直接进入本组的 4 卡容器（默认用户为 `student`，家目录为 `/data/ep1`，Python 虚拟环境及 CUDA 环境变量已自动激活）。

登录后先确认 4 张 GPU 状态正常，并克隆本实验仓库后进入工作根目录：

```bash
nvidia-smi
cd /data/ep1
git clone https://github.com/MILVLG/engineering-practices-of-llms.git
cd /data/ep1/engineering-practices-of-llms/ep1/nvidia
```

### 2. screen 工具的使用

为防止预分词或长时间训练因 SSH 断连而中断，请务必在容器内使用 `screen`（或 `tmux`）创建可分离的后台会话：

```bash
screen -S ep1_train        # 创建新的 screen 会话
# 在会话中先按 Ctrl+A，再按 D 可分离会话，进程继续在后台运行
screen -rD ep1_train       # 重新连接之前的会话
screen -ls                 # 查看当前所有 screen 会话
```

## 实验设计与指导

*注：下述所有命令均以 `/data/ep1/engineering-practices-of-llms/ep1/nvidia/` 作为工作根目录。预分词、烟测、正式训练与模型评估均提供独立脚本，请按流程依次执行；训练曲线可视化脚本可在烟测及训练过程中随时运行。*

### 1. 实验设定

- **模型架构**：20 层 `Qwen2MoE` 风格稀疏专家混合模型，总参数量约 357M，单 token 激活参数量约 110M（详情见 [docs/model_and_training_config.md](./docs/model_and_training_config.md)）。
- **训练规模与批大小**：全局批大小固定为 `GBS = 512`（序列长度 `4096`，每步约 `2.10M` tokens），共训练 `14,308` 步，总计约 **30B tokens**。

> 在默认实验中，**模型架构、训练数据集、全局批大小（`GBS = 512`）与总训练步数（`14,308` 步）必须保持固定**；同学们需要在烟测环节自主探索并确定合适的学习率。若希望探索架构、优化器或损失函数等更广泛的改进，可参与 [第 7 节 加分实验](#7-加分实验选做)。

### 2. 数据预处理（预分词）

运行 `scripts/preprocess_pt_data.sh` 对原始混合语料执行并行分词并按 4096 长度离线打包，默认依次处理 `smoke_test/val`、`smoke_test/train`、`val`、`train` 四个子集并输出至 `/data/ep1/datasets/pretrain_packed/`（如需调整目录或并行进程数，可通过环境变量覆盖脚本顶部的默认变量）：

```bash
bash scripts/preprocess_pt_data.sh
```

如果想先快速生成小数据集跑通环境烟测，也可以先单独预处理 `smoke_test`：

```bash
SPLITS="smoke_test/val smoke_test/train" bash scripts/preprocess_pt_data.sh
```

### 3. 烟测验证与学习率探索

#### 3.1 环境烟测

直接执行 `scripts/smoke_test.sh`，脚本会自动初始化默认模型权重，并使用 `smoke_test` 数据集在 `GBS = 512` 下运行 10 步训练、验证并保存检查点（耗时约 2–4 分钟）：

```bash
bash scripts/smoke_test.sh
```

确认终端日志中 4 张 GPU 正常调用（单卡显存约 15 GiB）、训练 `loss` 稳步下降且无 `NaN` 报错，验证与检查点保存均顺利完成即可。

#### 3.2 学习率探索

在启动正式 30B 训练前，同学们需要在保持架构、数据与 `GBS = 512` 不变的前提下，自行设定不同的 `LR` 开展短步数对照实验，观察 loss 收敛速度与训练稳定性（如 `grad_norm` 波动、是否出现尖峰或发散），以确定正式训练的学习率：

```bash
LR=<你设定的学习率> \
MAX_STEPS=<探索步数> \
WARMUP_STEPS=<预热步数> \
SAVE_STRATEGY=no \
RUN_TAG=lr_exp_<标签> \
bash scripts/smoke_test.sh
```

如需在完整训练集上开展更多步数的对照，可同时覆盖 `DATA_TRAIN`（`/data/ep1/datasets/pretrain_packed/train`）、`DATA_VAL`（`/data/ep1/datasets/pretrain_packed/val#2048`）及 `EVAL_STEPS`；终止学习率会自动按 `0.1 * LR` 缩放，`SAVE_STRATEGY=no` 可关闭检查点落盘以节省磁盘。探索过程中随时可用 [第 6 节 结果可视化](#6-结果可视化) 对比多组学习率曲线。

### 4. 模型预训练

确定学习率后，使用 `scripts/pretrain_model.sh` 启动正式 30B tokens 预训练任务（完整架构与超参数配置见 [docs/model_and_training_config.md](./docs/model_and_training_config.md)）。

#### 4.1 启动训练

在 `screen` 会话中传入选定的学习率启动正式预训练：

```bash
LR=<你选定的学习率> bash scripts/pretrain_model.sh
```

在 4 卡 RTX 5880 Ada 环境下，默认配置稳态约 6.5 秒/步，单卡显存约 15 GiB，完成全部 14,308 步预计耗时约 **26–27 小时**。

#### 4.2 输出与日志

- **检查点与指标日志**：`outputs/moe_350m_30b/ckpt/`（含 `checkpoint-*` 及结构化日志 `ckpt/logging.jsonl`，可通过 `RUN_TAG` 或 `OUTPUT_DIR` 自定义）
- **终端日志**：`logs/moe_350m_30b_<timestamp>.log`

默认每 25 步记录一次训练指标，每 250 步在验证集 2,048 条序列上评估一次，每 1,000 步保存一次检查点。

#### 4.3 断点续训

若训练意外中断，可使用 `scripts/pretrain_model_resume.sh` 自动从最新检查点恢复训练（请保持 `LR`、`MAX_STEPS`、`GBS` 等超参数与原训练一致）：

```bash
# 自动定位 outputs/moe_350m_30b/ckpt 下最新的 checkpoint-* 续训
LR=<原训练学习率> OUTPUT_DIR=outputs/moe_350m_30b bash scripts/pretrain_model_resume.sh

# 也可显式指定要恢复的步数
LR=<原训练学习率> OUTPUT_DIR=outputs/moe_350m_30b CKPT_LOAD_STEP=5000 bash scripts/pretrain_model_resume.sh
```

### 5. 模型评估

#### 5.1 运行评估

训练完成后，使用独立评估脚本 `scripts/run_eval.sh` 计算全量验证集 `val loss` 及三个下游基准（支持传入实验输出目录自动选择最新检查点或指定具体的 `checkpoint-*` 目录，4 卡并行总耗时约 4–5 分钟）：

```bash
bash scripts/run_eval.sh outputs/moe_350m_30b
```

如需快速冒烟检查评估流程，可附加 `EVAL_SMOKE=1`；如需仅执行其中一项，也可附加 `SKIP_BENCHMARKS=1` 或 `SKIP_VAL_LOSS=1`。

#### 5.2 评估输出与参考基线

评估日志、逐题预测与汇总结果 `eval_summary.json` 默认保存在 `logs/eval_<timestamp>/` 目录下（全量 `val loss` 在约 1 亿 tokens 的完整验证集上计算，为不含 MoE 辅助损失的纯下一 token 预测交叉熵）。下表给出默认设定完成 30B tokens 预训练后的参考评测结果，供大家对标验证：

| 评测指标 | 口径说明 | 参考结果 |
|----------|----------|----------|
| 全量验证集 `val loss` ↓ | 纯下一 token 预测交叉熵（`PPL` ↓） | **`2.4564`**（`11.66`） |
| `C-Eval (val)` ↑ | 5-shot `acc`（52 科共 1,346 题） | **`26.30%`**（354 / 1,346） |
| `HellaSwag` ↑ | 10-shot `acc_norm`（10,042 题） | **`39.46%`**（3,963 / 10,042） |
| `ARC-Easy` ↑ | 0-shot `acc` / `acc_norm`（2,376 题） | **`58.59%`** / **`51.01%`** |

### 6. 结果可视化

项目提供了两个独立的训练曲线可视化脚本，直接解析实验目录下的 `ckpt/logging.jsonl`（会自动还原纯下一 token 预测 loss，并将横轴换算为已消耗的 token 数）：

```bash
# 绘制训练与验证 loss 曲线（可直接传入实验输出目录或 logging.jsonl 路径，支持多实验同图对比）
python scripts/plot_training_curves.py outputs/exp1 outputs/exp2 \
    --output outputs/comparison.png \
    --smooth-window 20 \
    --title "Learning Rate Comparison"

# 绘制指定 token 阈值之后的 exp(loss) 曲线（适用于对比中后期收敛差异）
python scripts/plot_exp_loss_after_tokens.py outputs/exp1 outputs/exp2 \
    --output outputs/exp_loss_comparison.png \
    --token-threshold 5e9 \
    --smooth-window 20
```

### 7. 加分实验（选做）

在完成默认实验的基础上，有余力的同学可以参与加分挑战：在相同的数据预算与硬件约束下，尽可能降低全量验证集上的纯下一 token 预测 `val loss`。

#### 规则与约束

- **允许修改**：
  - 模型架构（例如注意力机制、归一化方式、残差连接、激活函数、MoE 结构与路由/负载均衡策略等）；
  - 训练损失函数选择；
  - 优化器、学习率调度器及相关训练超参数。
- **不允许修改**：
  - 全局批大小（固定 `GBS = 512`）；
  - 训练步数（固定 `14,308` 步，即总训练 token 规模不变）；
  - 训练与验证数据集（训练样本分布及其规模不变，禁止引入额外外部语料或修改验证集）。
- **硬性限制**：
  - 模型总参数量 **不超过 400M**（`<= 400,000,000`）；
  - 单次完整训练总墙钟时间 **不超过 40 小时**（4 卡 NVIDIA GPU 环境）。
- **加分标准**：
  - 使用同一全量验证集计算纯下一 token 预测 `val loss`，**若低于 `2.30`，即可获得加分奖励**。建议同时提交三个下游基准的评测结果。

#### 实验建议

建议先在短步数下做单变量对照实验验证改进有效性与吞吐开销，确认收益明确且整体训练时间落在 40 小时以内后，再启动完整的 30B 训练。你可以通过扩展 `plugins/ep1_swift_plugins.py`（或编写新的自定义插件并通过 `PLUGIN_PATH` 传入）来注册自定义模型结构、优化器或调度器，无需修改系统内置的 `ms-swift` 源码；如修改了模型结构，请同步确保评估脚本能正确加载自定义模型权重。

## 实践作业提交内容

- 默认实验的预训练日志（`logs/` 与 `ckpt/logging.jsonl`）、完整评估日志及 `eval_summary.json`
- 实验报告，内容包括但不限于：
  - 预分词统计与烟测验证记录；
  - 学习率探索的实验设计、曲线对比图与最终学习率选择依据；
  - 30B 正式预训练的 loss 曲线分析、吞吐效率记录与参考基线对标分析；
  - 若完成了加分实验，请补充改进思路、关键代码改动说明、对照消融结果以及完整训练日志与评估结果。
