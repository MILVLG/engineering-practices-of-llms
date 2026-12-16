# 实验三：小型 LLM 后训练与评估（华为昇腾版）

## 实验目标与项目介绍

在四张昇腾 910B 上，承接实验二昇腾版产出的 `MNN-Pocket-0.3B` SFT 检查点（`checkpoint-28863`），使用 `ms-swift`（`torch_npu` 后端）结合可验证奖励（RLVR）执行 **GRPO（Group Relative Policy Optimization）** 强化学习后训练，分别针对数学推理、指令遵循与 Python 代码生成三类任务进行对齐训练。每训练 100 步保存一次完整检查点，随后沿用实验二昇腾版的 `vLLM Ascend + AISBench` 推理流程在单卡 NPU 上生成三基准回答，再用与 NVIDIA 端一致的 `EvalScope 1.14.1` 规则与隔离沙箱评分。

与早期 MindSpeed-RL（Megatron 架构）方案不同，本实验在统一镜像内直接读取实验二产出的 Hugging Face `safetensors` 检查点完成 4 卡 GRPO 训练，无需 HF ↔ MCore 权重转换。

**分组实验安排：训练需占用分配给本组的 4 张昇腾 910B，评测每次只需 1 张空闲卡（4 卡容器内可分卡并行）。启动任务前请先执行 `npu-smi info` 确认设备状态，避免影响其他小组正在运行的任务。**

## 实验依赖与环境配置

### 1. 软硬件基础环境

训练需要四张分配给本组的昇腾 910B（64 GiB HBM）。容器启动命令、隔离虚拟环境（`grpo-env`、`ais-env`、`score-env`）与依赖安装步骤见 [docs/environment.md](./docs/environment.md)。

| 加速卡型号 | 驱动与 CANN 版本 | Python 版本 | 主要训练与评测依赖 |
| ---------- | ---------------- | ----------- | ------------------ |
| 华为昇腾 910B (64 GB) × 4 | Ascend HDK 26.2.rc1，CANN 9.2.1 | Python 3.12.16 | `torch 2.10.0`，`torch_npu 2.10.0.post7`，`ms-swift 4.6.1`，`trl 0.29.1`，`vllm-ascend 0.30.0`，`AISBench`，`evalscope 1.14.1` |

### 2. 文件资源

- **初始 SFT 检查点（只读）**：实验二昇腾版全量微调产出 `checkpoint-28863`，挂载至容器 `/work/init-model`（只读）。在对齐非思考模板前缀后，三项基线为 GSM8K 31.24%、IFEval Prompt Strict 46.58%（Loose 51.39%）、HumanEval pass@1 39.02%（三项均值 38.95%）。
- **RLVR 训练数据集**：清洗去重后位于 `/work/datasets/rlvr-prepared/`，与 NVIDIA 端一致，来自三个开源可验证数据集：
  1. [allenai/RLVR-GSM-MATH-IF-Mixed-Constraints](https://huggingface.co/datasets/allenai/RLVR-GSM-MATH-IF-Mixed-Constraints)
  2. [allenai/RLVR-IFeval](https://huggingface.co/datasets/allenai/RLVR-IFeval)
  3. [allenai/rlvr-code-data-python-r1-format-filtered](https://huggingface.co/datasets/allenai/rlvr-code-data-python-r1-format-filtered)
- **目录与输出隔离约定**：容器内课程脚本位于 `/lesson/ep3/ascend/scripts`（只读），持久化工作目录为 `/work`。每位同学通过 `USER_TAG`（或 `/work/.ep3-user-tag`）将所有 checkpoint 与评测产物统一保存至 `/work/${USER_TAG}/ep3/{ckpt,eval}/`，脚本内置防误写校验，禁止写回 `/work/init-model` 或共享数据目录。

## 基础操作指南

### 1. 登录环境与校验 NPU

先按 [环境说明](./docs/environment.md) 启动并进入容器。以下命令在容器内同一个 Bash 会话中执行，用于确认 4 张 NPU 与训练虚拟环境就绪：

```bash
export S=/lesson/ep3/ascend/scripts
export USER_TAG="${USER_TAG:-ascend_group1}"   # 按小组或分配标识自定义
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann/set_env.sh
/work/grpo-env/bin/python -c 'import torch, torch_npu, swift; print("torch:", torch.__version__, "torch_npu:", torch_npu.__version__, "swift:", swift.__version__, "npus:", torch.npu.device_count()); assert torch.npu.device_count() == 4'
```

### 2. screen / tmux 工具的使用

强化学习训练耗时较长，建议在宿主机先创建可分离会话再进入容器，便于实时监控与断线重连：

```bash
tmux new -s ep3-ascend     # 或使用 screen -S ep3_train
# tmux 分离：Ctrl+B 再按 D；重连：tmux attach -t ep3-ascend
# screen 分离：Ctrl+A 再按 D；重连：screen -rD ep3_train
```

## 实验设计与指导

### 1. 实验设定

- **算法与超参**：采用无 Critic 的 **GRPO** 全参数微调（BF16），4 卡数据并行，组采样数 $G = 8$，每卡微批 8、梯度累积 4，每步有效采样轨迹为 `4 × 8 × 4 = 128` 条（16 条 prompt × $G = 8$），最大回复长度 1,024 token。学习率 `1e-6`（前 5% 步数预热，随后余弦衰减），KL 惩罚系数 $\beta = 0.04$，训练 500 步，每 100 步保存完整 Hugging Face 检查点。
- **可验证奖励路由（`rlvr_rewards.py`）**：评分入口自动剥离前导空思考标签 `<think>\n\n</think>\n\n`，避免模板前缀干扰代码提取或格式约束判定，再按 `rlvr_domain` 分发至三类验证器：
  - `math`：解析 `\boxed{...}` 并用 `math_verify` 做数值/符号等价判定；
  - `ifeval`：通过 `ifeval_verifier.py` 确定性校验全部 24 类格式约束（读取离线 `NLTK_DATA`）；
  - `code`：提取 Python 代码块拼接 `assert` 单测，在 `prlimit + libseccomp`（宿主机叠加 `bwrap`）隔离沙箱中限时执行。
- **模板对齐说明**：
  - 实验二旧版 `qwen3`（`enable_thinking: false`）训练出的 `checkpoint-28863` 在助手角色头后带有空思考前缀 `<think>\n\n</think>\n\n`，对应默认参数 `EP3_TEMPLATE_MODE=legacy`（训练使用 `--template qwen3 --enable_thinking false --add_non_thinking_prefix true`，评测 `infer_ep3.sh` 设置 `EP3_LEGACY_PREFIX=1`；`ms-swift` 内置的 `qwen3_nothinking` 不带 `<think>` 前缀，误用会导致初始 Reward 大幅下降）。
  - 若从新版 `pocket-template.patch` 训练出的 EP2 权重出发，将两者同步切换为 `EP3_TEMPLATE_MODE=pocket` 与 `EP3_LEGACY_PREFIX=0`。

### 2. 数据集准备与预处理

若 `/work/datasets/rlvr-prepared/` 已预置清洗去重后的数据（`math.parquet` 14,971 条、`ifeval.parquet` 14,363 条、`code.parquet` 79,866 条、`all.parquet` 43,089 条及 `smoke_*.parquet`），可直接跳过此步。如需从原始 parquet 重新生成，执行：

```bash
/work/grpo-env/bin/python "$S/prepare_rlvr_data.py" \
  --raw-dir /work/datasets/raw \
  --out-dir /work/datasets/rlvr-prepared \
  --tokenizer /work/init-model
```

### 3. 模板校验、奖励自检与环境烟测

正式训练前先完成模板边界校验、三域奖励自检与 4 卡 2 步冒烟训练，确认 HCCL 通信、Reward 非零与隔离存盘全部正常：

```bash
# 1) 校验初始权重对话模板边界与贪心生成
/work/grpo-env/bin/python "$S/verify_template.py" /work/init-model --mode both

# 2) 三域可验证奖励与沙箱自检
export NLTK_DATA=/work/cache/nltk-data
/work/grpo-env/bin/python "$S/ifeval_verifier.py"
/work/grpo-env/bin/python "$S/rlvr_rewards.py"

# 3) 4 卡 2 步冒烟训练
bash "$S/train_grpo_npu.sh" smoke all grpo-smoke
```

在 4× 昇腾 910B4-1 上 2 步烟测耗时约 44 秒，单卡峰值 HBM 约 7.55 GiB。检查 `/work/${USER_TAG}/ep3/ckpt/grpo-smoke/checkpoints/checkpoint-2/model.safetensors` 已生成且 `logging.jsonl` 中 Reward 有限非零，即可启动正式训练。

### 4. 模型后训练（GRPO）

按领域启动 4 卡 500 步正式训练（默认记录本地 TensorBoard；如需上报 SwanLab，设置 `USE_SWANLAB=1` 并导出 `SWANLAB_API_KEY`）：

```bash
# 数学推理域（Math）
bash "$S/train_grpo_npu.sh" train math   grpo-math   2>&1 | tee "/work/${USER_TAG}/ep3/grpo-math.log"

# 指令遵循域（IFEval）
bash "$S/train_grpo_npu.sh" train ifeval grpo-ifeval 2>&1 | tee "/work/${USER_TAG}/ep3/grpo-ifeval.log"

# Python 代码域（Code）
bash "$S/train_grpo_npu.sh" train code   grpo-code   2>&1 | tee "/work/${USER_TAG}/ep3/grpo-code.log"
```

在 4× 昇腾 910B4-1 上，每域 500 步实测耗时依次为 Math **15h 16m**、IFEval **15h 23m**、Code **13h 44m**，单卡训练峰值显存约 **16.9–17.5 GiB**。训练期间可在另一窗口运行 `watch -n 2 npu-smi info` 观察 HBM 与 AICore 利用率，并结合 `logging.jsonl` 跟踪 `reward`、`kl` 与 `completions/clipped_ratio` 变化。

### 5. 模型评估

#### 5.1 单卡 NPU 推理与离线评分

先拉取基准数据，脚本按与 NVIDIA 端一致的提示词构造 GSM8K（1,319 题，4-shot 贪心）、IFEval（541 条，0-shot 贪心）与 HumanEval（164 题，0-shot 贪心）。推理时**退出 `grpo-env`**，直接使用镜像自带的 `vllm serve` 与 `/work/ais-env/bin/ais_bench` 生成回答：

```bash
# 首次运行拉取基准数据至 /work/eval/replay
bash "$S/fetch-benchmarks.sh" /work/eval/replay

OUT_BASE="/work/${USER_TAG}/ep3"
export EP3_LEGACY_PREFIX=1   # 与 EP3_TEMPLATE_MODE=legacy 保持一致；pocket 模板设为 0

# 单卡串行评测（4 卡环境下可分卡并指定不同 PORT 并行评测 4 个检查点）
for step in 100 200 300 400 500; do
  ASCEND_RT_VISIBLE_DEVICES=0 bash "$S/infer_ep3.sh" \
    "$OUT_BASE/ckpt/grpo-math/checkpoints/checkpoint-$step" \
    /work/eval/replay \
    "$OUT_BASE/eval/grpo-math-$step" \
    18742 || break
done
```

随后在已安装 `evalscope==1.14.1`、`bubblewrap` 与 `libseccomp2` 的 CPU 环境中执行离线评分（无需 NPU）：

```bash
export NLTK_DATA=/work/cache/nltk-data
OUT_BASE="/work/${USER_TAG}/ep3"
for step in 100 200 300 400 500; do
  /work/score-env/bin/python "$S/score_ep3.py" all /work/eval/replay "$OUT_BASE/eval/grpo-math-$step"
done
```

每个评测目录生成逐题判定 `*-scored.jsonl`、单基准汇总 `*-summary.json` 及三项总览 `summary.json`。在 1× 昇腾 910B4-1 上单检查点完整三基准推理与评分约需 20–24 分钟；4 卡分卡并行评测 15 个检查点总计约 97 分钟。

#### 5.2 参考基线与实测结果

下表给出昇腾 910B 三域 500 步正式训练的最优检查点成绩，并附同口径 NVIDIA RTX 5880 Ada 参考结果（括号内为相对各自平台 SFT 基线的百分点变化，加粗表示昇腾同组最优）：

| 平台与阶段 | 选取步数 | GSM8K (%) | IFEval Prompt Strict (%) | IFEval Prompt Loose (%) | HumanEval pass@1 (%) | 三项均值 (%) |
| ---------- | -------: | --------: | -----------------------: | ----------------------: | -------------------: | -----------: |
| **昇腾 910B · EP2 SFT 基线** | `28863` | 31.24 | 46.58 | 51.39 | 39.02 | 38.95 |
| **昇腾 910B · GRPO-Math** | 300 | **40.18 (+8.94)** | 47.69 (+1.11) | 51.76 (+0.37) | 38.41 (-0.61) | **42.10 (+3.15)** |
| **昇腾 910B · GRPO-IFEval** | 500 | 31.01 (-0.23) | **53.23 (+6.65)** | **57.67 (+6.28)** | 39.02 (+0.00) | 41.09 (+2.14) |
| **昇腾 910B · GRPO-Code** | 200 | 31.16 (-0.08) | 48.06 (+1.48) | 51.76 (+0.37) | **42.68 (+3.66)** | 40.63 (+1.68) |
| *NVIDIA 5880 Ada · EP2 SFT 参考* | `28863` | 25.63 | 47.13 | 52.87 | 39.02 | 37.26 |
| *NVIDIA 5880 Ada · GRPO-Math 参考* | 200 | 34.80 (+9.17) | 46.77 (-0.36) | 50.65 (-2.22) | 40.24 (+1.22) | 40.60 (+3.34) |
| *NVIDIA 5880 Ada · GRPO-IFEval 参考* | 400 | 28.89 (+3.26) | 53.79 (+6.66) | 58.04 (+5.17) | 39.02 (+0.00) | 40.57 (+3.31) |
| *NVIDIA 5880 Ada · GRPO-Code 参考* | 500 | 27.37 (+1.74) | 48.98 (+1.85) | 53.23 (+0.36) | 39.02 (+0.00) | 38.46 (+1.20) |

下表将昇腾 910B 全部 15 个存档检查点的离线三基准成绩与训练期 100 步均值（Reward / KL / 超长截断率）并排对照：

| 任务域 | Step | 阶段平均 Reward | 阶段平均 KL | 超长截断率 (%) | GSM8K (%) | IFEval PS (%) | HumanEval (%) | 三项均值 (%) | 状态判读 |
| ------ | ---: | --------------: | ----------: | -------------: | --------: | ------------: | ------------: | -----------: | -------- |
| **Math** | 100 | 0.291 | 0.003 | 4.3 | 37.53 | 46.77 | 36.59 | 40.29 | 快速起跳（+6.29） |
| **Math** | 200 | 0.311 | 0.007 | 4.7 | 37.91 | 45.84 | **40.24** | 41.33 | 稳步爬坡，代码正向迁移 |
| **Math** | **300** | **0.325** | **0.011** | 5.3 | **40.18** | **47.69** | 38.41 | **42.10** | **数学与综合峰值** |
| **Math** | 400 | 0.324 | 0.015 | 4.8 | 38.36 | 46.95 | 39.02 | 41.45 | 高位平台 |
| **Math** | 500 | 0.307 | 0.015 | 4.3 | 39.58 | 47.32 | 38.41 | 41.77 | 稳态高位 |
| **IFEval** | 100 | 0.369 | 0.004 | 13.6 | 30.25 | 50.46 | 40.24 | 40.32 | 快速起跳（+3.88） |
| **IFEval** | 200 | 0.460 | 0.021 | 14.3 | 28.73 | 52.13 | **40.85** | 40.57 | 代码峰值（+1.83） |
| **IFEval** | 300 | 0.464 | 0.024 | 15.3 | 31.16 | 52.13 | 40.24 | **41.18** | 综合均值峰值 |
| **IFEval** | 400 | **0.501** | 0.025 | 16.0 | **31.24** | 52.68 | 38.41 | 40.78 | 训练 Reward 峰值 |
| **IFEval** | **500** | 0.452 | 0.032 | 15.8 | 31.01 | **53.23** | 39.02 | 41.09 | **IFEval 峰值（+6.65）** |
| **Code** | 100 | 0.370 | 0.002 | 0.9 | 31.08 | **50.09** | 40.85 | **40.68** | 起跳，指令正向迁移 |
| **Code** | **200** | 0.439 | 0.009 | 0.7 | 31.16 | 48.06 | **42.68** | 40.63 | **代码峰值（+3.66）** |
| **Code** | 300 | **0.444** | 0.009 | 0.7 | 31.46 | 46.95 | 40.85 | 39.76 | 训练 Reward 峰值 |
| **Code** | 400 | 0.434 | 0.009 | 0.6 | 30.78 | 46.21 | 39.63 | 38.88 | 波动 |
| **Code** | 500 | 0.438 | 0.008 | 0.7 | **32.52** | 48.43 | 40.85 | 40.60 | 三项同步正提升 |

结合结果表可见：昇腾端三域均在对应目标基准上实现显著提升，且三项综合均值全部超过 SFT 基线（38.95% → 42.10% / 41.09% / 40.63%）。`GRPO-Math` 在 step 300 将 GSM8K 提升至 40.18%（+8.94），全程 KL 保持在 0.003–0.015，至 step 500 仍稳居 39.58%；`GRPO-IFEval` 单调攀升至 step 500 的 53.23%（+6.65），与 NVIDIA 端（+6.66）几乎一致；`GRPO-Code` 在评分入口剥离前导空思考前缀后，全程 KL 稳定在 0.002–0.009，全部 5 个检查点的 HumanEval 均高于 SFT 基线，于 step 200 达到 42.68%（+3.66），step 500 同步在三项基准上均取得正提升（+1.28 / +1.85 / +1.83）。

### 6. 结果可视化

在 TensorBoard 或 SwanLab 中将 **Reward、KL 散度、Loss、Learning Rate、Grad Norm** 以及平均生成长度和超长截断率按优化步对齐，在横轴标出五个存档检查点（100 / 200 / 300 / 400 / 500 步），并与第 5 节的三基准评测分数逐一对照。

### 7. 加分实验（选做）

在完成默认分域实验的基础上，有余力的同学可以参与加分挑战：将数学推理、指令遵循与代码生成三类数据混合，**仅训练 1 个统一模型**，使其在三个基准上均相比 SFT 基线取得显著提升。

#### 规则与约束

- **允许修改**：
  - 三域数据混合配比、过滤与采样策略（可从预置的均衡混合集 `all.parquet` 起步：`bash "$S/train_grpo_npu.sh" train all grpo-all`）；
  - Reward 规则与格式奖励权重（例如在 `rlvr_rewards.py` 中引入格式奖励并叠加 `--reward_funcs rlvr_accuracy rlvr_format`）；
  - GRPO 训练超参数（KL 系数 $\beta$、学习率、调度器、组采样数 $G$、训练步数与检查点存档间隔等）。
- **不允许修改**：
  - 初始权重必须为实验二昇腾版产出的 `checkpoint-28863`，不得更换更大参数量基座；
  - 推理与 `EvalScope 1.14.1` 评分口径保持不变，不得将评测集混入训练数据。
- **加分标准**：
  - 提交的**单个统一模型检查点**在 **GSM8K accuracy、IFEval Prompt Strict、HumanEval pass@1 三个基准上均须各自相比 SFT 基线提升至少 +1.0 个百分点以上**；
  - 以本指南昇腾 SFT 基线（`31.24% / 46.58% / 39.02%`）计，即单模型同时达到 **GSM8K ≥ 32.24%、IFEval Prompt Strict ≥ 47.58%、HumanEval pass@1 ≥ 40.02%**。

#### 实验建议

建议先在短步数下做单变量对照（如调整 `BETA=0.08 LR=5e-7`、对比 `NUM_GENERATIONS=4` 与 `8`、或针对代码域补充函数格式对齐奖励），确认收益明确后再运行完整多域训练并按中间检查点择优。

## 实践作业提交内容

参考实验二（SFT）的提交标准，完成三个任务域（`math` / `ifeval` / `code`）的正式 GRPO 训练与多检查点评测，并在对应基准上相比 SFT 基线取得可验证提升，按以下内容提交实验报告：

1. **实验配置**。记录 NPU 型号与数量、驱动/CANN 与软件版本、初始 SFT 检查点与数据来源、实际训练时长，以及每卡微批、梯度累积、组采样数 $G$ 与有效全局轨迹数的计算过程（附 `npu-smi info`、模板校验、奖励自检与 2 步烟测通过截图）。
2. **训练曲线**。提交 TensorBoard 或 SwanLab 链接及导出曲线图，至少包含 Reward、KL 散度、Loss、Learning Rate、Grad Norm 以及平均生成长度 / 截断率；横轴标明训练步数，说明一次明显波动或拐点出现在哪一步，以及从日志能验证什么。
3. **评测分数**。提交 SFT 基线与各存档检查点（100 / 200 / 300 / 400 / 500 步）的结果汇总表，列出检查点步数、GSM8K accuracy、IFEval 整题严格通过率（Prompt Strict）和 HumanEval pass@1，并附各项报告（`summary.json`）路径。
4. **结果分析**。结合评测分数与一道真实评测样例（对比 SFT 基线与 GRPO 检查点的完整回答）说明你会选择哪个检查点，以及选择它的依据。
5. **加分实验（选做）**。若完成了第 7 节的三域混合单模型挑战，补充多域配比与调优方案、完整训练曲线、单个达标检查点的三基准 `summary.json` 路径，以及与分域专家模型的对比分析。
