# 实验三：小型LLM后训练与评估 (RLVR/GRPO，NVIDIA GPU 版)

## 实验目标与项目介绍

本实验旨在帮助学生掌握大语言模型（LLM）后训练（Post-training）中的强化学习（RL）技术和流程。通过本实验，学生将学习如何基于 **GRPO (Group Relative Policy Optimization)** 算法，在监督微调（SFT）权重基础上结合可验证奖励（RLVR）进行对齐训练，提升模型在数学推理、指令遵循与代码生成等任务上的综合能力。

实验内容涵盖了容器环境接入、共享模型与数据准备、数据预处理、Reward（奖励）规则与隔离沙箱设计、四卡分布式强化学习训练执行、模型交互部署以及多基准能力评估。

本目录为 **NVIDIA GPU（CUDA）** 适配版本，基于 [ms-swift](https://github.com/modelscope/ms-swift) 与 [EvalScope](https://github.com/modelscope/evalscope) 构建，承接实验二的 `MNN-Pocket-0.3B` SFT 最优检查点（`checkpoint-28863`），将训练与评测全程严格控制在 **4 张 GPU** 内完成。

## 实验依赖与环境配置

本项目的基本依赖情况如下表所示：

| 加速卡型号 | 驱动和CUDA版本 | Python版本 | 主要Python包依赖 | ms-swift版本 |
| ---------- | -------------- | ---------- | ---------------- | ------------ |
| NVIDIA RTX 5880 Ada (48GB) × 4 | CUDA 12.4 | Python 3.10.12 | `torch==2.6.0+cu124`，`trl==0.29.1`，`transformers==4.57.6`，`evalscope==1.14.1`，`math-verify==0.9.0`，`msgspec==0.22.0` | `ms-swift==4.6.1` |

### 1. 容器环境

课程实验机（每台 8 卡 RTX 5880 Ada）已通过 Docker 拆分为两组独立的 **4 卡容器**（登录端口分别为 `2222` 与 `2223`，各自映射容器内 GPU `0,1,2,3`）。请使用助教分配的服务器 IP、端口与密码以 `gpuuser` 身份 SSH 登录：

```bash
# 示例：以分配的端口（2222 或 2223）登录对应 4 卡容器
ssh -p <PORT> gpuuser@<SERVER_IP>

# 登录后确认工作目录与 4 张独立 GPU
whoami
pwd
nvidia-smi --query-gpu=index,name,memory.total --format=csv
```

**多容器目录隔离规范（重要）**：
- **共享只读目录**：基座/SFT 模型、预处理好的 RLVR 数据集、离线评测缓存与预置 Python 环境统一放在宿主机共享路径 `/data/admin1/ep3-shared`，并以**只读**方式挂载到容器内 `/data/ep3-shared`（所有容器共享同一份模型与数据，严禁修改）。
- **个人可写输出目录**：不同端口容器进行实验时，**保存的 checkpoint 与评测结果绝不能写回原始模型/共享目录**，需按登录设备与端口设置唯一标识 `USER_TAG`（例如 `181_2222`、`181_2223`、`182_2222` 等），训练脚本会自动将权重隔离保存至 `/data/${USER_TAG}/ep3/ckpt/`（若容器未单独挂载 `/data` 写卷，则自动回落至容器独立卷 `/workspace/${USER_TAG}/ep3/ckpt/`）。

```bash
# 按自己的登录机器与端口设置唯一标识（示例：181 机器 2222 端口）
export USER_TAG=181_2222
```

<details>
<summary>管理员参考：在宿主机 <code>rtx5880-docker/compose.yaml</code> 中挂载共享目录与按端口隔离的输出目录</summary>

宿主机 181 / 182 / 184 均已将共享资源部署在 `/data/admin1/ep3-shared`，并在 `/data/admin1/ep3-outputs/<host>-port{2222,2223}` 预建了按端口隔离的输出目录（UID/GID `1000:1000` 与容器内 `gpuuser` 一致）。在 `compose.yaml` 的 `gpu0-3`（2222 端口）与 `gpu4-7`（2223 端口）服务下分别追加如下 `volumes` 挂载后执行 `sudo docker compose up -d` 即可生效：

```yaml
# gpu0-3 (port 2222) 追加：
- /data/admin1/ep3-shared:/data/ep3-shared:ro
- /data/admin1/ep3-outputs/181-port2222:/data/181_2222

# gpu4-7 (port 2223) 追加：
- /data/admin1/ep3-shared:/data/ep3-shared:ro
- /data/admin1/ep3-outputs/181-port2223:/data/181_2223
```

</details>

### 2. 软件安装与源码准备

容器内推荐直接复用共享目录中已预配置好的 Python 虚拟环境（免下载、免编译）：

```bash
# 方式 A（推荐）：直接使用共享只读环境
export EP3_SHARED_DIR=/data/ep3-shared
export PATH="$EP3_SHARED_DIR/venv/bin:$PATH"
$EP3_SHARED_DIR/venv/bin/python -c "import torch, swift, evalscope, trl, math_verify; print('torch:', torch.__version__, 'swift:', swift.__version__, 'gpus:', torch.cuda.device_count())"
```

如需在个人工作区从零搭建虚拟环境，可使用共享目录中的 `uv`（或 `python3 -m venv`）：

```bash
# 方式 B（自建环境）：在个人 /workspace 下创建独立虚拟环境
/data/ep3-shared/tools/uv venv --python /usr/bin/python3 /workspace/ep3-venv
/data/ep3-shared/tools/uv pip install --python /workspace/ep3-venv/bin/python \
  --torch-backend cu124 'torch==2.6.0+cu124' 'ms-swift==4.6.1' 'evalscope==1.14.1' 'transformers==4.57.6'
/data/ep3-shared/tools/uv pip install --python /workspace/ep3-venv/bin/python --no-deps 'msgspec==0.22.0'
```

将本目录（`ep3/nvidia/`）脚本放置到个人工作区（如 `/workspace/ep3/nvidia`），目录包含：
- `prepare_rlvr_data.py`：三个 AllenAI RLVR 数据集清洗、去重与长度过滤脚本
- `ifeval_verifier.py`：覆盖 `RLVR-IFeval` 全部 24 类约束的确定性验证器
- `rlvr_rewards.py`：`ms-swift` 外部 ORM 奖励插件（Math / IFEval / Code 隔离沙箱）
- `train_grpo.sh`：4 卡 GRPO 冒烟与正式训练脚本
- `eval_ep3.sh`、`evaluate-local-api.sh`、`evaluate-humaneval.sh`、`evalscope_humaneval.py`、`rescore-ifeval.py`：2 卡并行 EvalScope 评测套件

## 实验设计与指导

### 实验设定与流程

我们对小型 LLM 的强化学习后训练任务进行了如下设定：
- **模型设定**：使用实验二第二轮 SFT 的综合最优检查点 `MNN-Pocket-0.3B-SFT`（`checkpoint-28863`，Qwen3 架构，约 303M 参数，词表大小 65,536，`qwen3_nothinking` 模板）。其基线评测为 GSM8K 25.63%、IFEval Prompt Strict 47.13%、HumanEval pass@1 39.02%（三项均值 37.26%）。
- **算法设定**：采用 **GRPO (Group Relative Policy Optimization)**。与 PPO 不同，GRPO 不需要额外的 Value Network (Critic)，通过分组采样和组内优势估计来优化策略，节省显存并提升训练效率。
- **数据集**：采用三个开源 RLVR 数据集，覆盖数学推理、指令遵循与 Python 代码三类可客观验证任务：
  1. [allenai/RLVR-GSM-MATH-IF-Mixed-Constraints](https://huggingface.co/datasets/allenai/RLVR-GSM-MATH-IF-Mixed-Constraints)
  2. [allenai/RLVR-IFeval](https://huggingface.co/datasets/allenai/RLVR-IFeval)
  3. [allenai/rlvr-code-data-python-r1-format-filtered](https://huggingface.co/datasets/allenai/rlvr-code-data-python-r1-format-filtered)
- **研究性任务**：观察 GRPO 在三类可验证奖励下的收敛行为、分步推理与格式规范提升，并结合 Reward / KL 散度 / 超长截断率曲线定位最佳检查点与过优化拐点。

### 模型下载

实验二产出的 SFT 初始权重已统一预置在只读共享目录中，**无需重复下载**：

```bash
ls -lh /data/ep3-shared/models/MNN-Pocket-0.3B-SFT/
```

如需自行拉取官方基座或 SFT 参考权重，可使用国内镜像 `hf-mirror`：

```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download --resume-download taobao-mnn/MNN-Pocket-0.3B-SFT --local-dir /workspace/MNN-Pocket-0.3B-SFT
```

### 数据集准备与预处理

1. **共享数据位置**：清洗去重后的训练数据已预置在 `/data/ep3-shared/datasets/rlvr-prepared/`，可直接用于训练：
   - `math.parquet`（14,971 条：7,498 MATH + 7,473 GSM8K，已剥离旧 4/8-shot 长前缀并统一附加 `\boxed{}` 零样本提示）
   - `ifeval.parquet`（14,363 条：已去除数据集 1 与数据集 2 完全重合的 14,970 条重复样本，并过滤超长样本）
   - `code.parquet`（79,866 条：每条均校验包含合法 Python `assert` 单测列表）
   - `all.parquet`（43,089 条：三域 1:1:1 均衡混合，供混合对比使用）
   - `smoke_{math,ifeval,code,all}.parquet`（每文件 32–36 条，用于 2 步快速冒烟验证）
2. **关键字段说明**：每条样本保留统一域标签列 `rlvr_domain`（`math` / `ifeval` / `code`），避免 `ms-swift` 加载本地 parquet 时用文件路径覆盖原始 `dataset` 列。
3. **自行重新预处理（可选）**：如自行下载原始 parquet 到 `/workspace/datasets/raw`，可运行预处理脚本并输出到个人目录（勿写回共享目录）：

```bash
$EP3_SHARED_DIR/venv/bin/python prepare_rlvr_data.py \
  --raw-dir /workspace/datasets/raw \
  --out-dir /workspace/${USER_TAG}/ep3/datasets/rlvr-prepared \
  --tokenizer /data/ep3-shared/models/MNN-Pocket-0.3B-SFT
```

### 模型权重转换

与昇腾端 MindSpeed-RL（Megatron 架构）需要 HF → MCore 权重转换不同，NVIDIA 端 `ms-swift` **直接读取 HuggingFace `safetensors` 格式权重**，无需执行格式转换。

### 模型后训练 (GRPO)

本实验使用基于规则与安全沙箱的可验证奖励（Rule/Sandbox-based Verifiable Reward），不训练独立的 Reward Model。奖励插件 `rlvr_rewards.py` 通过 `--external_plugins` 注册 `rlvr_accuracy`，按 `rlvr_domain` 自动路由：
- **`math`**：基于 `math_verify` + `latex2sympy2_extended` 解析 `\boxed{...}` 并做数值/符号等价判定；
- **`ifeval`**：调用 `ifeval_verifier.py` 校验全部 24 类指令格式约束（使用共享目录离线 NLTK `punkt_tab`）；
- **`code`**：提取 Python 代码块拼接 `assert` 单测，在 `prlimit` + `libseccomp`（宿主机额外叠加 `bwrap`）隔离沙箱中限时并发执行，防止死循环或系统调用逃逸。

#### 1. 奖励与沙箱自检

启动训练前先运行三项自检，确认本地与容器内均可正常评分：

```bash
cd /workspace/ep3/nvidia
$EP3_SHARED_DIR/venv/bin/python ifeval_verifier.py
$EP3_SHARED_DIR/venv/bin/python rlvr_rewards.py
$EP3_SHARED_DIR/venv/bin/python evalscope_humaneval.py --self-test
```

#### 2. 配置训练参数与个人隔离目录

`train_grpo.sh` 默认使用容器内 4 张卡（`EP3_GPUS=0,1,2,3`）、HF 原生批量采样（`--use_vllm false`），核心训练参数如下：

| 参数项 | 默认值 | 说明 |
| ------ | ------ | ---- |
| `USER_TAG` | 需手动指定（如 `181_2222`） | 按登录端口隔离输出目录 `/data/${USER_TAG}/ep3/ckpt/<run_name>`（或 `/workspace/${USER_TAG}/ep3/ckpt/<run_name>`），脚本内置强校验，禁止写入共享目录 |
| `EP3_GPUS` | `0,1,2,3` | 严格控制在 4 卡内，启动前自动检查每张卡显存占用 `< 1000 MiB` |
| `NUM_GENERATIONS` | `8` | 组采样个数 $G$ |
| `PER_DEVICE_BS` / `GRAD_ACC` | `8` / `4` | 全局每步 `4 × 8 × 4 = 128` 条轨迹（16 条 prompt × $G=8$） |
| `MAX_COMPLETION_LEN` | `1024` | 最大回复长度 |
| `BETA` | `0.04` | KL 散度惩罚系数，防止策略偏离 SFT 过远 |
| `LR` | `1e-6` | 全参数微调学习率，5% warmup + cosine 衰减 |
| `MAX_STEPS` / `SAVE_STEPS` | `500` / `100` | 总步数 500，每 100 步保存完整检查点供后续评测择优 |

#### 3. 冒烟验证与启动训练

先跑 2 步冒烟测试确认数据加载、4 卡 DDP、奖励非零与隔离存盘全部打通（约 25 秒，单卡显存约 8.5 GiB）：

```bash
export USER_TAG=181_2222   # 请替换为自己的机器与登录端口标识，如 181_2223 / 182_2222 / 184_2223
export EP3_SHARED_DIR=/data/ep3-shared

bash train_grpo.sh smoke all grpo-smoke
```

冒烟通过后，按领域启动正式 4 卡 GRPO 训练（每域 500 步在 4× RTX 5880 Ada 上实测耗时：Math **6.90 h**、IFEval **7.92 h**、Code **5.46 h**；默认记录本地 TensorBoard，如需上报 SwanLab 可设 `USE_SWANLAB=1 SWANLAB_API_KEY=<key>`）：

```bash
bash train_grpo.sh train math   grpo-math   2>&1 | tee grpo-math.log
bash train_grpo.sh train ifeval grpo-ifeval 2>&1 | tee grpo-ifeval.log
bash train_grpo.sh train code   grpo-code   2>&1 | tee grpo-code.log
```

> 参考训练曲线（SwanLab）：[ep3-grpo-math](https://swanlab.cn/@realfzw/pocket-ep3-grpo/runs/4v86hs5o) ｜ [ep3-grpo-ifeval](https://swanlab.cn/@realfzw/pocket-ep3-grpo/runs/acme9hyg) ｜ [ep3-grpo-code](https://swanlab.cn/@realfzw/pocket-ep3-grpo/runs/gbz90nbg)。

### 模型部署

训练完成后，可直接加载个人输出目录下的任意检查点进行交互式对话测试：

```bash
CKPT="/data/${USER_TAG}/ep3/ckpt/grpo-math/checkpoints/checkpoint-200"
# 若容器输出在 /workspace，请替换为 /workspace/${USER_TAG}/ep3/ckpt/...

CUDA_VISIBLE_DEVICES=0 $EP3_SHARED_DIR/venv/bin/python -m swift.cli.infer \
  --model "$CKPT" \
  --model_type qwen3 \
  --template qwen3_nothinking \
  --infer_backend pt \
  --stream true \
  --max_new_tokens 1024
```

### 模型评估

使用 `eval_ep3.sh` 复用实验二 EvalScope 口径，在 **2 张 GPU** 上并行评测 **GSM8K**（1,319 题，4-shot 贪心）、**IFEval**（541 条提示，0-shot 贪心）与 **HumanEval**（164 题，隔离沙箱 pass@1）；4 卡环境下可同时并行评测两个检查点：

```bash
OUT_BASE="/data/${USER_TAG}/ep3"   # 若容器输出在 /workspace，改为 /workspace/${USER_TAG}/ep3

# 示例：GPU 0,1 测 grpo-math step 200，GPU 2,3 测 grpo-ifeval step 400
bash eval_ep3.sh "$OUT_BASE/ckpt/grpo-math/checkpoints/checkpoint-200"   "$OUT_BASE/eval/grpo-math-200"   grpo-math-200   0 1 &
bash eval_ep3.sh "$OUT_BASE/ckpt/grpo-ifeval/checkpoints/checkpoint-400" "$OUT_BASE/eval/grpo-ifeval-400" grpo-ifeval-400 2 3 &
wait

cat "$OUT_BASE/eval/grpo-math-200/summary.json"
```

#### 实测结果主表（SFT 基线 vs 各分域 GRPO 最优检查点）

括号内为相对 SFT 基线的百分点变化，加粗表示该列最优：

| 模型 | 选取步数 | GSM8K (%) | IFEval Prompt Strict (%) | IFEval Prompt Loose (%) | HumanEval pass@1 (%) | 三项均值 (%) |
| ---- | -------: | --------: | -----------------------: | ----------------------: | -------------------: | -----------: |
| **SFT 基线** (`checkpoint-28863`) | — | 25.63 | 47.13 | 52.87 | 39.02 | 37.26 |
| **GRPO-Math** | 200 | **34.80 (+9.17)** | 46.77 (-0.36) | 50.65 (-2.22) | **40.24 (+1.22)** | **40.60 (+3.34)** |
| **GRPO-IFEval** | 400 | 28.89 (+3.26) | **53.79 (+6.66)** | **58.04 (+5.17)** | 39.02 (+0.00) | **40.57 (+3.31)** |
| **GRPO-Code** | 500 | 27.37 (+1.74) | 48.98 (+1.85) | 53.23 (+0.36) | 39.02 (+0.00) | 38.46 (+1.20) |

- 三个分域 GRPO 的三项综合均值全部高于 SFT 基线（`37.26% → 40.60% / 40.57% / 38.46%`）。
- `GRPO-Math`（step 200）在 GSM8K 上净涨 **+9.17 pp** 并带动 HumanEval 提升至 **40.24%**；`GRPO-IFEval`（step 400）在 IFEval Prompt Strict 上净涨 **+6.66 pp** 且对 GSM8K 产生 **+3.26 pp** 正迁移、HumanEval 零遗忘；`GRPO-Code` 训练期单测通过率从 39.1% 升至 46.0%，输出均值从 213 tok 收敛至 146 tok，在保持 HumanEval 39.02% 的同时小幅改善 GSM8K 与 IFEval。

#### 步数消融与 KL 动态对照表

将离线评测与训练期 100 步均值（Reward / KL / 超长截断率）并排对照，可见强化学习必须按中间检查点择优而非默认取末步：

| 任务域 | Step | 阶段平均 Reward | 阶段平均 KL | 超长截断率 (%) | GSM8K (%) | IFEval PS (%) | HumanEval (%) | 状态判读 |
| ------ | ---: | --------------: | ----------: | -------------: | --------: | ------------: | ------------: | -------- |
| **Math** | 100 | 0.297 | 0.010 | 7.2 | 28.28 | 45.47 | **40.85** | 稳步爬坡 |
| **Math** | **200** | **0.316** | **0.034** | **6.4** | **34.80** | 46.77 | 40.24 | **最优峰值** |
| **Math** | 300 | 0.293 | 0.285 | 11.6 | 34.72 | 48.06 | 39.63 | 平台期，KL 抬升 |
| **Math** | 500 | 0.271 | 2.019 | 32.6 | 8.57 | 50.65 | 38.41 | KL 失控，过推理退化 |
| **IFEval** | **400** | **0.681** | 0.201 | 16.5 | **28.89** | **53.79** | **39.02** | **最优峰值** |
| **IFEval** | 500 | 0.654 | 0.159 | 17.5 | 26.99 | 52.87 | 37.80 | 末步轻微回落 |
| **Code** | 300 | 0.459 | 0.037 | 0.7 | **27.60** | **50.09** | 38.41 | 跨域最优 |
| **Code** | 400 | 0.449 | 0.056 | 0.5 | 27.29 | 48.61 | 37.20 | 波动 |
| **Code** | **500** | **0.460** | **0.056** | **0.5** | 27.37 | 48.98 | **39.02** | **代码最优** |

#### 典型推理案例对比（GSM8K #18）

- **题目**：*Claire makes a 3 egg omelet every morning for breakfast. How many dozens of eggs will she eat in 4 weeks? Please reason step by step, and put your final answer within `\boxed{}`.*（标准答案：`7`）
- **SFT 基线**（漏算每周 7 天且未按 `\boxed{}` 输出）：`She eats 3 eggs every morning for 4 weeks. So, she eats 3 * 4 = 12 eggs in 4 weeks. There are 12 eggs in a dozen. So, she will eat 12 / 12 = 1 dozen eggs in 4 weeks.`
- **GRPO-Math (`checkpoint-200`)**（完整多步换算并规范输出 `\boxed{7}`）：`Claire makes a 3 egg omelet every morning for breakfast. 4 weeks is equivalent to 4 * 7 = 28 days. So she will make 3 * 28 = 84 omelets in 4 weeks. Since there are 12 eggs in a dozen, she will eat 84 / 12 = 7 dozen eggs. So the final answer is \boxed{7}.`

### 消融实验 (选做)

针对 GRPO 训练过程，选择以下任一维度进行消融实验：
- **Reward 设计**：修改 `rlvr_rewards.py` 或在 `train_grpo.sh` 中叠加 `--reward_funcs rlvr_accuracy rlvr_format`，观察格式奖励与准确性奖励权重对收敛速度的影响。
- **采样数量 (G)**：调整 `NUM_GENERATIONS`（例如对比 `4` 与 `8`），分析显存占用、步速与训练效果的权衡。
- **迭代步数与 KL 系数**：对比 100 / 200 / 300 / 500 步检查点或调大 `BETA`（如 `0.04 → 0.08`），分析 KL 漂移与过推理退化的抑制效果。
- **分域训练 vs 混合训练**：运行 `bash train_grpo.sh train all grpo-all`，与分域专家对比 0.3B 模型在多域联合 RL 下的表现差异。

## 实践作业提交内容

1. **环境截图**：容器内 `nvidia-smi`、依赖核验以及奖励自检与 2 步冒烟测试通过截图。
2. **训练日志**：
   - 提供训练过程中的 Loss / KL 散度曲线图（TensorBoard / SwanLab 截图或 `logging.jsonl` 数据）。
   - 提供 Reward 与平均生成长度 / 截断率变化曲线图（证明模型学到了规则并分析收敛拐点）。
3. **推理改进样例**：
   - 截取典型对比 Case（如 SFT 错 → GRPO 对的完整分步推导，以及高步数 KL 漂移的对照样例）。
4. **实验报告**：
   - 内容包括但不限于实验经过记录、训练与 EvalScope 评估结果表、消融实验结果与分析等。
