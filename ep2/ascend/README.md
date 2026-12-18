# 实验二：小型 LLM 全量微调与评估（华为昇腾版）

## 实验目标与项目介绍

在四张昇腾 910B 上，用 MindSpeed-LLM 的 FSDP2 后端对 Pocket 预训练模型做全参数监督微调（SFT）。每半轮保存一个检查点，用 AISBench 生成数学推理、指令遵循和代码生成三个基准的回答，再结合逐题评分和训练曲线选择检查点。

## 实验依赖与环境配置

### 1. 软硬件基础环境

训练需要四张分配给本组的 910B。评测每次只需要一张空闲卡。如果没有额外分配的卡，可等训练结束后评测。干净机器的容器启动命令、仓库地址、实跑版本和安装步骤见 [docs/environment.md](./docs/environment.md)。

### 2. 文件资源

- **基座模型**：[taobao-mnn/MNN-Pocket-0.3B-Base](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-Base)。正式训练从预训练权重开始。
- **训练数据**：[Dolci 单轮指令子集](https://huggingface.co/datasets/Fangzhewei/dolci-instruct-sft-pocket-4096-single-turn-no-reasoning)。使用已过滤的 13 个分片，共 1,231,406 条，已去除 Reasoning。
- **目录约定**：容器内课程代码位于 `/lesson`，下载的仓库、模型、分词缓存、日志和权重保存在持久目录 `/work`。

## 基础操作指南

### 1. 登录环境与克隆代码

通过课程提供的方式登录，先按[环境说明](./docs/environment.md)依次克隆课程仓库、MindSpeed、MindSpeed-LLM 和 AISBench，并安装依赖。以下命令在容器内同一个 Bash 会话执行。

```bash
export S=/lesson/ep2/ascend/scripts
source /work/train-env/bin/activate
python -c 'import torch, torch_npu; print(torch.npu.device_count()); assert torch.npu.device_count() == 4'
```

### 2. screen 工具的使用

可以在宿主机执行 `screen -S ep2_train` 后再进入容器。按 Ctrl+A 再按 D 分离会话，重新登录后用 `screen -r ep2_train` 恢复。保留工作目录，便于训练结束后复查六份权重。

## 实验设计与指导

### 1. 实验设定

单轮对话使用与 Pocket 原版 chat template 对齐的角色标记，助手角色头后直接开始正文，只对助手回答计算损失，最长 4,096 token。每卡微批为 2，累积 16 次梯度，GBS 为 4 × 2 × 16 = 128。训练集按 epoch 打乱，种子 42。AdamW 的峰值学习率为 1e-5，前 5% 步数预热，随后余弦衰减至零。完整配置见 [config.yaml](./scripts/config.yaml)。

### 2. 获取数据与预分词

先配置 Hugging Face 端点。可直连时使用官方端点；使用镜像时在下载前设置 `HF_ENDPOINT`。脚本下载 Base 权重和发布的数据集，验证分片校验和，将单轮消息转成指令、回答和可选系统消息，再调用训练框架预分词。所有 rank 读取同一份缓存。

```bash
export HF_ENDPOINT=https://hf-mirror.com  # 直连时换成 https://huggingface.co
export HF_HUB_DISABLE_XET=1
bash "$S/prepare.sh"
```

确认日志给出的样本数为 1,231,406，且 `/work/formal/tokenized-pocket-chat-v1/dataset_dict.json` 存在，再启动训练。

### 3. 环境烟测

```bash
bash "$S/train.sh" smoke
```

脚本会抽查真实样本，将第一个受监督 token 之前的输入与 Pocket 原版推理模板逐 token 对比，再从 Base 加载权重，用正式训练的 GBS 完成两次优化更新。导出后会用检查点自带的 tokenizer 再验证一次。旧版 `qwen3` 配置的分词缓存不能复用，请重新运行预分词。检查终端中四卡初始化成功、loss 有限，且打印出的运行目录含有 `weights/checkpoint-2/model.safetensors`。正式训练会创建新目录并重新读取 Base。

### 4. 模型微调

```bash
read -rsp 'SwanLab API key: ' SWANLAB_API_KEY; echo
export SWANLAB_API_KEY
bash "$S/train.sh" train
```

启动时记录打印的 `Run directory`。该目录中的 `train.log` 保存逐步指标，`swan.log` 含云端实验链接。每轮 9,621 次更新，第三轮结束时共 28,863 步。每半轮向上取整到优化步，六个存档步依次为 **4,811、9,621、14,432、19,242、24,053、28,863**。评测使用 `weights/checkpoint-<步数>/`，分布式训练状态另存在 `weights/checkpoints/global_step_<步数>/`。

### 5. 模型评估

先下载基准数据。脚本按 NVIDIA 版的提示词构造 GSM8K 四样例推理提示，IFEval 和 HumanEval 使用零样例 Chat 提示。随后用 AISBench 对每道题贪心生成一次。三个基准的题量依次为 1,319、541、164；GSM8K 和 IFEval 最多生成 2,048 token，HumanEval 最多生成 1,024 token。

```bash
deactivate  # vLLM 使用镜像自带环境
bash "$S/fetch-benchmarks.sh" /work/bench
read -rp '输入正式训练打印的 Run directory: ' run
read -rp '输入容器内分配给评测的单张逻辑卡号: ' ASCEND_RT_VISIBLE_DEVICES
export ASCEND_RT_VISIBLE_DEVICES
OUT=$(mktemp -d /work/eval-XXXXXX)
for step in 4811 9621 14432 19242 24053 28863; do
  bash "$S/infer.sh" "$run/weights/checkpoint-$step" /work/bench "$OUT/$step" || break
done
echo "$OUT"
```

新模板训练的模型直接使用检查点自带的 chat template。若复评用旧 `qwen3` 配置训练的昇腾权重，可在单次调用 `infer.sh` 前设置 `EP2_LEGACY_PREFIX=1`，只为该次生成补齐训练时的空 thinking 前缀。请使用新的结果目录，勿对新版模型或 NVIDIA 权重启用该选项。

推理日志及原始回答保存在每个步数的子目录中。为了与 NVIDIA 的 EvalScope 口径比较，评分复用相同的答案提取器、IFEval 约束检查和 HumanEval 隔离测试。评分无需 NPU。若训练机和评分机没有共享盘，在**创建容器的宿主机**另开 Bash 终端，复制题库和本次推理结果。有共享盘的小组可跳过复制。

```bash
read -rp '宿主机上挂载到 /work 的数据目录: ' WORK
read -rp '容器内刚才打印的 OUT（/work/eval-...）: ' CONTAINER_OUT
read -rp '评分机 SSH 地址（用户@主机，或 SSH 别名）: ' SCORE_HOST
ssh "$SCORE_HOST" 'mkdir -p "$HOME/ep2-score-input"'
scp -r "$WORK/bench" "$WORK/${CONTAINER_OUT#/work/}" "$SCORE_HOST:ep2-score-input/"
```

接下来在 **Linux CPU 评分机**上执行。使用上述复制方式时，后面输入的两个目录分别为评分机家目录下的 `ep2-score-input/eval-...` 和 `ep2-score-input/bench`，请输入绝对路径。Ubuntu 22.04 系统依赖未安装时，可由助教执行 `sudo apt-get update && sudo apt-get install -y git python3.10-venv bubblewrap libseccomp2 util-linux`。如果评分机没有课程仓库，先在该机执行下面两行；已有仓库时直接进入其根目录。

```bash
git clone https://github.com/MILVLG/engineering-practices-of-llms.git
cd engineering-practices-of-llms
```

在评分机的课程仓库根目录执行以下命令，从 EvalScope 官方仓库安装与 NVIDIA 组相同的版本。

```bash
python3.10 -m venv .score-env
source .score-env/bin/activate
mkdir -p "$HOME/ep2-src"
git clone --branch v1.14.1 --depth 1 https://github.com/modelscope/evalscope.git "$HOME/ep2-src/evalscope"
python -m pip install "$HOME/ep2-src/evalscope" nltk langdetect
python -c 'from importlib.metadata import version; assert version("evalscope") == "1.14.1"'
export NLTK_DATA="$HOME/.cache/ep2-nltk"
python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
python ep2/nvidia/evalscope_humaneval.py --self-test
read -rp '评分机上的评测结果目录: ' OUT
read -rp '评分机上的 bench 目录: ' BENCH
(
  set -e
  for step in 4811 9621 14432 19242 24053 28863; do
    for task in gsm8k ifeval humaneval; do
      python ep2/ascend/scripts/score.py "$task" "$BENCH" "$OUT/$step"
    done
  done
)
```

EvalScope 1.14.1 的字母频次检查器遇到标点时会随机选用字母。课程评分脚本按题号固定这一随机种子，重复评分时可复现；与未固定种子的历史报告相比，个别约束的判定可能有差异。

每个步数目录中的 `*-summary.json` 给出通过数、分母和百分比，`*-scored.jsonl` 保存逐题判定。HumanEval 自检失败时请检查评分机的用户命名空间与 Bubblewrap 配置，勿在宿主机直接执行模型生成的代码。

### 6. 结果可视化

在 SwanLab 中将 loss、学习率和梯度范数按优化步对齐，并标出六个检查点。比较训练初期、预热结束附近和最后半轮的曲线，再将六个检查点的任务分数画在同一条 epoch 轴上。

## 实践作业提交内容

1. 记录硬件、软件版本、模型与数据来源、每卡微批、梯度累积、GBS 和实际训练时长。
2. 提交训练曲线或 SwanLab 链接，说明一次明显波动出现在哪一步，以及从日志能验证什么。
3. 提交六行评测表，列出 epoch、步数、GSM8K accuracy、IFEval 整题严格通过率和 HumanEval pass@1，附各项报告路径。
4. 用一道真实评测题对比两个检查点的回答，结合逐题判定解释你会选哪个检查点。
