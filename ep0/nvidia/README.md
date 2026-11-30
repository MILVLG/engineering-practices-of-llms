# CIFAR10 简单分类网络训练 / 大模型推理（NVIDIA GPU 版）

## 实验目标与项目介绍

本实验旨在帮助学生熟悉 PyTorch 基础流程，学习数据处理、简单卷积网络搭建（CIFAR-10 训练与推理）以及大模型推理（Qwen KV-Cache 与采样策略）。
本目录为 **NVIDIA GPU（CUDA）** 适配版本，包含两个子任务：
- `CIFAR10/task1_cifar10.ipynb`：任务一 — CIFAR-10 简单分类网络训练与推理
- `Qwen_Inference/task2_qwen_inference.ipynb`：任务二 — Qwen2.5 大模型 CUDA 推理（调用同目录 `cuda_inference.py`）

---

## 第一步：Conda 安装

检查 NVIDIA 驱动与 CUDA 版本：

```bash
nvidia-smi
```

若尚未安装 Conda，下载并安装 Linux x86_64 版 Miniconda：

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
$HOME/miniconda3/bin/conda init bash
```

重启终端使 `conda` 生效：

```bash
exec bash
```

---

## 第二步：环境配置

创建 `ep0` 环境并拉取代码：

```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -n ep0 python=3.10 -y
conda activate ep0

git clone https://github.com/MILVLG/engineering-practices-of-llms.git
cd engineering-practices-of-llms/
```

安装 CUDA 版 PyTorch 与实验依赖（以 CUDA 12.4 为例，可根据 `nvidia-smi` 显示的驱动版本调整）：

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.45.2 huggingface-hub==0.36.2 accelerate sentencepiece \
    einops protobuf tiktoken numpy matplotlib tqdm pillow jupyter ipykernel
python -m ipykernel install --user --name ep0 --display-name "Python (ep0)"
```

验证 GPU 可用性：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 第三步：启动 Jupyter Notebook 与 GPU 监控

启动 Jupyter Notebook（端口可自选，例如 `8888`，不冲突即可）：

```bash
conda activate ep0
cd engineering-practices-of-llms/ep0/nvidia
jupyter notebook --allow-root --no-browser --port=8888
```

若通过 SSH 连接远程服务器，在**本地终端**转发端口后用浏览器打开终端输出的链接：

```bash
ssh -L 8888:localhost:8888 用户名@服务器IP -p SSH端口
```

另开一个终端，实时监控 GPU 显存与利用率：

```bash
watch -n 0.5 -d nvidia-smi
```

---

## 第四步：准备数据集与模型

数据与模型统一放置在 `ep0/nvidia/data/` 目录下：

- **CIFAR-10 数据集**：如服务器已有预置数据可直接复制到 `ep0/nvidia/data/`；否则在 `CIFAR10/task1_cifar10.ipynb` 中将 `download=False` 改为 `download=True` 自动下载。
- **Qwen2.5-3B-Instruct 权重**（使用国内镜像 `hf-mirror.com` 加速）：

```bash
mkdir -p ep0/nvidia/data
HF_ENDPOINT=https://hf-mirror.com python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Qwen/Qwen2.5-3B-Instruct',
    local_dir='./ep0/nvidia/data/Qwen2.5-3B-Instruct',
)
"
```

---

## 第五步：在 Notebook 中运行实验

在 Jupyter 页面右上角选择 `Python (ep0)` 内核，按顺序运行：

1. **任务一（CIFAR-10 分类网络）**：打开 `CIFAR10/task1_cifar10.ipynb`，补全 `TODO 1`–`TODO 9` 后依次运行数据加载、训练保存与加载权重推理。
2. **任务二（Qwen 大模型推理）**：打开 `Qwen_Inference/task2_qwen_inference.ipynb`，依次运行基础问答、Greedy / Top-K / Top-P 采样对比与不同长度测试，并结合 `nvidia-smi` 观察显存占用与释放。

---

## 课后作业要求

本次作业以**小组（5–6 人/组）**为单位分工完成，由组长汇总提交 **1 份 PDF 实验报告**（命名格式：`第X组_ep0实验报告.pdf`）。可直接使用同目录下的报告模板 [`homework_report_template.md`](./homework_report_template.md) 填入代码、截图与观察说明后导出为 PDF。

报告需包含以下 5 部分内容：

1. **小组信息与成员分工**：注明小组编号、使用 GPU 型号，以及每位组员的姓名、学号与分工说明。
2. **环境配置与 GPU 检查（15 分）**：附上 `nvidia-smi` 与 `torch.cuda.is_available()` 的验证输出截图。
3. **任务一：CIFAR-10 分类网络跑通（30 分）**：
   - 贴出补全 `TODO 1`–`TODO 9` 后的 `Model` 类代码；
   - 附上默认参数（`lr=0.01, batch_size=64, num_epochs=30`）训练结束的 Loss / Accuracy 曲线截图，并记录首尾两轮数值；
   - 附上加载保存的 `.pth` 权重后对随机测试图片预测的截图与结果。
4. **任务二：Qwen2.5-3B 大模型推理体验（30 分）**：
   - 附上模型加载后 `nvidia-smi` 显示的 GPU 显存占用截图与数值；
   - 附上 Greedy / Top-K / Top-P 三种采样方式的输出截图及简短对比观察；
   - 附上 Short / Long / Extreme 不同输出长度测试的截图及观察说明。
5. **小组动手小尝试与总结（25 分）**：
   - **任务一超参数调整与 Loss 观察（10 分）**：调整至少 1 组训练超参数（如 `lr`、`batch_size` 或 `num_epochs`），附新训练曲线截图，对比默认设置简述 Loss 收敛与准确率变化；
   - **任务二推理参数与 Prompt 探索（10 分）**：① 固定同一问题调整推理参数（如 `temperature`、`top_k` / `top_p` 或 `max_new_tokens`）对比截图；② 自行设计 2 个不同写法或不同任务的 Prompt 对比截图，并简要总结其对模型输出的影响；
   - **小组总结与问题记录（5 分）**：简述本次实验收获，或环境配置与运行过程中遇到的问题及解决办法。
