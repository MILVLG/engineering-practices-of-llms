# 实验一环境配置说明（NVIDIA 版）

本实验统一通过 Docker 容器交付，助教已为每个英伟达小组预先配置好独立的 4 卡容器环境，学生无需手动安装 CUDA、FlashAttention 或 Python 依赖。各组的 SSH 登录方式与密钥将由助教在课程群内单独下发。

## 容器内置软硬件栈

| 组件 | 版本 / 说明 |
| ---- | ----------- |
| 加速卡 | 4 × NVIDIA RTX 5880 Ada（单卡 48 GB 显存，每组容器独占 4 张 GPU） |
| 操作系统 | Ubuntu 24.04（`x86_64`） |
| CUDA | CUDA `12.4` |
| Python | Python `3.12`（虚拟环境 `/opt/venv`，登录后自动激活） |
| 核心依赖 | `torch==2.6.0+cu124`、`flash_attn==2.7.4.post1`、`ms-swift==4.6.1`、`transformers==5.22.2`、`liger-kernel==0.8.5`、`deepspeed==0.19.9`、`lm-eval==0.4.13`、`pyarrow`、`matplotlib`、`tensorboard` |
| 终端工具 | `screen`、`tmux`、`git` |

## 登录后的环境检查

按课程群下发的指南通过 SSH 登录本组容器后，默认用户为 `student`，工作目录为 `/data/ep1`，Python 虚拟环境及 CUDA 相关变量均已通过 `~/.bashrc` 自动加载。可执行以下命令确认环境正常：

```bash
nvidia-smi
python -c "import torch, flash_attn, swift; print(torch.__version__, torch.cuda.device_count())"
```

正常情况下应能看到 4 张可用 GPU，且输出设备数量为 `4`。
