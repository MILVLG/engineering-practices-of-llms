# 实验一环境配置说明（华为昇腾版）

本实验统一通过 Docker 容器交付，助教已为每个昇腾小组预先配置好独立的 4 卡容器环境，学生无需手动安装驱动、CANN 或 Python 依赖。各组的 SSH 登录方式与密钥将由助教在课程群内单独下发。

## 容器内置软硬件栈

| 组件 | 版本 / 说明 |
| ---- | ----------- |
| 加速卡 | 4 × 华为昇腾 910B（每组容器独占 4 张 NPU） |
| 操作系统 | Ubuntu 22.04（`aarch64`） |
| CANN | CANN `8.0.RC3`（Toolkit + Kernels-910B + NNAL） |
| Python | Python `3.10`（虚拟环境 `/opt/venv`，登录后自动激活） |
| 核心依赖 | `torch==2.5.1`、`torch-npu==2.5.1.post1`、`MindSpeed`、`apex`、`transformers==4.43.2`、`pyarrow`、`datasets`、`matplotlib`、`tensorboard` |
| 终端工具 | `screen`、`tmux`、`git` |

## 登录后的环境检查

按课程群下发的指南通过 SSH 登录本组容器后，默认用户为 `student`，工作目录为 `/data/ep1`，CANN 与 Python 虚拟环境均已通过 `~/.bashrc` 自动加载。可执行以下命令确认环境正常：

```bash
npu-smi info
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())"
```

正常情况下应能看到 4 张可用 NPU，且输出设备数量为 `4`。

## 通信端口说明

容器内已预先配置本组独立的分布式训练环境变量（`MASTER_PORT`、`HCCL_IF_BASE_PORT`、`HCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`），实验脚本会自动沿用这些环境变量，避免同机多组之间发生端口冲突。如无特殊需要，请勿随意覆盖 `HCCL_IF_BASE_PORT` 或 `MASTER_PORT`。
