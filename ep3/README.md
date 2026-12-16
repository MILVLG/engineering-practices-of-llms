# 实验三：小型 LLM 后训练与评估（RLVR / GRPO）

## 实验目的

本实验承接实验二产出的 `MNN-Pocket-0.3B` 监督微调检查点（`checkpoint-28863`），在四张加速卡上基于可验证奖励（RLVR）与 **GRPO（Group Relative Policy Optimization）** 算法完成强化学习后训练。通过数学推理、指令遵循与代码生成三类确定性奖励任务的训练曲线与多步检查点评测，观察模型推理与格式遵循能力的变化，理解强化学习后训练中的收敛规律、检查点择优与 KL 稳定性控制。

## 目录说明

按小组分配的计算平台选择对应指南。双平台使用相同的起始模型架构、三域 RLVR 数据集、全局 GRPO 超参（$G=8$、每步 128 条轨迹、`lr=1e-6`、$\beta=0.04$、500 步）以及 `EvalScope 1.14.1` 评分口径：

| 目录 | 显卡生态 | 训练框架 | 评测框架 |
| ---- | -------- | -------- | -------- |
| [ascend/](./ascend/README.md) | 华为昇腾（4 × 910B） | ms-swift（`torch_npu`） | vLLM Ascend + AISBench + EvalScope |
| [nvidia/](./nvidia/README.md) | NVIDIA（4 × GPU） | ms-swift（CUDA） | EvalScope |

各小组专属的服务器连接信息、容器端口与登录密码由助教在课程群内单独下发。请进入对应平台目录查阅详细实验指导，勿将登录密钥、密码或 SwanLab API Key 提交到仓库：

- 昇腾组：[ascend/README.md](./ascend/README.md)
- 英伟达组：[nvidia/README.md](./nvidia/README.md)
