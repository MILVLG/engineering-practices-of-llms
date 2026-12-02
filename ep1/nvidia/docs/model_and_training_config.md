# 默认模型架构与训练配置（NVIDIA 版）

本文档列出默认预训练脚本 `scripts/pretrain_model.sh` 中的模型架构与训练超参数细节。默认实验只需在命令行传入在烟测中选定的学习率即可启动，无需修改下述默认配置；若参与加分实验或需要深入排查，可参考此处的参数说明。

## 1. 模型架构配置

默认模型由 `scripts/init_model.py` 初始化（`pretrain_model.sh` 若检测到初始权重目录不存在会自动调用该脚本），架构为约 357M 总参数（约 110M 激活参数）的 `Qwen2MoeForCausalLM`：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_hidden_layers` | 20 | Transformer 层数 |
| `hidden_size` | 768 | 隐藏层维度 |
| `num_attention_heads` | 12 | 注意力 Query 头数（`head_dim = 64`） |
| `num_key_value_heads` | 4 | GQA Key/Value 头数 |
| `moe_intermediate_size` | 384 | 单个路由专家的 SwiGLU 中间层维度 |
| `num_experts` | 16 | 每层路由专家数量 |
| `num_experts_per_tok` | 2 | 每个 token 激活的路由专家数（Softmax Top-2，归一化权重） |
| `shared_expert_intermediate_size` | 384 | 每层 1 个共享专家（带 Sigmoid 门控） |
| `max_position_embeddings` | 4096 | 序列长度（配合 FlashAttention-2 变长隔离与逐文档位置编码重置） |
| `vocab_size` | 32128 | 词表大小（`tie_word_embeddings = True`） |
| `rope_theta` | 10000.0 | 旋转位置编码基数 |
| `rms_norm_eps` | 1e-6 | RMSNorm 数值稳定项 |

## 2. 训练配置

默认正式训练配置如下（4 卡纯数据并行 `DP = 4`，BF16 精度，启用 Liger Kernel 与 FlashAttention-2）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MAX_STEPS` | 14308 | 总训练步数（约 30.0B tokens） |
| `GBS` | 512 | 全局批大小（每步约 2.10M tokens） |
| `BATCH_SIZE_PER_DEVICE` | 8 | 单卡 micro-batch size（梯度累积 `GA = 16`） |
| `LR` | 1e-4 | 默认初始学习率（正式训练请传入你在烟测中选定的值） |
| `LR_SCHEDULER_TYPE` | cosine_with_min_lr | 学习率调度策略（`MIN_LR_RATE = 0.1`） |
| `WARMUP_STEPS` | 400 | 学习率线性预热步数 |
| `OPTIM` | adamw_torch | 优化器（`beta1 = 0.9`, `beta2 = 0.95`, `weight_decay = 0.1`） |
| `ROUTER_AUX_LOSS_COEF` | 0.01 | Switch 负载均衡辅助损失权重 |
