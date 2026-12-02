# 默认模型架构与训练配置（华为昇腾版）

本文档列出默认预训练脚本 `scripts/pretrain_model.sh` 中的模型架构与训练超参数细节。默认实验只需在命令行传入在烟测中选定的学习率即可启动，无需修改下述默认配置；若参与加分实验或需要深入排查，可参考此处的参数说明。

## 1. 模型架构配置

默认模型为约 357M 总参数（约 110M 激活参数）的 MoE 架构，参数配置如下：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `NUM_LAYERS` | 20 | Transformer 层数 |
| `HIDDEN_SIZE` | 768 | 隐藏层维度 |
| `NUM_ATTN_HEADS` | 12 | 注意力 Query 头数（`head_dim = 64`） |
| `NUM_QUERY_GROUPS` | 4 | GQA Key/Value 头数 |
| `MOE_INTERMEDIATE_SIZE` | 384 | 单个路由专家的 SwiGLU 中间层维度 |
| `NUM_EXPERTS` | 16 | 每层路由专家数量 |
| `MOE_TOPK` | 2 | 每个 token 激活的路由专家数（Softmax Top-2，归一化权重） |
| `N_SHARED_EXPERTS` | 1 | 每层共享专家数（带 Sigmoid 门控，`I = 384`） |
| `BATCH_LENGTH` | 4096 | 序列长度（启用 EOD 跨文档注意力隔离与位置编码重置） |
| `PADDED_VOCAB_SIZE` | 32128 | 词表大小（词嵌入与输出层权重共享） |
| `position-embedding-type` | rope | 旋转位置编码（`rotary-base = 10000`） |
| `normalization` | RMSNorm | 归一化方式（`eps = 1e-6`） |

## 2. 训练配置

默认正式训练配置如下（4 卡纯数据并行 `DP = 4`）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TRAIN_ITERS` | 14305 | 总训练步数（约 30.0B tokens） |
| `GBS` | 512 | 全局批大小（每步 2,097,152 tokens） |
| `BATCH_SIZE_PER_DEVICE` | 8 | 单卡 micro-batch size（梯度累积 `GAS = 16`） |
| `LR` | 1e-4 | 默认初始学习率（正式训练请传入你在烟测中选定的值） |
| `MIN_LR_RATIO` | 0.1 | 余弦衰减终止学习率比例（`MIN_LR = 0.1 * LR`） |
| `LR_DECAY_STYLE` | cosine | 学习率调度策略 |
| `LR_WARMUP_ITERS` | 400 | 学习率线性预热步数 |
| `WEIGHT_DECAY` | 0.1 | AdamW 权重衰减（`beta1 = 0.9`, `beta2 = 0.95`） |
| `MOE_AUX_LOSS_COEFF` | 0.01 | Switch 负载均衡辅助损失权重 |
