# MiniLLM

从零实现完整的大语言模型训练 pipeline，覆盖架构设计、预训练、SFT、DPO 对齐。

## 技术栈

| 模块 | 技术 |
|------|------|
| 位置编码 | RoPE（支持 Linear / YaRN 长上下文扩展） |
| 注意力机制 | GQA + Flash Attention + Sliding Window Attention |
| 前馈网络 | Sparse MoE（Top-K routing + Load Balancing Loss）+ SwiGLU |
| 归一化 | RMSNorm（Pre-Norm 结构） |
| 训练对齐 | DPO（Direct Preference Optimization） |
| 多卡训练 | DeepSpeed ZeRO-2 / ZeRO-3 via Accelerate |
| 日志 | WandB（全阶段统一记录） |
| 量化 | AbsMax INT8（手动） + bitsandbytes INT4/INT8 |

## 项目结构

```
MiniLLM/
├── model/
│   ├── config.py        # 模型与训练超参配置，预设 tiny / 100M / 300M
│   ├── rope.py          # RoPE 旋转位置编码
│   ├── attention.py     # GQA + Flash Attention + Sliding Window
│   ├── moe.py           # Sparse MoE + Router + Load Balancing Loss
│   └── transformer.py   # 完整 Decoder-Only 模型
├── train/
│   ├── pretrain.py      # 预训练脚本
│   ├── sft.py           # 监督微调脚本
│   └── dpo.py           # DPO 对齐脚本
├── data/
│   └── dataset.py       # Tokenizer + Token Packing + SFT/DPO Dataset
├── utils/
│   ├── trainer.py       # 通用训练循环 + DPOTrainer + WandB + Checkpoint
│   └── quantization.py  # INT8 / INT4 量化工具 + 量化对比
├── eval/
│   └── perplexity.py    # 滑动窗口 PPL 评估 + 量化对比评估
├── configs/
│   ├── accelerate_config.yaml
│   ├── deepspeed_zero2.json
│   └── deepspeed_zero3.json
└── requirements.txt
```

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 1. 预训练

```bash
# 多卡（8 GPU）
accelerate launch --config_file configs/accelerate_config.yaml train/pretrain.py \
    --data_path   data/pretrain.jsonl \
    --tokenizer   path/to/tokenizer.model \
    --output_dir  checkpoints/pretrain \
    --model_size  100M \
    --batch_size  4 \
    --grad_accum  8

# 单卡调试
python train/pretrain.py \
    --data_path  data/pretrain.jsonl \
    --tokenizer  path/to/tokenizer.model \
    --output_dir checkpoints/pretrain \
    --model_size tiny
```

### 2. SFT 微调

```bash
accelerate launch --config_file configs/accelerate_config.yaml train/sft.py \
    --pretrain_ckpt  checkpoints/pretrain/checkpoint-5000 \
    --data_path      data/sft_train.jsonl \
    --tokenizer      path/to/tokenizer.model \
    --output_dir     checkpoints/sft \
    --model_size     100M \
    --learning_rate  2e-5
```

### 3. DPO 对齐

```bash
accelerate launch --config_file configs/accelerate_config.yaml train/dpo.py \
    --sft_ckpt    checkpoints/sft/checkpoint-1000 \
    --data_path   data/dpo_train.jsonl \
    --tokenizer   path/to/tokenizer.model \
    --output_dir  checkpoints/dpo \
    --model_size  100M \
    --beta        0.1
```

### 4. 评估 PPL

```bash
# 标准 PPL
python eval/perplexity.py \
    --ckpt_path  checkpoints/sft/checkpoint-1000 \
    --data_path  data/eval.jsonl \
    --tokenizer  path/to/tokenizer.model \
    --model_size 100M

# 量化前后对比
python eval/perplexity.py \
    --ckpt_path     checkpoints/sft/checkpoint-1000 \
    --data_path     data/eval.jsonl \
    --tokenizer     path/to/tokenizer.model \
    --model_size    100M \
    --compare_quant
```

## 数据格式

**预训练**（JSONL，每行一个文本）：
```json
{"text": "这是一段训练文本..."}
```

**SFT**（Alpaca 格式 或 对话格式）：
```json
{"instruction": "解释量子纠缠", "input": "", "output": "量子纠缠是..."}
{"user": "解释量子纠缠", "assistant": "量子纠缠是...", "system": "你是一个助手"}
```

**DPO**：
```json
{"prompt": "推荐一本好书", "chosen": "《三体》是...", "rejected": "我不知道"}
```

## 模型规模

| 规模 | 层数 | 隐层 | Q 头 | KV 头 | Expert | Flash Attn | SWA |
|------|------|------|------|-------|--------|------------|-----|
| tiny | 4 | 256 | 4 | 2 | 4 | ✗ | ✗ |
| 100M | 12 | 768 | 12 | 4 | 8 | ✓ | ✗ |
| 300M | 24 | 1024 | 16 | 4 | 8 | ✓ | ✓ |

## WandB 指标

| 阶段 | 指标 |
|------|------|
| Pretrain / SFT | `train/loss`, `train/lm_loss`, `train/router_loss`, `train/perplexity`, `train/learning_rate`, `train/grad_norm`, `train/tokens_per_second`, `eval/loss`, `eval/perplexity` |
| DPO | 上述基础指标 + `train/reward_chosen`, `train/reward_rejected`, `train/reward_accuracy`, `train/reward_margin` |
