"""
train/sft.py — 监督微调（Supervised Fine-Tuning）脚本

从预训练 checkpoint 加载，在 instruction 数据上微调。
核心：只计算 assistant 回复部分的 loss（prompt token 设为 -100）。

启动方式（多卡）：
    accelerate launch --config_file configs/accelerate_config.yaml train/sft.py \
        --pretrain_ckpt  checkpoints/pretrain/checkpoint-5000 \
        --data_path      data/sft_train.jsonl \
        --eval_data_path data/sft_eval.jsonl \
        --tokenizer      path/to/tokenizer.model \
        --output_dir     checkpoints/sft \
        --model_size     100M

启动方式（单卡调试）：
    python train/sft.py \
        --pretrain_ckpt  checkpoints/pretrain/checkpoint-5000 \
        --data_path      data/sft_train.jsonl \
        --tokenizer      path/to/tokenizer.model \
        --output_dir     checkpoints/sft \
        --model_size     tiny
"""

import os
import sys
import logging
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from accelerate import Accelerator

from model.config import TrainingConfig, get_config
from model.transformer import MiniLLMForCausalLM
from data.dataset import MiniLLMTokenizer, SFTDataset, build_dataloader
from utils.trainer import Trainer

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# =============================================================================
# 参数解析
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MiniLLM SFT 微调")

    # 数据
    parser.add_argument("--data_path",      type=str, required=True)
    parser.add_argument("--eval_data_path", type=str, default=None)
    parser.add_argument("--tokenizer",      type=str, required=True)
    parser.add_argument("--tokenizer_backend", type=str, default="sentencepiece",
                        choices=["sentencepiece", "transformers"])

    # 模型
    parser.add_argument("--model_size",     type=str, default="100M",
                        choices=["tiny", "100M", "300M"])
    parser.add_argument("--pretrain_ckpt",  type=str, default=None,
                        help="预训练 checkpoint 路径（None 则从随机初始化开始）")

    # 训练
    parser.add_argument("--output_dir",     type=str,   default="checkpoints/sft")
    parser.add_argument("--num_epochs",     type=int,   default=3)
    parser.add_argument("--max_steps",      type=int,   default=-1)
    parser.add_argument("--batch_size",     type=int,   default=4)
    parser.add_argument("--grad_accum",     type=int,   default=8)
    parser.add_argument("--learning_rate",  type=float, default=2e-5,
                        help="SFT 学习率通常比预训练小一个数量级")
    parser.add_argument("--max_seq_length", type=int,   default=2048)
    parser.add_argument("--warmup_ratio",   type=float, default=0.03)
    parser.add_argument("--save_steps",     type=int,   default=200)
    parser.add_argument("--eval_steps",     type=int,   default=200)
    parser.add_argument("--logging_steps",  type=int,   default=10)
    parser.add_argument("--num_workers",    type=int,   default=4)

    # WandB
    parser.add_argument("--wandb_project",  type=str, default="MiniLLM")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--no_wandb",       action="store_true")

    # 断点续训
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    return parser.parse_args()


# =============================================================================
# Checkpoint 加载工具
# =============================================================================

def load_pretrain_weights(
    model: MiniLLMForCausalLM,
    ckpt_path: str,
    accelerator: Accelerator,
):
    """
    从预训练 checkpoint 加载模型权重。
    使用 accelerator.load_state 保证 DeepSpeed / ZeRO 下正确加载。
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"预训练 checkpoint 不存在: {ckpt_path}")

    # accelerator.load_state 会自动处理分片权重的拼接
    accelerator.load_state(ckpt_path)
    logger.info(f"[SFT] 成功加载预训练权重: {ckpt_path}")


# =============================================================================
# 主函数
# =============================================================================

def main():
    args = parse_args()

    # ---- 模型配置 ---------------------------------------------------------- #
    model_config = get_config(args.model_size)
    logger.info(f"[SFT] 模型规模: {args.model_size}")

    # ---- 训练配置 ---------------------------------------------------------- #
    train_config = TrainingConfig(
        stage                         = "sft",
        output_dir                    = args.output_dir,
        num_train_epochs              = args.num_epochs,
        max_steps                     = args.max_steps,
        per_device_train_batch_size   = args.batch_size,
        gradient_accumulation_steps   = args.grad_accum,
        learning_rate                 = args.learning_rate,
        warmup_ratio                  = args.warmup_ratio,
        save_steps                    = args.save_steps,
        eval_steps                    = args.eval_steps,
        logging_steps                 = args.logging_steps,
        dataloader_num_workers        = args.num_workers,
        wandb_project                 = args.wandb_project,
        wandb_run_name                = args.wandb_run_name or f"sft-{args.model_size}",
        report_to                     = "none" if args.no_wandb else "wandb",
        max_seq_length                = args.max_seq_length,
    )

    # ---- Tokenizer --------------------------------------------------------- #
    tokenizer = MiniLLMTokenizer(
        model_path=args.tokenizer,
        backend=args.tokenizer_backend,
    )
    if tokenizer.vocab_size != model_config.vocab_size:
        logger.warning(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) 与模型配置 "
            f"({model_config.vocab_size}) 不匹配，自动更新。"
        )
        model_config.vocab_size = tokenizer.vocab_size

    # ---- Dataset & DataLoader ---------------------------------------------- #
    train_dataset = SFTDataset(
        data_path=args.data_path,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
    )
    train_loader = build_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
    )

    eval_loader = None
    if args.eval_data_path:
        eval_dataset = SFTDataset(
            data_path=args.eval_data_path,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
        )
        eval_loader = build_dataloader(
            eval_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
        )

    logger.info(f"[SFT] 训练集: {len(train_dataset)} 条")
    if eval_loader:
        logger.info(f"[SFT] 验证集: {len(eval_dataset)} 条")

    # ---- 模型初始化 -------------------------------------------------------- #
    model = MiniLLMForCausalLM(model_config)

    # ---- Trainer（在 prepare 之前加载预训练权重）--------------------------- #
    # 注意：pretrain_ckpt 的加载通过 resume_from_checkpoint 机制实现，
    # Trainer 内部会在 accelerator.prepare 之后调用 load_state。
    trainer = Trainer(
        model=model,
        train_config=train_config,
        model_config=model_config,
        train_loader=train_loader,
        eval_loader=eval_loader,
        resume_from_checkpoint=args.pretrain_ckpt or args.resume_from_checkpoint,
    )

    param_info = model.count_parameters()
    logger.info(
        f"[SFT] 模型参数量: "
        f"{param_info['total_params_M']}M total, "
        f"{param_info['trainable_params_M']}M trainable"
    )

    # ---- 训练 -------------------------------------------------------------- #
    trainer.train()

    logger.info("[SFT] 微调完成 ✓")
    logger.info(f"[SFT] checkpoint 保存至: {args.output_dir}")


if __name__ == "__main__":
    main()
