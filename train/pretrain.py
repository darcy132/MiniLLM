"""
train/pretrain.py — 预训练脚本

启动方式（多卡）：
    accelerate launch --config_file configs/accelerate_config.yaml train/pretrain.py \
        --data_path   data/pretrain.jsonl \
        --tokenizer   path/to/tokenizer.model \
        --output_dir  checkpoints/pretrain \
        --model_size  100M

启动方式（单卡调试）：
    python train/pretrain.py \
        --data_path   data/pretrain.jsonl \
        --tokenizer   path/to/tokenizer.model \
        --output_dir  checkpoints/pretrain \
        --model_size  tiny
"""

import os
import sys
import logging
import argparse

# 将项目根目录加入 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.config import TrainingConfig, get_config
from model.transformer import MiniLLMForCausalLM
from data.dataset import MiniLLMTokenizer, PretrainDataset, build_dataloader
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
    parser = argparse.ArgumentParser(description="MiniLLM 预训练")

    # 数据
    parser.add_argument("--data_path",      type=str, required=True,  help="训练数据 JSONL 路径")
    parser.add_argument("--eval_data_path", type=str, default=None,   help="验证数据 JSONL 路径（可选）")
    parser.add_argument("--tokenizer",      type=str, required=True,  help="Tokenizer 路径")
    parser.add_argument("--tokenizer_backend", type=str, default="sentencepiece",
                        choices=["sentencepiece", "transformers"])

    # 模型
    parser.add_argument("--model_size", type=str, default="100M",
                        choices=["tiny", "100M", "300M"], help="预设模型规模")

    # 训练
    parser.add_argument("--output_dir",     type=str,   default="checkpoints/pretrain")
    parser.add_argument("--num_epochs",     type=int,   default=3)
    parser.add_argument("--max_steps",      type=int,   default=-1)
    parser.add_argument("--batch_size",     type=int,   default=4,    help="单卡 batch size")
    parser.add_argument("--grad_accum",     type=int,   default=8,    help="梯度累积步数")
    parser.add_argument("--learning_rate",  type=float, default=3e-4)
    parser.add_argument("--max_seq_length", type=int,   default=2048)
    parser.add_argument("--warmup_ratio",   type=float, default=0.03)
    parser.add_argument("--save_steps",     type=int,   default=500)
    parser.add_argument("--eval_steps",     type=int,   default=500)
    parser.add_argument("--logging_steps",  type=int,   default=10)
    parser.add_argument("--num_workers",    type=int,   default=4)

    # WandB
    parser.add_argument("--wandb_project",  type=str, default="MiniLLM")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--no_wandb",       action="store_true", help="禁用 WandB")

    # 断点续训
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    return parser.parse_args()


# =============================================================================
# 主函数
# =============================================================================

def main():
    args = parse_args()

    # ---- 模型配置 ---------------------------------------------------------- #
    model_config = get_config(args.model_size)
    logger.info(f"[Pretrain] 模型规模: {args.model_size}")
    logger.info(f"[Pretrain] 隐层维度: {model_config.hidden_size}, 层数: {model_config.num_hidden_layers}")

    # ---- 训练配置 ---------------------------------------------------------- #
    train_config = TrainingConfig(
        stage                         = "pretrain",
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
        wandb_run_name                = args.wandb_run_name or f"pretrain-{args.model_size}",
        report_to                     = "none" if args.no_wandb else "wandb",
        max_seq_length                = args.max_seq_length,
    )

    # ---- Tokenizer --------------------------------------------------------- #
    tokenizer = MiniLLMTokenizer(
        model_path=args.tokenizer,
        backend=args.tokenizer_backend,
    )
    # 确保 vocab_size 与模型配置一致
    if tokenizer.vocab_size != model_config.vocab_size:
        logger.warning(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) 与模型配置 "
            f"({model_config.vocab_size}) 不匹配，自动更新模型配置。"
        )
        model_config.vocab_size = tokenizer.vocab_size

    # ---- Dataset & DataLoader ---------------------------------------------- #
    train_dataset = PretrainDataset(
        data_path=args.data_path,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        shuffle_buffer=10000,
        seed=42,
    )
    train_loader = build_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,  # IterableDataset 内部已 shuffle
    )

    eval_loader = None
    if args.eval_data_path:
        eval_dataset = PretrainDataset(
            data_path=args.eval_data_path,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            shuffle_buffer=1000,
            seed=0,
        )
        eval_loader = build_dataloader(
            eval_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
        )

    # ---- 模型初始化 -------------------------------------------------------- #
    model = MiniLLMForCausalLM(model_config)
    param_info = model.count_parameters()
    logger.info(
        f"[Pretrain] 模型参数量: "
        f"{param_info['total_params_M']}M total, "
        f"{param_info['trainable_params_M']}M trainable"
    )

    # ---- 训练 -------------------------------------------------------------- #
    trainer = Trainer(
        model=model,
        train_config=train_config,
        model_config=model_config,
        train_loader=train_loader,
        eval_loader=eval_loader,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    trainer.train()

    logger.info("[Pretrain] 训练完成 ✓")


if __name__ == "__main__":
    main()
