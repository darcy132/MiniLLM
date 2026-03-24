"""
train/dpo.py — DPO（Direct Preference Optimization）对齐脚本

从 SFT checkpoint 加载 policy model 和 reference model，
在偏好数据上执行 DPO 训练，无需 reward model 和 PPO。

DPO Loss：
    L = -E[log σ(β * (log π(y_w|x) - log π_ref(y_w|x))
                  - β * (log π(y_l|x) - log π_ref(y_l|x)))]

启动方式（多卡）：
    accelerate launch --config_file configs/accelerate_config.yaml train/dpo.py \
        --sft_ckpt        checkpoints/sft/checkpoint-1000 \
        --data_path       data/dpo_train.jsonl \
        --eval_data_path  data/dpo_eval.jsonl \
        --tokenizer       path/to/tokenizer.model \
        --output_dir      checkpoints/dpo \
        --model_size      100M \
        --beta            0.1

启动方式（单卡调试）：
    python train/dpo.py \
        --sft_ckpt    checkpoints/sft/checkpoint-1000 \
        --data_path   data/dpo_train.jsonl \
        --tokenizer   path/to/tokenizer.model \
        --output_dir  checkpoints/dpo \
        --model_size  tiny
"""

import os
import sys
import logging
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from model.config import TrainingConfig, get_config
from model.transformer import MiniLLMForCausalLM
from data.dataset import MiniLLMTokenizer, DPODataset, build_dataloader
from utils.trainer import DPOTrainer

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
    parser = argparse.ArgumentParser(description="MiniLLM DPO 对齐训练")

    # 数据
    parser.add_argument("--data_path",      type=str, required=True,
                        help="DPO 训练数据 JSONL，含 prompt/chosen/rejected 字段")
    parser.add_argument("--eval_data_path", type=str, default=None)
    parser.add_argument("--tokenizer",      type=str, required=True)
    parser.add_argument("--tokenizer_backend", type=str, default="sentencepiece",
                        choices=["sentencepiece", "transformers"])

    # 模型
    parser.add_argument("--model_size",  type=str, default="100M",
                        choices=["tiny", "100M", "300M"])
    parser.add_argument("--sft_ckpt",    type=str, required=True,
                        help="SFT checkpoint 路径，同时用于初始化 policy 和 reference model")

    # 训练
    parser.add_argument("--output_dir",     type=str,   default="checkpoints/dpo")
    parser.add_argument("--num_epochs",     type=int,   default=1,
                        help="DPO 通常只训练 1~3 个 epoch，防止过拟合")
    parser.add_argument("--max_steps",      type=int,   default=-1)
    parser.add_argument("--batch_size",     type=int,   default=2,
                        help="DPO 每条样本包含 chosen+rejected 两路，显存占用是 SFT 的 2 倍")
    parser.add_argument("--grad_accum",     type=int,   default=16)
    parser.add_argument("--learning_rate",  type=float, default=5e-7,
                        help="DPO 学习率极小，通常在 1e-7 ~ 5e-6 范围")
    parser.add_argument("--beta",           type=float, default=0.1,
                        help="DPO KL 惩罚系数 β，控制偏离 ref model 的程度")
    parser.add_argument("--max_seq_length", type=int,   default=2048)
    parser.add_argument("--warmup_ratio",   type=float, default=0.1,
                        help="DPO warmup 比例通常比预训练更大")
    parser.add_argument("--save_steps",     type=int,   default=100)
    parser.add_argument("--eval_steps",     type=int,   default=100)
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
# 主函数
# =============================================================================

def main():
    args = parse_args()

    # ---- 模型配置 ---------------------------------------------------------- #
    model_config = get_config(args.model_size)
    logger.info(f"[DPO] 模型规模: {args.model_size}")
    logger.info(f"[DPO] beta={args.beta}, lr={args.learning_rate}")

    # ---- 训练配置 ---------------------------------------------------------- #
    train_config = TrainingConfig(
        stage                         = "dpo",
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
        wandb_run_name                = args.wandb_run_name or f"dpo-{args.model_size}-beta{args.beta}",
        report_to                     = "none" if args.no_wandb else "wandb",
        max_seq_length                = args.max_seq_length,
        dpo_beta                      = args.beta,
    )

    # ---- Tokenizer --------------------------------------------------------- #
    tokenizer = MiniLLMTokenizer(
        model_path=args.tokenizer,
        backend=args.tokenizer_backend,
    )
    if tokenizer.vocab_size != model_config.vocab_size:
        model_config.vocab_size = tokenizer.vocab_size

    # ---- Dataset & DataLoader ---------------------------------------------- #
    train_dataset = DPODataset(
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
        eval_dataset = DPODataset(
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

    logger.info(f"[DPO] 训练集: {len(train_dataset)} 条偏好对")

    # ---- Policy Model（从 SFT checkpoint 加载）----------------------------- #
    # 注意：policy model 和 reference model 结构完全相同，权重来源相同（SFT ckpt），
    # 训练过程中只有 policy model 的权重被更新，ref model 保持冻结。
    logger.info(f"[DPO] 加载 policy model: {args.sft_ckpt}")
    policy_model = MiniLLMForCausalLM(model_config)

    # ---- Reference Model（冻结，权重与 policy 相同的起始点）---------------- #
    # 两个模型独立实例化，避免权重共享
    logger.info(f"[DPO] 加载 reference model（冻结）: {args.sft_ckpt}")
    ref_model = MiniLLMForCausalLM(model_config)

    # ---- 显存提示 ---------------------------------------------------------- #
    param_info = policy_model.count_parameters()
    logger.info(
        f"[DPO] 单个模型参数量: {param_info['total_params_M']}M"
        f"（policy + ref = {param_info['total_params_M'] * 2:.1f}M 显存）"
    )
    logger.info(
        "[DPO] 提示：如显存不足，可将 ref model 换为 4bit 量化版本，"
        "或使用 DeepSpeed ZeRO-3 offload。"
    )

    # ---- DPO Trainer ------------------------------------------------------- #
    # DPOTrainer 继承 Trainer，内部会：
    #   1. 通过 resume_from_checkpoint 加载 SFT 权重到 policy model
    #   2. 复制 policy model 权重到 ref model（在 accelerator.prepare 之前）
    #   3. 冻结 ref model
    trainer = DPOTrainer(
        model=policy_model,
        ref_model=ref_model,
        train_config=train_config,
        model_config=model_config,
        train_loader=train_loader,
        eval_loader=eval_loader,
        resume_from_checkpoint=args.sft_ckpt,
    )

    # ---- 将 SFT 权重也同步到 ref model ------------------------------------- #
    # 在 Trainer.__init__ 调用 accelerator.prepare 之后，
    # ref model 已在正确 device 上，此时同步权重
    _sync_ref_model_weights(trainer)

    # ---- 训练 -------------------------------------------------------------- #
    trainer.train()

    logger.info("[DPO] 对齐训练完成 ✓")
    logger.info(f"[DPO] checkpoint 保存至: {args.output_dir}")


def _sync_ref_model_weights(trainer: DPOTrainer):
    """
    将 policy model 当前权重（已从 SFT ckpt 加载）深拷贝到 ref model。
    必须在 accelerator.prepare 之后调用（保证两个模型都在同一 device 上）。
    """
    # 获取 unwrapped policy model（剥离 DeepSpeed / DDP 封装）
    policy = trainer.accelerator.unwrap_model(trainer.model)
    ref    = trainer.accelerator.unwrap_model(trainer.ref_model)

    # 深拷贝权重
    ref.load_state_dict(policy.state_dict())

    # 确保 ref model 完全冻结
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()

    logger.info("[DPO] ref model 权重已与 policy model 同步并冻结 ✓")


if __name__ == "__main__":
    main()
