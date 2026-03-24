"""
MiniLLM Trainer — 通用训练循环
覆盖：预训练 / SFT / DPO 三个阶段的共用逻辑

设计原则：
  - 通过 Accelerate 封装多卡 / DeepSpeed，对上层训练脚本透明
  - WandB 全阶段统一记录，指标按 stage 分组
  - Gradient Checkpointing / Gradient Clipping / LR Schedule 统一管理
  - 支持断点续训（checkpoint save/resume）
"""

import os
import math
import time
import logging
from typing import Optional, Dict, Any, Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from accelerate import Accelerator
from accelerate.utils import DeepSpeedPlugin

import wandb

from model.config import ModelConfig, TrainingConfig
from model.transformer import MiniLLMForCausalLM

logger = logging.getLogger(__name__)


# =============================================================================
# LR Scheduler
# =============================================================================

def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    """
    Cosine decay with linear warmup。

    - [0, warmup_steps)：从 0 线性增长到 peak_lr
    - [warmup_steps, total_steps]：cosine decay 到 min_lr_ratio * peak_lr

    Args:
        min_lr_ratio: 最终 LR / 初始 LR 的比例，默认 0.1
    """
    def lr_lambda(current_step: int) -> float:
        # Warmup 阶段
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))

        # Cosine decay 阶段
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        # 映射到 [min_lr_ratio, 1.0]
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return LambdaLR(optimizer, lr_lambda)


# =============================================================================
# Checkpoint 管理
# =============================================================================

class CheckpointManager:
    """
    管理模型 checkpoint 的保存与加载。
    保留最近 N 个 checkpoint，自动清理旧的。
    """

    def __init__(self, output_dir: str, save_total_limit: int = 3):
        self.output_dir = output_dir
        self.save_total_limit = save_total_limit
        self._saved: list = []  # 保存的 checkpoint 路径列表（按时间顺序）
        os.makedirs(output_dir, exist_ok=True)

    def save(
        self,
        accelerator: Accelerator,
        model: nn.Module,
        step: int,
        metric: Optional[float] = None,
    ) -> str:
        """
        保存 checkpoint。
        使用 accelerator.save_state 保证多卡下只有 main process 写文件。

        Returns:
            checkpoint 路径
        """
        tag = f"checkpoint-{step}"
        ckpt_dir = os.path.join(self.output_dir, tag)

        # accelerator.save_state 会处理 DeepSpeed / FSDP 的分片保存
        accelerator.save_state(ckpt_dir)

        # 记录保存的路径
        self._saved.append(ckpt_dir)

        # 清理超出限制的旧 checkpoint
        while len(self._saved) > self.save_total_limit:
            old_ckpt = self._saved.pop(0)
            if accelerator.is_main_process and os.path.exists(old_ckpt):
                import shutil
                shutil.rmtree(old_ckpt)
                logger.info(f"[Checkpoint] 删除旧 checkpoint: {old_ckpt}")

        if accelerator.is_main_process:
            logger.info(f"[Checkpoint] 已保存 step={step} -> {ckpt_dir}")

        return ckpt_dir

    def resume(self, accelerator: Accelerator, resume_from: str):
        """从指定 checkpoint 恢复训练状态。"""
        accelerator.load_state(resume_from)
        logger.info(f"[Checkpoint] 从 {resume_from} 恢复训练")


# =============================================================================
# WandB Logger
# =============================================================================

class WandBLogger:
    """
    统一的 WandB 日志封装。
    只在 main process 执行 wandb 操作，避免多卡重复写入。
    """

    def __init__(
        self,
        config: TrainingConfig,
        model_config: ModelConfig,
        accelerator: Accelerator,
        run_name: Optional[str] = None,
    ):
        self.enabled = (
            config.report_to == "wandb" and accelerator.is_main_process
        )
        self.accelerator = accelerator
        self._step = 0

        if self.enabled:
            run_name = run_name or f"{config.stage}-{config.wandb_project}-step{0}"
            wandb.init(
                project=config.wandb_project,
                name=run_name,
                config={
                    # 模型超参
                    "model/hidden_size":        model_config.hidden_size,
                    "model/num_layers":         model_config.num_hidden_layers,
                    "model/num_heads":          model_config.num_attention_heads,
                    "model/num_kv_heads":       model_config.num_key_value_heads,
                    "model/num_experts":        model_config.num_experts,
                    "model/use_moe":            model_config.use_moe,
                    "model/use_flash_attn":     model_config.use_flash_attention,
                    "model/use_sliding_window": model_config.use_sliding_window,
                    # 训练超参
                    "train/stage":              config.stage,
                    "train/lr":                 config.learning_rate,
                    "train/batch_size":         config.per_device_train_batch_size,
                    "train/grad_accum_steps":   config.gradient_accumulation_steps,
                    "train/warmup_ratio":       config.warmup_ratio,
                    "train/bf16":               config.bf16,
                },
                resume="allow",
            )
            logger.info(f"[WandB] 初始化完成，project={config.wandb_project}, run={run_name}")

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """记录指标。非 main process 直接返回。"""
        if not self.enabled:
            return
        step = step if step is not None else self._step
        wandb.log(metrics, step=step)

    def log_summary(self, metrics: Dict[str, Any]):
        """记录 summary（训练结束时的汇总指标）。"""
        if not self.enabled:
            return
        for k, v in metrics.items():
            wandb.run.summary[k] = v

    def finish(self):
        if self.enabled:
            wandb.finish()

    def increment_step(self):
        self._step += 1


# =============================================================================
# 核心 Trainer
# =============================================================================

class Trainer:
    """
    MiniLLM 通用训练器。

    三个阶段共用同一个 Trainer，通过 stage 参数区分：
      - "pretrain"：标准 CLM loss
      - "sft"：同 pretrain，但 labels 已在 dataset 中 mask 了 prompt 部分
      - "dpo"：由 DPOTrainer 继承并重写 compute_loss

    用法：
        trainer = Trainer(model, train_config, model_config, train_loader, eval_loader)
        trainer.train()
    """

    def __init__(
        self,
        model: MiniLLMForCausalLM,
        train_config: TrainingConfig,
        model_config: ModelConfig,
        train_loader: DataLoader,
        eval_loader: Optional[DataLoader] = None,
        resume_from_checkpoint: Optional[str] = None,
    ):
        self.train_config = train_config
        self.model_config = model_config
        self.resume_from_checkpoint = resume_from_checkpoint

        # ---- Accelerator（封装多卡 / DeepSpeed）---------------------------- #
        self.accelerator = self._build_accelerator()

        # ---- Gradient Checkpointing --------------------------------------- #
        if train_config.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        # ---- Optimizer ----------------------------------------------------- #
        self.optimizer = self._build_optimizer(model)

        # ---- 计算总训练步数 ------------------------------------------------- #
        self.num_update_steps_per_epoch = math.ceil(
            len(train_loader) / train_config.gradient_accumulation_steps
        )
        if train_config.max_steps > 0:
            self.total_steps = train_config.max_steps
            self.num_epochs = math.ceil(
                self.total_steps / self.num_update_steps_per_epoch
            )
        else:
            self.total_steps = self.num_update_steps_per_epoch * train_config.num_train_epochs
            self.num_epochs = train_config.num_train_epochs

        self.num_warmup_steps = int(self.total_steps * train_config.warmup_ratio)

        # ---- LR Scheduler -------------------------------------------------- #
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.num_warmup_steps,
            num_training_steps=self.total_steps,
            min_lr_ratio=train_config.min_lr_ratio,
        )

        # ---- Accelerate prepare（封装模型、优化器、DataLoader）-------------- #
        (
            self.model,
            self.optimizer,
            self.train_loader,
            self.eval_loader,
            self.scheduler,
        ) = self.accelerator.prepare(
            model,
            self.optimizer,
            train_loader,
            eval_loader,
            self.scheduler,
        )

        # ---- WandB --------------------------------------------------------- #
        self.wb = WandBLogger(
            config=train_config,
            model_config=model_config,
            accelerator=self.accelerator,
            run_name=train_config.wandb_run_name,
        )

        # ---- Checkpoint 管理 ----------------------------------------------- #
        self.ckpt_manager = CheckpointManager(
            output_dir=train_config.output_dir,
            save_total_limit=train_config.save_total_limit,
        )

        # ---- 全局状态 ------------------------------------------------------- #
        self.global_step = 0
        self.epoch = 0

    # ------------------------------------------------------------------ #
    # 构建辅助组件
    # ------------------------------------------------------------------ #

    def _build_accelerator(self) -> Accelerator:
        """
        根据训练配置构建 Accelerator。
        DeepSpeed 配置通过 accelerate config 文件指定，此处做基础设置。
        """
        kwargs = {}

        # 混合精度
        if self.train_config.bf16:
            kwargs["mixed_precision"] = "bf16"
        elif self.train_config.fp16:
            kwargs["mixed_precision"] = "fp16"

        # 日志后端（WandB 由我们手动管理，accelerate 不介入）
        kwargs["log_with"] = None

        # gradient_accumulation_steps 告知 accelerator 何时同步梯度
        kwargs["gradient_accumulation_steps"] = (
            self.train_config.gradient_accumulation_steps
        )

        return Accelerator(**kwargs)

    def _build_optimizer(self, model: nn.Module) -> AdamW:
        """
        构建 AdamW 优化器，对 bias 和 LayerNorm 权重不做 weight decay。
        这是标准的 decoupled weight decay 实践。
        """
        # 分组：不需要 weight decay 的参数
        no_decay = {"bias", "weight", "norm"}  # RMSNorm.weight 也不做 decay

        param_groups = [
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": self.train_config.weight_decay,
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": 0.0,
            },
        ]

        return AdamW(
            param_groups,
            lr=self.train_config.learning_rate,
            betas=(self.train_config.adam_beta1, self.train_config.adam_beta2),
            eps=self.train_config.adam_epsilon,
            fused=torch.cuda.is_available(),  # PyTorch 2.0+ fused AdamW
        )

    # ------------------------------------------------------------------ #
    # Loss 计算（可被子类重写，DPO 时覆盖）
    # ------------------------------------------------------------------ #

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        标准 CLM loss 计算（pretrain / sft 共用）。

        batch 必须包含：
          - input_ids:      [batch, seq_len]
          - attention_mask: [batch, seq_len]
          - labels:         [batch, seq_len]，prompt 部分为 -100

        Returns:
            dict，包含 loss、lm_loss、router_loss 等，方便 WandB 分开记录
        """
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        return outputs

    # ------------------------------------------------------------------ #
    # 训练主循环
    # ------------------------------------------------------------------ #

    def train(self):
        """主训练入口。"""
        cfg = self.train_config
        accelerator = self.accelerator

        # 断点续训
        if self.resume_from_checkpoint:
            self.ckpt_manager.resume(accelerator, self.resume_from_checkpoint)

        if accelerator.is_main_process:
            logger.info("=" * 60)
            logger.info(f"  Stage:         {cfg.stage}")
            logger.info(f"  Total steps:   {self.total_steps}")
            logger.info(f"  Warmup steps:  {self.num_warmup_steps}")
            logger.info(f"  Num epochs:    {self.num_epochs}")
            logger.info(f"  Num GPUs:      {accelerator.num_processes}")
            logger.info("=" * 60)

        self.model.train()
        step_loss_accum = 0.0
        t0 = time.time()

        for epoch in range(self.num_epochs):
            self.epoch = epoch

            for step, batch in enumerate(self.train_loader):

                # ---- 前向 + 反向（在 accumulate context 中）---------------- #
                with accelerator.accumulate(self.model):
                    outputs = self.compute_loss(batch)
                    loss = outputs["loss"]

                    accelerator.backward(loss)

                    # Gradient Clipping（accelerator 封装，兼容 DeepSpeed）
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(
                            self.model.parameters(),
                            cfg.max_grad_norm,
                        )

                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                # ---- 仅在梯度同步后（每 grad_accum 步）更新全局 step ------- #
                if accelerator.sync_gradients:
                    self.global_step += 1
                    self.wb.increment_step()

                    # 累积 loss 用于 logging
                    step_loss_accum += loss.detach().float()

                    # ---- Logging ------------------------------------------ #
                    if self.global_step % cfg.logging_steps == 0:
                        self._log_training_step(
                            outputs=outputs,
                            step_loss_accum=step_loss_accum,
                            t0=t0,
                        )
                        step_loss_accum = 0.0
                        t0 = time.time()

                    # ---- Evaluation --------------------------------------- #
                    if (
                        self.eval_loader is not None
                        and self.global_step % cfg.eval_steps == 0
                    ):
                        self._run_evaluation()
                        self.model.train()

                    # ---- Checkpoint --------------------------------------- #
                    if self.global_step % cfg.save_steps == 0:
                        self.ckpt_manager.save(
                            accelerator=accelerator,
                            model=self.model,
                            step=self.global_step,
                        )

                    # ---- 提前结束（max_steps）------------------------------ #
                    if cfg.max_steps > 0 and self.global_step >= cfg.max_steps:
                        break

            if cfg.max_steps > 0 and self.global_step >= cfg.max_steps:
                break

        # ---- 训练结束，保存最终 checkpoint --------------------------------- #
        self.ckpt_manager.save(
            accelerator=accelerator,
            model=self.model,
            step=self.global_step,
        )
        self.wb.log_summary({
            "final_step": self.global_step,
            "final_epoch": self.epoch,
        })
        self.wb.finish()

        if accelerator.is_main_process:
            logger.info(f"[Train] 训练完成，total_steps={self.global_step}")

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #

    def _log_training_step(
        self,
        outputs: Dict[str, Any],
        step_loss_accum: float,
        t0: float,
    ):
        """记录单步训练指标到 WandB。"""
        cfg = self.train_config
        accelerator = self.accelerator

        # 跨卡同步 loss
        avg_loss = accelerator.gather(
            outputs["loss"].detach()
        ).mean().item()

        lm_loss = (
            outputs["lm_loss"].detach().item()
            if outputs.get("lm_loss") is not None
            else avg_loss
        )
        router_loss = (
            outputs["router_loss"].detach().item()
            if outputs.get("router_loss") is not None
            else 0.0
        )

        # 当前 LR
        current_lr = self.scheduler.get_last_lr()[0]

        # Tokens per second（粗估）
        elapsed = time.time() - t0
        tokens_per_sec = (
            cfg.logging_steps
            * cfg.per_device_train_batch_size
            * cfg.gradient_accumulation_steps
            * accelerator.num_processes
            / max(elapsed, 1e-6)
        )

        # Perplexity
        try:
            ppl = math.exp(lm_loss)
        except OverflowError:
            ppl = float("inf")

        metrics = {
            f"train/loss":             avg_loss,
            f"train/lm_loss":          lm_loss,
            f"train/router_loss":      router_loss,
            f"train/perplexity":       ppl,
            f"train/learning_rate":    current_lr,
            f"train/tokens_per_second": tokens_per_sec,
            f"train/epoch":            self.epoch,
        }

        # Gradient norm（从 accelerator 获取）
        if hasattr(self, "_last_grad_norm"):
            metrics["train/grad_norm"] = self._last_grad_norm

        self.wb.log(metrics, step=self.global_step)

        if accelerator.is_main_process:
            logger.info(
                f"step={self.global_step:6d} | "
                f"loss={avg_loss:.4f} | "
                f"ppl={ppl:.2f} | "
                f"lr={current_lr:.2e} | "
                f"tok/s={tokens_per_sec:.0f}"
            )

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _run_evaluation(self):
        """在 eval_loader 上计算 eval loss 和 perplexity。"""
        self.model.eval()
        total_loss = 0.0
        total_steps = 0

        for batch in self.eval_loader:
            outputs = self.compute_loss(batch)
            loss = self.accelerator.gather(outputs["loss"].detach()).mean()
            total_loss += loss.item()
            total_steps += 1

        avg_loss = total_loss / max(total_steps, 1)
        try:
            ppl = math.exp(avg_loss)
        except OverflowError:
            ppl = float("inf")

        self.wb.log(
            {
                "eval/loss":       avg_loss,
                "eval/perplexity": ppl,
            },
            step=self.global_step,
        )

        if self.accelerator.is_main_process:
            logger.info(
                f"[Eval] step={self.global_step} | "
                f"eval_loss={avg_loss:.4f} | eval_ppl={ppl:.2f}"
            )


# =============================================================================
# DPO Trainer（继承 Trainer，重写 compute_loss）
# =============================================================================

class DPOTrainer(Trainer):
    """
    DPO（Direct Preference Optimization）训练器。

    继承 Trainer，仅重写 compute_loss。
    额外需要：
      - ref_model：冻结的参考模型（SFT checkpoint）
      - batch 包含 chosen 和 rejected 两路数据

    DPO Loss：
        L = -E[log σ(β * (log π(y_w|x) - log π_ref(y_w|x))
                      - β * (log π(y_l|x) - log π_ref(y_l|x)))]

    参考：https://arxiv.org/abs/2305.18290
    """

    def __init__(
        self,
        model: MiniLLMForCausalLM,
        ref_model: MiniLLMForCausalLM,
        train_config: TrainingConfig,
        model_config: ModelConfig,
        train_loader: DataLoader,
        eval_loader: Optional[DataLoader] = None,
        resume_from_checkpoint: Optional[str] = None,
    ):
        super().__init__(
            model=model,
            train_config=train_config,
            model_config=model_config,
            train_loader=train_loader,
            eval_loader=eval_loader,
            resume_from_checkpoint=resume_from_checkpoint,
        )

        # ref_model 冻结，不参与梯度
        self.ref_model = ref_model
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        self.ref_model = self.accelerator.prepare(self.ref_model)
        self.ref_model.eval()

        self.beta = train_config.dpo_beta

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        batch 必须包含：
          - chosen_input_ids:       [batch, seq_len]
          - chosen_attention_mask:  [batch, seq_len]
          - chosen_labels:          [batch, seq_len]（prompt 部分为 -100）
          - rejected_input_ids:     [batch, seq_len]
          - rejected_attention_mask:[batch, seq_len]
          - rejected_labels:        [batch, seq_len]
        """
        # ---- Policy model log probs --------------------------------------- #
        chosen_log_probs = self._get_sequence_log_probs(
            self.model,
            batch["chosen_input_ids"],
            batch["chosen_attention_mask"],
            batch["chosen_labels"],
        )
        rejected_log_probs = self._get_sequence_log_probs(
            self.model,
            batch["rejected_input_ids"],
            batch["rejected_attention_mask"],
            batch["rejected_labels"],
        )

        # ---- Reference model log probs（no grad）-------------------------- #
        with torch.no_grad():
            ref_chosen_log_probs = self._get_sequence_log_probs(
                self.ref_model,
                batch["chosen_input_ids"],
                batch["chosen_attention_mask"],
                batch["chosen_labels"],
            )
            ref_rejected_log_probs = self._get_sequence_log_probs(
                self.ref_model,
                batch["rejected_input_ids"],
                batch["rejected_attention_mask"],
                batch["rejected_labels"],
            )

        # ---- DPO Loss ------------------------------------------------------ #
        # reward = log π(y|x) - log π_ref(y|x)
        chosen_reward  = self.beta * (chosen_log_probs  - ref_chosen_log_probs)
        rejected_reward = self.beta * (rejected_log_probs - ref_rejected_log_probs)

        # L = -log σ(reward_w - reward_l)
        dpo_loss = -torch.nn.functional.logsigmoid(
            chosen_reward - rejected_reward
        ).mean()

        # ---- 辅助指标（用于 WandB 监控训练状态）--------------------------- #
        with torch.no_grad():
            reward_accuracy = (chosen_reward > rejected_reward).float().mean()
            reward_margin = (chosen_reward - rejected_reward).mean()

        return {
            "loss":            dpo_loss,
            "lm_loss":         dpo_loss,          # 占位，保持接口一致
            "router_loss":     torch.tensor(0.0), # DPO 无 router loss
            "reward_chosen":   chosen_reward.mean().detach(),
            "reward_rejected": rejected_reward.mean().detach(),
            "reward_accuracy": reward_accuracy.detach(),
            "reward_margin":   reward_margin.detach(),
        }

    def _get_sequence_log_probs(
        self,
        model: MiniLLMForCausalLM,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算序列级别的 log 概率之和（仅对 labels != -100 的位置求和）。

        Returns:
            log_probs_sum: [batch]，每条样本的 response token log 概率之和
        """
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        logits = outputs["logits"]  # [batch, seq_len, vocab_size]

        # Shift
        shift_logits = logits[:, :-1, :]   # [batch, seq_len-1, vocab_size]
        shift_labels = labels[:, 1:]        # [batch, seq_len-1]

        # log_softmax
        log_probs = torch.log_softmax(shift_logits, dim=-1)

        # 取 label 对应位置的 log prob
        token_log_probs = log_probs.gather(
            dim=-1,
            index=shift_labels.clamp(min=0).unsqueeze(-1),
        ).squeeze(-1)  # [batch, seq_len-1]

        # mask 掉 prompt 部分（labels=-100）
        loss_mask = (shift_labels != -100).float()
        sequence_log_probs = (token_log_probs * loss_mask).sum(dim=-1)  # [batch]

        return sequence_log_probs

    def _log_training_step(
        self,
        outputs: Dict[str, Any],
        step_loss_accum: float,
        t0: float,
    ):
        """DPO 阶段额外记录 reward 相关指标。"""
        # 先调父类记录基础 loss
        super()._log_training_step(outputs, step_loss_accum, t0)

        # 额外的 DPO 指标
        dpo_metrics = {}
        for key in ["reward_chosen", "reward_rejected", "reward_accuracy", "reward_margin"]:
            if key in outputs:
                val = self.accelerator.gather(outputs[key]).mean().item()
                dpo_metrics[f"train/{key}"] = val

        if dpo_metrics:
            self.wb.log(dpo_metrics, step=self.global_step)
