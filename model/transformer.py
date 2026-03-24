"""
MiniLLM Transformer — 完整模型组装
将 Attention、MoE/FFN、RMSNorm 按标准 Pre-Norm Decoder-Only 结构组装。

架构细节（对标 LLaMA / Mixtral）：
  ┌──────────────────────────────┐
  │  Token Embedding             │
  └──────────────┬───────────────┘
                 │  (×N layers)
  ┌──────────────▼───────────────┐
  │  RMSNorm                     │  Pre-Norm
  │  MiniLLMAttention (GQA+RoPE) │
  │  Residual Add                │
  ├──────────────────────────────┤
  │  RMSNorm                     │  Pre-Norm
  │  MoELayer / FeedForward      │
  │  Residual Add                │
  └──────────────┬───────────────┘
                 │
  ┌──────────────▼───────────────┐
  │  RMSNorm (final)             │
  │  LM Head (Linear)            │
  └──────────────────────────────┘
"""

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss

from model.config import ModelConfig
from model.attention import MiniLLMAttention
from model.moe import RMSNorm, MoELayer, FeedForward


# =============================================================================
# 单个 Decoder Layer
# =============================================================================

class MiniLLMDecoderLayer(nn.Module):
    """
    单个 Transformer Decoder 层。
    Pre-Norm 结构：Norm → Sub-layer → Residual Add。
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()

        self.layer_idx = layer_idx

        # ---- Self-Attention ------------------------------------------------ #
        self.self_attn = MiniLLMAttention(config, layer_idx=layer_idx)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # ---- FFN / MoE ---------------------------------------------------- #
        if config.use_moe:
            self.mlp = MoELayer(config)
        else:
            self.mlp = FeedForward(config)

        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple], Optional[torch.Tensor]]:
        """
        Returns:
            hidden_states:     [batch, seq_len, hidden_size]
            present_key_value: KV Cache（推理时）或 None
            router_aux_loss:   MoE 辅助损失（MoE 层时）或 None
        """
        # ---- Attention Block ---------------------------------------------- #
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states  # Residual

        # ---- FFN / MoE Block ----------------------------------------------- #
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        hidden_states, router_aux_loss = self.mlp(hidden_states)
        hidden_states = residual + hidden_states  # Residual

        return hidden_states, present_key_value, router_aux_loss


# =============================================================================
# 完整 Transformer 模型
# =============================================================================

class MiniLLMModel(nn.Module):
    """
    MiniLLM 基础模型（不含 LM Head）。
    用于下游任务复用或作为 MiniLLMForCausalLM 的 backbone。
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.padding_idx = 0  # <pad> token id

        # Token Embedding
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=self.padding_idx,
        )

        # Decoder Layers
        self.layers = nn.ModuleList([
            MiniLLMDecoderLayer(config, layer_idx=i)
            for i in range(config.num_hidden_layers)
        ])

        # Final Norm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # 权重初始化
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """标准正态初始化，线性层和 embedding 使用 initializer_range。"""
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List], torch.Tensor]:
        """
        Args:
            input_ids:       [batch, seq_len]
            attention_mask:  [batch, seq_len]，1表示有效，0表示padding（会转为加性掩码）
            position_ids:    [batch, seq_len]，None时自动生成
            past_key_values: 每层的 KV Cache，推理时传入
            inputs_embeds:   直接传入 embedding，与 input_ids 二选一
            use_cache:       是否返回 KV Cache

        Returns:
            last_hidden_state:  [batch, seq_len, hidden_size]
            present_key_values: list of (k, v) per layer，或 None
            total_router_loss:  所有 MoE 层 aux_loss 之和
        """
        # ---- 输入处理 ------------------------------------------------------- #
        if inputs_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds

        batch_size, seq_len, _ = hidden_states.shape

        # ---- position_ids -------------------------------------------------- #
        if position_ids is None:
            past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
            position_ids = torch.arange(
                past_len, past_len + seq_len,
                dtype=torch.long,
                device=hidden_states.device,
            ).unsqueeze(0).expand(batch_size, -1)

        # ---- attention_mask 转为加性掩码 ------------------------------------ #
        # 输入 attention_mask: [batch, seq_len]，1=有效，0=padding
        # 转为 [batch, 1, 1, seq_len]，padding位置为 -inf
        causal_attention_mask = self._prepare_attention_mask(
            attention_mask, batch_size, seq_len, hidden_states.device, hidden_states.dtype
        )

        # ---- 逐层前向 ------------------------------------------------------- #
        present_key_values: List[Optional[Tuple]] = []
        total_router_loss = torch.tensor(0.0, device=hidden_states.device)

        for layer_idx, decoder_layer in enumerate(self.layers):
            past_kv = past_key_values[layer_idx] if past_key_values is not None else None

            hidden_states, present_kv, router_aux_loss = decoder_layer(
                hidden_states=hidden_states,
                attention_mask=causal_attention_mask,
                position_ids=position_ids,
                past_key_value=past_kv,
                use_cache=use_cache,
            )

            if use_cache:
                present_key_values.append(present_kv)

            if router_aux_loss is not None:
                total_router_loss = total_router_loss + router_aux_loss

        # ---- Final Norm ---------------------------------------------------- #
        hidden_states = self.norm(hidden_states)

        return (
            hidden_states,
            present_key_values if use_cache else None,
            total_router_loss,
        )

    def _prepare_attention_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """
        将 [batch, seq_len] 的 0/1 mask 转换为加性掩码 [batch, 1, 1, seq_len]。
        padding 位置填充 -inf，有效位置填充 0。
        因果掩码由各注意力模块内部处理。
        """
        if attention_mask is None:
            return None

        # [batch, seq_len] -> [batch, 1, 1, seq_len]
        additive_mask = attention_mask[:, None, None, :].to(dtype=dtype)
        # 0 -> -inf, 1 -> 0
        additive_mask = (1.0 - additive_mask) * torch.finfo(dtype).min
        return additive_mask


# =============================================================================
# 因果语言模型（含 LM Head）
# =============================================================================

class MiniLLMForCausalLM(nn.Module):
    """
    MiniLLM 因果语言模型，包含完整的 forward + loss 计算。

    用于：
      - 预训练（next token prediction）
      - SFT（通过 labels mask 只计算 assistant token 的 loss）
      - DPO（需要获取 log_probs，通过 get_log_probs 方法）
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = MiniLLMModel(config)

        # LM Head：将 hidden_size 映射到 vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 权重绑定（可选）：将 lm_head 与 embed_tokens 共享权重
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
    ) -> dict:
        """
        Args:
            input_ids:  [batch, seq_len]
            labels:     [batch, seq_len]，-100 表示忽略（不计入 loss）
                        - 预训练：labels = input_ids（shifted）
                        - SFT：prompt 部分设为 -100，仅计算 response 部分的 loss

        Returns:
            dict 包含：
              "loss":          语言模型 loss + router aux loss（labels 不为 None 时）
              "lm_loss":       纯语言模型 loss（用于 logging）
              "router_loss":   MoE aux loss（用于 logging）
              "logits":        [batch, seq_len, vocab_size]
              "past_key_values": KV Cache
        """
        # ---- Backbone 前向 ------------------------------------------------- #
        last_hidden_state, present_key_values, total_router_loss = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
        )

        # ---- LM Head ------------------------------------------------------- #
        logits = self.lm_head(last_hidden_state)  # [batch, seq_len, vocab_size]

        # ---- Loss 计算 ------------------------------------------------------ #
        lm_loss = None
        total_loss = None

        if labels is not None:
            # Shift：用 token_t 的 logit 预测 token_{t+1}
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fn = CrossEntropyLoss(ignore_index=-100)
            lm_loss = loss_fn(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
            )

            # 叠加 MoE aux loss
            total_loss = lm_loss + total_router_loss

        return {
            "loss": total_loss,
            "lm_loss": lm_loss,
            "router_loss": total_router_loss,
            "logits": logits,
            "past_key_values": present_key_values,
        }

    @torch.no_grad()
    def get_log_probs(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算每个 token 的 log 概率，用于 DPO 训练。

        Args:
            input_ids:      [batch, seq_len]
            attention_mask: [batch, seq_len]

        Returns:
            log_probs: [batch, seq_len - 1]，每个位置 t 表示 P(token_{t+1} | token_{0..t})
        """
        outputs = self(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        logits = outputs["logits"]  # [batch, seq_len, vocab_size]

        # Shift
        shift_logits = logits[:, :-1, :]   # [batch, seq_len-1, vocab_size]
        shift_labels = input_ids[:, 1:]    # [batch, seq_len-1]

        # log_softmax + gather
        log_probs = torch.log_softmax(shift_logits, dim=-1)  # [batch, seq_len-1, vocab_size]
        token_log_probs = log_probs.gather(
            dim=-1,
            index=shift_labels.unsqueeze(-1),
        ).squeeze(-1)  # [batch, seq_len-1]

        return token_log_probs

    def count_parameters(self) -> dict:
        """统计模型参数量，区分总参数和激活参数（MoE 场景）。"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # 激活参数（每次前向实际使用的参数量）
        # MoE：每层只有 Top-K / num_experts 的 expert 参数被激活
        if self.config.use_moe:
            expert_ratio = self.config.num_experts_per_token / self.config.num_experts
            # 粗估：非 expert 参数 + expert 参数 * 激活比例
            active = total  # 简化估算，完整版需按层统计
        else:
            active = total

        return {
            "total_params": total,
            "trainable_params": trainable,
            "total_params_M": round(total / 1e6, 2),
            "trainable_params_M": round(trainable / 1e6, 2),
        }
