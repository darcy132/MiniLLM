"""
Attention — 多头注意力机制
覆盖：
  - MHA（标准多头注意力，基线）
  - GQA（Grouped Query Attention，减少 KV Cache）
  - Flash Attention（IO-aware 高效注意力）
  - Sliding Window Attention（局部注意力，处理长序列）

设计原则：
  - 统一入口 MiniLLMAttention，通过 config 控制行为
  - GQA 通过 repeat_kv 将 KV 头扩展到 Q 头数，兼容标准 scaled dot-product
  - Flash Attention 优先调用 flash_attn 库；不可用时自动 fallback 到 PyTorch SDPA
  - Sliding Window 在标准注意力上叠加局部掩码实现，Flash Attn 路径走 window_size 参数
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import ModelConfig
from model.rope import RotaryEmbedding, apply_rotary_pos_emb, build_rope


# =============================================================================
# 工具函数
# =============================================================================

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    GQA 核心操作：将 KV 头复制 n_rep 次，对齐 Q 头数。

    Args:
        hidden_states: [batch, num_kv_heads, seq_len, head_dim]
        n_rep:         每个 KV 头需要复制的次数 = num_q_heads // num_kv_heads

    Returns:
        [batch, num_kv_heads * n_rep, seq_len, head_dim]
    """
    if n_rep == 1:
        return hidden_states  # MHA 情况，直接返回

    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    # 扩展维度后 expand（不占额外显存，lazy broadcast）
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


def build_sliding_window_mask(
    seq_len: int,
    window_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    构造 Sliding Window Attention 掩码。

    每个 position i 只能 attend 到 [i - window_size + 1, i] 范围内的 token。
    超出窗口的位置设为 -inf（softmax 后趋近于 0）。

    Returns:
        mask: [1, 1, seq_len, seq_len]，加到 attention score 上
    """
    # 构造因果掩码基础（下三角为 0，上三角为 -inf）
    causal_mask = torch.full(
        (seq_len, seq_len), fill_value=float("-inf"), device=device, dtype=dtype
    )
    causal_mask = torch.triu(causal_mask, diagonal=1)

    # 叠加滑动窗口：距离超过 window_size 的位置也设为 -inf
    # position i 不能 attend 到 j，若 i - j >= window_size
    for i in range(seq_len):
        start = max(0, i - window_size + 1)
        if start > 0:
            causal_mask[i, :start] = float("-inf")

    return causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]


# =============================================================================
# 主注意力模块
# =============================================================================

class MiniLLMAttention(nn.Module):
    """
    统一注意力模块，支持 GQA + Flash Attention + Sliding Window。

    forward 输入：
        hidden_states:  [batch, seq_len, hidden_size]
        attention_mask: [batch, 1, seq_len, seq_len] 或 None（加性掩码，-inf表示mask）
        position_ids:   [batch, seq_len] 或 None
        past_key_value: (k_cache, v_cache) 或 None（推理时 KV Cache）

    forward 输出：
        attn_output:    [batch, seq_len, hidden_size]
        past_key_value: 更新后的 KV Cache（训练时为 None）
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()

        self.config = config
        self.layer_idx = layer_idx

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_kv_groups      # Q头 / KV头
        self.head_dim = config.head_dim
        self.use_flash_attention = config.use_flash_attention
        self.use_sliding_window = config.use_sliding_window
        self.sliding_window_size = config.sliding_window_size

        # ------------------------------------------------------------------ #
        # QKV 投影（无 bias，符合现代 LLM 设计）
        # ------------------------------------------------------------------ #
        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.use_bias,
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.use_bias,
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.use_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=config.use_bias,
        )

        # ------------------------------------------------------------------ #
        # RoPE
        # ------------------------------------------------------------------ #
        self.rotary_emb: RotaryEmbedding = build_rope(
            head_dim=self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )

        # ------------------------------------------------------------------ #
        # Flash Attention 可用性检测
        # ------------------------------------------------------------------ #
        self._flash_attn_available = self._check_flash_attn()

    def _check_flash_attn(self) -> bool:
        """检测 flash_attn 库是否可用。"""
        if not self.use_flash_attention:
            return False
        try:
            from flash_attn import flash_attn_func  # noqa: F401
            return True
        except ImportError:
            # 优雅 fallback，训练时打印一次警告
            return False

    # ------------------------------------------------------------------ #
    # 注意力计算：三条路径
    # ------------------------------------------------------------------ #

    def _flash_attention_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """
        Flash Attention 路径（调用 flash_attn 库）。

        flash_attn_func 要求输入格式：[batch, seq_len, num_heads, head_dim]
        内部处理因果掩码（causal=True），支持 window_size 参数实现 SWA。

        Returns:
            attn_output: [batch, seq_len, num_heads, head_dim]
        """
        from flash_attn import flash_attn_func

        # 转置到 flash_attn 期望的格式: [batch, seq_len, heads, head_dim]
        q = q.transpose(1, 2)   # [B, num_heads,    S, D] -> [B, S, num_heads,    D]
        k = k.transpose(1, 2)   # [B, num_kv_heads, S, D] -> [B, S, num_kv_heads, D]
        v = v.transpose(1, 2)

        window_size = (-1, -1)  # 不限制窗口（标准因果注意力）
        if self.use_sliding_window:
            window_size = (self.sliding_window_size - 1, 0)  # (left, right)

        attn_output = flash_attn_func(
            q, k, v,
            dropout_p=self.config.attention_dropout if self.training else 0.0,
            causal=True,
            window_size=window_size,
        )
        # [B, S, num_heads, D] -> [B, num_heads, S, D]
        return attn_output.transpose(1, 2)

    def _sdpa_attention_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        PyTorch SDPA 路径（Flash Attention 不可用时的 fallback）。
        使用 F.scaled_dot_product_attention，在 PyTorch >= 2.0 下有融合内核加速。

        Args:
            q, k, v:        [batch, num_heads, seq_len, head_dim]
            attention_mask: [batch, 1, seq_len, seq_len] 加性掩码，None 则自动应用因果掩码

        Returns:
            attn_output: [batch, num_heads, seq_len, head_dim]
        """
        # GQA：将 KV 头扩展到 Q 头数
        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        if attention_mask is not None:
            # 外部传入加性掩码（包含 padding mask + 可选的 SWA mask）
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,
                dropout_p=self.config.attention_dropout if self.training else 0.0,
                is_causal=False,  # 因果信息已编码在 attention_mask 中
            )
        else:
            # 纯因果掩码，让 SDPA 内部处理（最优路径）
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.config.attention_dropout if self.training else 0.0,
                is_causal=True,
            )

        return attn_output

    def _manual_attention_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        手动实现的标准注意力（教学/debug 用，生产中不走此路径）。
        完整展示 Scaled Dot-Product + Causal Mask + Softmax 流程。

        Returns:
            attn_output: [batch, num_heads, seq_len, head_dim]
        """
        k_expanded = repeat_kv(k, self.num_kv_groups)
        v_expanded = repeat_kv(v, self.num_kv_groups)

        scale = 1.0 / math.sqrt(self.head_dim)

        # [B, heads, S, S]
        attn_weights = torch.matmul(q, k_expanded.transpose(-2, -1)) * scale

        # 因果掩码
        seq_len = q.size(-2)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=q.device, dtype=q.dtype),
            diagonal=1,
        )
        attn_weights = attn_weights + causal_mask.unsqueeze(0).unsqueeze(0)

        # 叠加外部 mask（padding mask 等）
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.config.attention_dropout, training=self.training)

        return torch.matmul(attn_weights, v_expanded)

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            hidden_states:  [batch, seq_len, hidden_size]
            attention_mask: [batch, 1, seq_len, kv_seq_len] 加性掩码（可选）
            position_ids:   [batch, seq_len]（可选，推理 KV Cache 场景需要）
            past_key_value: (k_cache, v_cache) 推理时传入
            use_cache:      是否返回 KV Cache

        Returns:
            (attn_output, present_key_value)
            attn_output:        [batch, seq_len, hidden_size]
            present_key_value:  (k, v) 或 None
        """
        batch_size, seq_len, _ = hidden_states.shape

        # ---- QKV 投影 ---------------------------------------------------- #
        q = self.q_proj(hidden_states)   # [B, S, num_heads * head_dim]
        k = self.k_proj(hidden_states)   # [B, S, num_kv_heads * head_dim]
        v = self.v_proj(hidden_states)

        # reshape 到 [B, heads, S, head_dim]
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # ---- RoPE --------------------------------------------------------- #
        cos, sin = self.rotary_emb(q, seq_len=seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)

        # ---- KV Cache（推理）--------------------------------------------- #
        if past_key_value is not None:
            k_cache, v_cache = past_key_value
            k = torch.cat([k_cache, k], dim=2)
            v = torch.cat([v_cache, v], dim=2)

        present_key_value = (k, v) if use_cache else None

        # ---- 滑动窗口掩码（SDPA 路径）------------------------------------- #
        # Flash Attn 路径通过 window_size 参数处理，不需要手动构造掩码
        if self.use_sliding_window and not self._flash_attn_available:
            kv_seq_len = k.size(-2)
            swa_mask = build_sliding_window_mask(
                seq_len=kv_seq_len,
                window_size=self.sliding_window_size,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            # 与外部传入的 padding mask 叠加
            attention_mask = (
                swa_mask if attention_mask is None
                else attention_mask + swa_mask
            )

        # ---- 注意力计算（三路选择）---------------------------------------- #
        if self._flash_attn_available:
            # Flash Attention：最高效，GQA 支持由 flash_attn >= 2.1 原生处理
            attn_output = self._flash_attention_forward(q, k, v)
        else:
            # SDPA fallback（PyTorch 2.0+ 融合内核）
            attn_output = self._sdpa_attention_forward(q, k, v, attention_mask)

        # ---- 输出投影 ---------------------------------------------------- #
        # [B, num_heads, S, head_dim] -> [B, S, hidden_size]
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output, present_key_value
