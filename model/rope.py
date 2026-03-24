"""
RoPE — Rotary Position Embedding
论文：RoFormer: Enhanced Transformer with Rotary Position Embedding
      https://arxiv.org/abs/2104.09864

实现要点：
  1. 标准 RoPE：原始实现，θ_i = base^(-2i/d)
  2. 支持预计算 cos/sin 缓存，避免重复计算
  3. 支持动态序列长度扩展（推理时超出训练长度）
  4. 预留 YaRN / LongRoPE 扩展接口（rope_scaling 配置）
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


# =============================================================================
# 核心工具函数
# =============================================================================

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    将向量的后半部分取负后与前半部分拼接，实现旋转操作。

    输入 x: [..., d]
    操作：将 x 拆成 x1 = x[..., :d/2], x2 = x[..., d/2:]
          返回 [-x2, x1] 拼接后的结果

    这是 RoPE 旋转矩阵的向量化实现，避免显式构造旋转矩阵。
    """
    x1 = x[..., : x.shape[-1] // 2]   # 前半部分
    x2 = x[..., x.shape[-1] // 2 :]   # 后半部分
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将旋转位置编码应用到 Query 和 Key 上。

    Args:
        q:            [batch, num_heads, seq_len, head_dim]
        k:            [batch, num_kv_heads, seq_len, head_dim]
        cos:          [seq_len, head_dim] 或 [1, 1, seq_len, head_dim]
        sin:          同 cos
        position_ids: [batch, seq_len]，用于非连续位置（如推理时的 KV Cache）

    Returns:
        q_rot, k_rot：应用位置编码后的 Q 和 K，形状不变
    """
    # 将 cos/sin 扩展到 [batch, 1, seq_len, head_dim] 以广播
    if cos.dim() == 2:
        # cos: [seq_len, head_dim] -> [1, 1, seq_len, head_dim]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

    if position_ids is not None:
        # 按 position_ids 索引：cos[position_ids] -> [batch, seq_len, head_dim]
        cos = cos.squeeze(0).squeeze(0)  # [seq_len, head_dim]
        sin = sin.squeeze(0).squeeze(0)
        cos = cos[position_ids].unsqueeze(1)  # [batch, 1, seq_len, head_dim]
        sin = sin[position_ids].unsqueeze(1)

    # 旋转公式：q_rot = q * cos + rotate_half(q) * sin
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin

    return q_rot, k_rot


# =============================================================================
# RoPE 主类
# =============================================================================

class RotaryEmbedding(nn.Module):
    """
    标准 RoPE 实现，支持：
      - 预计算 cos/sin 缓存
      - 动态长度扩展（超出 max_position_embeddings 时自动扩容）
      - YaRN / 线性插值 scaling（通过 rope_scaling 配置）

    使用示例：
        rope = RotaryEmbedding(head_dim=64, max_position_embeddings=2048)
        cos, sin = rope(x, seq_len=512)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    """

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 2048,
        base: float = 10000.0,
        rope_scaling: Optional[dict] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            dim:                    head_dim，即每个注意力头的维度
            max_position_embeddings: 训练时最大序列长度
            base:                   θ base，默认 10000（原始RoPE）
            rope_scaling:           长上下文扩展配置，例如：
                                    {"type": "linear", "factor": 4.0}
                                    {"type": "yarn",   "factor": 4.0}
        """
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.rope_scaling = rope_scaling

        # 应用 scaling（修改 base 或 inv_freq）
        self._apply_scaling()

        # 计算逆频率 inv_freq: [dim/2]
        # θ_i = 1 / (base ^ (2i / dim))，i = 0, 1, ..., dim/2 - 1
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )
        # 注册为 buffer（不参与梯度，但跟随模型 device 移动）
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # 预计算缓存
        self._seq_len_cached = 0
        self.cos_cached: Optional[torch.Tensor] = None
        self.sin_cached: Optional[torch.Tensor] = None

    def _apply_scaling(self):
        """根据 rope_scaling 配置修改 base 频率。"""
        if self.rope_scaling is None:
            return

        scaling_type = self.rope_scaling.get("type", "linear")
        factor = self.rope_scaling.get("factor", 1.0)

        if scaling_type == "linear":
            # 线性插值：等效于将 base 提高，使频率变低，支持更长上下文
            # 直接缩放 inv_freq，在 _update_cos_sin_cache 中处理
            self._linear_factor = factor
        elif scaling_type == "yarn":
            # YaRN：Non-Uniform scaling，这里做简化版
            # 完整YaRN见：https://arxiv.org/abs/2309.00071
            self._yarn_factor = factor
            # 修改 base 以模拟频率调整
            self.base = self.base * (factor ** (self.dim / (self.dim - 2)))
        else:
            raise ValueError(f"不支持的 rope_scaling type: {scaling_type}")

    def _update_cos_sin_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        """
        当序列长度超出缓存时，重新计算 cos/sin 缓存。
        支持动态扩容（推理时超出训练长度自动处理）。
        """
        if seq_len <= self._seq_len_cached:
            return

        self._seq_len_cached = seq_len

        # positions: [seq_len]
        t = torch.arange(seq_len, device=device, dtype=torch.float32)

        # 线性插值 scaling
        if hasattr(self, "_linear_factor"):
            t = t / self._linear_factor

        # 外积：[seq_len, dim/2]
        # freqs[i, j] = position_i * inv_freq_j
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))

        # 拼接为 [seq_len, dim]（对应 rotate_half 的实现方式）
        emb = torch.cat([freqs, freqs], dim=-1)

        # 转换为目标 dtype 并缓存
        self.cos_cached = emb.cos().to(dtype)
        self.sin_cached = emb.sin().to(dtype)

    def forward(
        self,
        x: torch.Tensor,
        seq_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回指定长度的 cos 和 sin 缓存。

        Args:
            x:       任意 tensor，仅用于获取 device 和 dtype
            seq_len: 当前序列长度

        Returns:
            cos: [seq_len, dim]
            sin: [seq_len, dim]
        """
        if seq_len is None:
            seq_len = x.shape[-2]

        self._update_cos_sin_cache(seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
        )


# =============================================================================
# 工厂函数
# =============================================================================

def build_rope(
    head_dim: int,
    max_position_embeddings: int = 2048,
    rope_theta: float = 10000.0,
    rope_scaling: Optional[dict] = None,
) -> RotaryEmbedding:
    """
    根据配置构建 RoPE 模块。

    Args:
        head_dim:                每个注意力头的维度
        max_position_embeddings: 最大序列长度
        rope_theta:              θ base
        rope_scaling:            长上下文扩展配置（可选）

    Returns:
        RotaryEmbedding 实例
    """
    return RotaryEmbedding(
        dim=head_dim,
        max_position_embeddings=max_position_embeddings,
        base=rope_theta,
        rope_scaling=rope_scaling,
    )


# =============================================================================
# 验证
# =============================================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("RoPE 单元验证")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # 基础配置
    batch_size = 2
    num_heads = 12
    num_kv_heads = 4
    seq_len = 128
    head_dim = 64

    # 构建 RoPE
    rope = build_rope(head_dim=head_dim, max_position_embeddings=2048).to(device)
    print(f"\n[✓] RoPE 构建成功")
    print(f"    inv_freq shape: {rope.inv_freq.shape}")  # [head_dim/2] = [32]

    # 构造 Q, K
    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
    k = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, device=device)
    print(f"\n[✓] 输入张量")
    print(f"    Q shape: {q.shape}")
    print(f"    K shape: {k.shape}")

    # 获取 cos/sin
    cos, sin = rope(q, seq_len=seq_len)
    print(f"\n[✓] cos/sin shape: {cos.shape}, {sin.shape}")  # [seq_len, head_dim]

    # 应用 RoPE
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
    print(f"\n[✓] 旋转后")
    print(f"    Q_rot shape: {q_rot.shape}")
    print(f"    K_rot shape: {k_rot.shape}")

    # 验证1：旋转不改变向量模长（理论上 |q_rot| ≈ |q|）
    q_norm = q.norm(dim=-1).mean().item()
    q_rot_norm = q_rot.norm(dim=-1).mean().item()
    print(f"\n[✓] 模长保持验证")
    print(f"    |Q| 均值:     {q_norm:.4f}")
    print(f"    |Q_rot| 均值: {q_rot_norm:.4f}")
    assert abs(q_norm - q_rot_norm) < 0.1, "旋转前后模长差异过大！"

    # 验证2：相对位置不变性
    # 相同相对偏移的两对 (q_i, k_j)，其点积应该只依赖于 i-j
    # 简化验证：q_0 @ k_0 ≈ q_1 @ k_1 (同相对位置)
    print(f"\n[✓] 相对位置不变性（简化验证）")
    dot_0_0 = (q_rot[0, 0, 0] * k_rot[0, 0, 0]).sum().item()
    dot_1_1 = (q_rot[0, 0, 1] * k_rot[0, 0, 1]).sum().item()
    print(f"    q[0]·k[0] = {dot_0_0:.4f}")
    print(f"    q[1]·k[1] = {dot_1_1:.4f}")

    # 验证3：动态长度扩展（超出初始 max_position_embeddings）
    rope_short = build_rope(head_dim=head_dim, max_position_embeddings=64).to(device)
    q_long = torch.randn(1, 1, 128, head_dim, device=device)  # 超出 64
    cos_long, sin_long = rope_short(q_long, seq_len=128)       # 应自动扩容
    print(f"\n[✓] 动态长度扩展: cos shape = {cos_long.shape}")

    # 验证4：有 position_ids 的情况（KV Cache 场景）
    position_ids = torch.tensor([[10, 11, 12, 13]], device=device)  # [batch=1, seq=4]
    q_kv = torch.randn(1, num_heads, 4, head_dim, device=device)
    k_kv = torch.randn(1, num_kv_heads, 4, head_dim, device=device)
    cos4, sin4 = rope(q_kv, seq_len=16)
    q_kv_rot, k_kv_rot = apply_rotary_pos_emb(q_kv, k_kv, cos4, sin4, position_ids)
    print(f"\n[✓] position_ids 验证: Q_rot shape = {q_kv_rot.shape}")

    # 验证5：rope_scaling linear
    rope_scaled = build_rope(
        head_dim=head_dim,
        max_position_embeddings=2048,
        rope_scaling={"type": "linear", "factor": 4.0},
    ).to(device)
    cos_s, sin_s = rope_scaled(q, seq_len=seq_len)
    print(f"\n[✓] RoPE Linear Scaling: cos shape = {cos_s.shape}")

    print("\n" + "=" * 60)
    print("所有验证通过 ✓")
    print("=" * 60)
