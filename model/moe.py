"""
MoE — Mixture of Experts
论文参考：
  - Switch Transformers: https://arxiv.org/abs/2101.03961
  - Mixtral: https://arxiv.org/abs/2401.04088
  - DeepSeek-MoE: https://arxiv.org/abs/2401.06066

实现要点：
  1. 每个 MoE 层由 N 个独立 Expert FFN 组成
  2. Router（门控网络）为每个 token 选出 Top-K 个 Expert
  3. 每个 Expert 使用 SwiGLU 激活（与主流 LLM 对齐）
  4. Load Balancing Loss：防止 Expert 坍塌（所有 token 涌向同一个 Expert）
  5. 标准 FFN 作为非 MoE 层的实现（共用此文件）
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import ModelConfig


# =============================================================================
# RMSNorm（归一化，放在此处避免循环导入）
# =============================================================================

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization。
    相比 LayerNorm 省去了 mean 计算，速度更快，效果相当。
    论文：https://arxiv.org/abs/1910.07467
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., hidden_size]
        # RMS = sqrt(mean(x^2) + eps)
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * (x / rms)


# =============================================================================
# SwiGLU 激活的单个 Expert FFN
# =============================================================================

class ExpertFFN(nn.Module):
    """
    单个 Expert 的前馈网络，使用 SwiGLU 激活。

    SwiGLU：output = SiLU(gate(x)) * up(x)
    参数量：3 个线性层（gate, up, down），无 bias。

    与 LLaMA / Mixtral 的 FFN 结构完全对齐。
    """

    def __init__(self, hidden_size: int, intermediate_size: int, use_bias: bool = False):
        super().__init__()
        # Gate 分支：决定每个维度的"门"
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=use_bias)
        # Up 分支：原始投影
        self.up_proj   = nn.Linear(hidden_size, intermediate_size, bias=use_bias)
        # Down 分支：映射回 hidden_size
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: down(SiLU(gate(x)) * up(x))
        return self.down_proj(
            F.silu(self.gate_proj(x)) * self.up_proj(x)
        )


# =============================================================================
# 标准 FFN（非 MoE 层使用）
# =============================================================================

class FeedForward(nn.Module):
    """
    标准 SwiGLU FFN，用于不启用 MoE 的层。
    结构与 ExpertFFN 完全相同，逻辑上是 "1个Expert的MoE"。
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ffn = ExpertFFN(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            use_bias=config.use_bias,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Returns:
            (output, None)：None 占位，与 MoE 接口保持一致（方便 transformer.py 统一调用）
        """
        return self.ffn(x), None


# =============================================================================
# MoE Router（门控网络）
# =============================================================================

class MoERouter(nn.Module):
    """
    Top-K Softmax Router。

    核心逻辑：
      1. 线性层将 hidden_states 映射到 [num_experts] 的 logits
      2. Softmax 得到每个 Expert 的概率分布
      3. Top-K 选出权重最高的 K 个 Expert
      4. 仅对 Top-K 的权重做重新归一化（选中的权重之和为 1）

    Load Balancing Loss（辅助损失）：
      - 目标：让所有 Expert 的负载尽量均匀
      - 方法：auxiliary_loss = num_experts * sum(f_i * p_i)
        其中 f_i = Expert i 被选中的 token 比例（离散），
             p_i = Expert i 的平均 router 概率（可微）
      - 这是 Switch Transformers 的标准实现
    """

    def __init__(self, hidden_size: int, num_experts: int, num_experts_per_token: int):
        super().__init__()
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token  # Top-K 中的 K

        # Router 线性层（无 bias，保持简洁）
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [batch * seq_len, hidden_size]（展平后的 token 表示）

        Returns:
            routing_weights:    [batch * seq_len, num_experts_per_token]  归一化后的 Top-K 权重
            selected_experts:   [batch * seq_len, num_experts_per_token]  选中的 Expert 索引
            router_aux_loss:    scalar，load balancing loss
        """
        num_tokens = hidden_states.shape[0]

        # Step 1：计算 router logits
        router_logits = self.gate(hidden_states)  # [num_tokens, num_experts]

        # Step 2：Softmax 得到概率
        routing_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)

        # Step 3：Top-K 选择
        routing_weights, selected_experts = torch.topk(
            routing_probs, self.num_experts_per_token, dim=-1
        )
        # routing_weights: [num_tokens, K]
        # selected_experts: [num_tokens, K]

        # Step 4：对 Top-K 权重重新归一化（使选中权重之和为 1）
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)

        # Step 5：计算 Load Balancing Loss
        router_aux_loss = self._compute_aux_loss(routing_probs, selected_experts, num_tokens)

        return routing_weights, selected_experts, router_aux_loss

    def _compute_aux_loss(
        self,
        routing_probs: torch.Tensor,    # [num_tokens, num_experts]
        selected_experts: torch.Tensor, # [num_tokens, K]
        num_tokens: int,
    ) -> torch.Tensor:
        """
        计算 Switch Transformers 风格的 load balancing loss。

        auxiliary_loss = num_experts * Σ_i (f_i * P_i)

        f_i：Expert i 被 Top-K 选中的 token 占比（用 one_hot 的均值近似）
        P_i：Expert i 的平均 router 概率（可微，允许梯度反传）
        """
        # one_hot 表示哪些 token 选了哪个 Expert
        # selected_experts: [num_tokens, K] -> one_hot: [num_tokens, K, num_experts]
        expert_mask = F.one_hot(selected_experts, num_classes=self.num_experts).float()
        # 对 K 维求 max（只要被任意一个 top-k 选中就算 1）
        expert_mask = expert_mask.max(dim=1).values  # [num_tokens, num_experts]

        # f_i: [num_experts] Expert 被选中的 token 比例
        tokens_per_expert = expert_mask.mean(dim=0)  # [num_experts]

        # P_i: [num_experts] Expert 的平均 router 概率（可微）
        router_prob_per_expert = routing_probs.mean(dim=0)  # [num_experts]

        # auxiliary_loss = num_experts * Σ(f_i * P_i)
        aux_loss = self.num_experts * (tokens_per_expert * router_prob_per_expert).sum()

        return aux_loss


# =============================================================================
# MoE 层（Router + Experts）
# =============================================================================

class MoELayer(nn.Module):
    """
    完整的 MoE 前馈层。

    流程：
      1. Router 为每个 token 选出 Top-K Expert 及其权重
      2. 按 Expert 分组 dispatch（稀疏计算）
      3. 将各 Expert 输出加权求和还原到原始 token 位置
      4. 返回输出 + aux_loss（供 trainer 叠加到总 loss）

    稀疏计算策略：
      使用 "Expert 循环" 方式：对每个 Expert，找出选中它的 token，
      批量过该 Expert，再写回结果。
      这是 CPU/GPU 上最通用的实现，生产环境可替换为 triton kernel。
    """

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.num_experts = config.num_experts
        self.num_experts_per_token = config.num_experts_per_token
        self.router_aux_loss_coef = config.router_aux_loss_coef

        # Router
        self.router = MoERouter(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            num_experts_per_token=config.num_experts_per_token,
        )

        # Expert 列表
        self.experts = nn.ModuleList([
            ExpertFFN(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size,
                use_bias=config.use_bias,
            )
            for _ in range(config.num_experts)
        ])

    def forward(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size]

        Returns:
            output:          [batch, seq_len, hidden_size]
            router_aux_loss: scalar，需要在 trainer 中乘以 coef 后加到总 loss
        """
        batch_size, seq_len, hidden_size = hidden_states.shape

        # 展平：[batch * seq_len, hidden_size]
        hidden_flat = hidden_states.view(-1, hidden_size)
        num_tokens = hidden_flat.shape[0]

        # ---- Router -------------------------------------------------------- #
        routing_weights, selected_experts, router_aux_loss = self.router(hidden_flat)
        # routing_weights:  [num_tokens, K]
        # selected_experts: [num_tokens, K]

        # ---- Expert 计算（稀疏 dispatch）----------------------------------- #
        # 初始化输出张量
        output = torch.zeros_like(hidden_flat)  # [num_tokens, hidden_size]

        # 对每个 Expert 批量处理选中它的 token
        for expert_idx in range(self.num_experts):
            expert = self.experts[expert_idx]

            # 找出在 K 个选择中，选中了 expert_idx 的 (token, k) 位置
            # selected_experts: [num_tokens, K]
            expert_mask = (selected_experts == expert_idx)  # [num_tokens, K]

            # 找出有至少一个 k 选中该 expert 的 token 索引
            token_indices = expert_mask.any(dim=-1).nonzero(as_tuple=True)[0]
            # token_indices: [num_selected_tokens]

            if token_indices.numel() == 0:
                continue  # 没有 token 选中此 Expert，跳过

            # 取出选中的 token
            expert_input = hidden_flat[token_indices]  # [num_selected, hidden_size]

            # Expert 前向
            expert_output = expert(expert_input)  # [num_selected, hidden_size]

            # 取出对应的路由权重（某个 token 对该 expert 的权重）
            # 对每个 selected token，找到它在 K 个选择中选 expert_idx 的那个位置
            expert_weights = routing_weights[token_indices][
                expert_mask[token_indices]
            ].unsqueeze(-1)  # [num_selected, 1]

            # 加权写回（使用 index_add_ 保证梯度正确）
            output.index_add_(
                0,
                token_indices,
                expert_output * expert_weights,
            )

        # 还原形状
        output = output.view(batch_size, seq_len, hidden_size)

        # aux_loss 乘以系数（在这里统一处理，Trainer 直接加到 total_loss）
        router_aux_loss = router_aux_loss * self.router_aux_loss_coef

        return output, router_aux_loss
