"""
MiniLLM Model Configuration
覆盖模型架构的所有超参数，支持预设规模与自定义配置。
"""

from dataclasses import dataclass, field
from typing import Optional
import json
import os


@dataclass
class ModelConfig:
    # -------------------------------------------------------------------------
    # 基础架构
    # -------------------------------------------------------------------------
    vocab_size: int = 32000          # 词表大小（与tokenizer对齐）
    hidden_size: int = 768           # 隐层维度 d_model
    intermediate_size: int = 2048    # FFN中间层维度（SwiGLU时实际为 2/3 * 4 * hidden）
    num_hidden_layers: int = 12      # Transformer层数
    max_position_embeddings: int = 2048  # 最大序列长度

    # -------------------------------------------------------------------------
    # 注意力机制
    # -------------------------------------------------------------------------
    num_attention_heads: int = 12    # Query头数
    num_key_value_heads: int = 4     # KV头数（GQA，必须能整除 num_attention_heads）
    head_dim: Optional[int] = None   # 每个头的维度，None时自动推导为 hidden_size // num_attention_heads

    # Flash Attention
    use_flash_attention: bool = True  # 是否启用 Flash Attention

    # Sliding Window Attention
    use_sliding_window: bool = False  # 是否启用滑动窗口注意力
    sliding_window_size: int = 512    # 滑动窗口大小（仅 use_sliding_window=True 时生效）

    # -------------------------------------------------------------------------
    # RoPE 位置编码
    # -------------------------------------------------------------------------
    rope_theta: float = 10000.0      # RoPE base frequency θ
    rope_scaling: Optional[dict] = None  # 用于长上下文扩展，如 {"type": "yarn", "factor": 4.0}

    # -------------------------------------------------------------------------
    # MoE（Mixture of Experts）
    # -------------------------------------------------------------------------
    use_moe: bool = True             # 是否启用 MoE（否则使用标准 FFN）
    num_experts: int = 8             # Expert总数
    num_experts_per_token: int = 2   # 每个token激活的Expert数（Top-K）
    moe_intermediate_size: int = 1024  # 每个Expert的中间层维度
    router_aux_loss_coef: float = 0.01  # load balancing loss 系数

    # -------------------------------------------------------------------------
    # 归一化 & 激活
    # -------------------------------------------------------------------------
    rms_norm_eps: float = 1e-6       # RMSNorm epsilon
    hidden_act: str = "swiglue"      # 激活函数，支持 "swiglue" / "gelu" / "relu"

    # -------------------------------------------------------------------------
    # Dropout & 正则
    # -------------------------------------------------------------------------
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0

    # -------------------------------------------------------------------------
    # 其他
    # -------------------------------------------------------------------------
    tie_word_embeddings: bool = False  # 是否共享 input/output embedding 权重
    initializer_range: float = 0.02   # 权重初始化标准差
    use_bias: bool = False             # 线性层是否使用 bias（现代LLM通常不用）

    def __post_init__(self):
        # 自动推导 head_dim
        if self.head_dim is None:
            assert self.hidden_size % self.num_attention_heads == 0, (
                f"hidden_size ({self.hidden_size}) 必须能被 num_attention_heads "
                f"({self.num_attention_heads}) 整除"
            )
            self.head_dim = self.hidden_size // self.num_attention_heads

        # 校验 GQA 配置
        assert self.num_attention_heads % self.num_key_value_heads == 0, (
            f"num_attention_heads ({self.num_attention_heads}) 必须能被 "
            f"num_key_value_heads ({self.num_key_value_heads}) 整除"
        )

        # 自动推导 MoE intermediate_size（若未显式设置则与 hidden_size 对齐）
        if self.use_moe and self.moe_intermediate_size is None:
            self.moe_intermediate_size = self.intermediate_size

    @property
    def num_kv_groups(self) -> int:
        """GQA 中每个 KV 头对应的 Query 头数"""
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def attention_head_dim(self) -> int:
        return self.head_dim

    def save(self, save_dir: str):
        """保存配置到 JSON"""
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "model_config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2, ensure_ascii=False)
        print(f"[Config] 已保存到 {path}")

    @classmethod
    def load(cls, load_dir: str) -> "ModelConfig":
        """从 JSON 加载配置"""
        path = os.path.join(load_dir, "model_config.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)

    def __repr__(self) -> str:
        lines = ["ModelConfig("]
        for k, v in self.__dict__.items():
            lines.append(f"  {k} = {v},")
        lines.append(")")
        return "\n".join(lines)


# =============================================================================
# 预设模型规模
# =============================================================================

def get_config(size: str = "100M") -> ModelConfig:
    """
    返回预设规模的模型配置。

    Args:
        size: "tiny" | "100M" | "300M"

    Returns:
        ModelConfig 实例
    """
    presets = {
        # 用于快速调试，几乎不占显存
        "tiny": ModelConfig(
            vocab_size=32000,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=256,
            max_position_embeddings=512,
            use_flash_attention=False,  # tiny模式关闭FA方便CPU调试
            use_moe=True,
        ),

        # ~100M 参数，推荐展示用
        "100M": ModelConfig(
            vocab_size=32000,
            hidden_size=768,
            intermediate_size=2048,
            num_hidden_layers=12,
            num_attention_heads=12,
            num_key_value_heads=4,       # GQA: 3个Q头共享1个KV头
            num_experts=8,
            num_experts_per_token=2,
            moe_intermediate_size=1024,
            max_position_embeddings=2048,
            use_flash_attention=True,
            use_moe=True,
        ),

        # ~300M 参数
        "300M": ModelConfig(
            vocab_size=32000,
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            num_key_value_heads=4,       # GQA: 4个Q头共享1个KV头
            num_experts=8,
            num_experts_per_token=2,
            moe_intermediate_size=2048,
            max_position_embeddings=2048,
            use_flash_attention=True,
            use_moe=True,
            use_sliding_window=True,
            sliding_window_size=512,
        ),
    }

    if size not in presets:
        raise ValueError(f"未知规模 '{size}'，可选：{list(presets.keys())}")

    return presets[size]


# =============================================================================
# 训练配置（与模型配置分离）
# =============================================================================

@dataclass
class TrainingConfig:
    # 基础训练参数
    stage: str = "pretrain"          # "pretrain" | "sft" | "dpo"
    output_dir: str = "./checkpoints"
    num_train_epochs: int = 3
    max_steps: int = -1              # -1 表示按 epoch 走，否则按步数截断

    # Batch size
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8  # 等效 global_batch_size = per_device * num_gpu * grad_accum

    # 优化器
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0       # gradient clipping

    # LR Schedule
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03       # warmup步数占总步数比例
    min_lr_ratio: float = 0.1        # cosine decay 最低 LR = learning_rate * min_lr_ratio

    # 精度
    bf16: bool = True                # 推荐 bf16（A100/H100）
    fp16: bool = False
    tf32: bool = True                # Tensor Core 加速

    # 显存优化
    gradient_checkpointing: bool = True

    # 保存与评估
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 10
    save_total_limit: int = 3

    # DataLoader
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True

    # WandB
    report_to: str = "wandb"
    wandb_project: str = "MiniLLM"
    wandb_run_name: Optional[str] = None  # None时自动生成

    # DPO 专属
    dpo_beta: float = 0.1            # DPO KL 惩罚系数 β

    # SFT 专属
    max_seq_length: int = 2048

    def __repr__(self) -> str:
        lines = ["TrainingConfig("]
        for k, v in self.__dict__.items():
            lines.append(f"  {k} = {v},")
        lines.append(")")
        return "\n".join(lines)


# =============================================================================
# 快速验证
# =============================================================================

if __name__ == "__main__":
    for size in ["tiny", "100M", "300M"]:
        cfg = get_config(size)
        print(f"\n{'='*50}")
        print(f"规模: {size}")
        print(f"  hidden_size       = {cfg.hidden_size}")
        print(f"  num_layers        = {cfg.num_hidden_layers}")
        print(f"  num_heads (Q)     = {cfg.num_attention_heads}")
        print(f"  num_heads (KV)    = {cfg.num_key_value_heads}")
        print(f"  num_kv_groups     = {cfg.num_kv_groups}")
        print(f"  head_dim          = {cfg.head_dim}")
        print(f"  num_experts       = {cfg.num_experts}")
        print(f"  use_flash_attn    = {cfg.use_flash_attention}")
        print(f"  use_sliding_win   = {cfg.use_sliding_window}")
        print(f"  use_moe           = {cfg.use_moe}")

    print("\n[✓] config.py 验证通过")
