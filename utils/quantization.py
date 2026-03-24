"""
utils/quantization.py — 模型量化工具
覆盖：
  1. AbsMax INT8 量化（手动实现，展示原理）
  2. bitsandbytes INT8 / INT4（NF4）量化（生产级，调用 bnb 库）
  3. 量化模型加载入口（训练后直接量化推理）
  4. 量化前后对比工具（大小、速度、精度）

量化策略选择：
  - 展示原理用 AbsMax（面试时可以讲清楚每一步）
  - 实际推理用 bitsandbytes（成熟、稳定、与 transformers 生态对齐）
"""

import os
import time
import logging
from copy import deepcopy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from model.transformer import MiniLLMForCausalLM
from model.config import ModelConfig

logger = logging.getLogger(__name__)


# =============================================================================
# 1. AbsMax INT8 量化（手动实现，展示原理）
# =============================================================================

class AbsMaxQuantizer:
    """
    AbsMax 对称量化（Per-Tensor）。

    原理：
      scale = max(|W|) / 127
      W_q   = round(W / scale).clamp(-128, 127)  →  INT8

    反量化：
      W_deq = W_q * scale                         →  FP32/BF16

    特点：
      - 实现简单，适合面试讲解
      - Per-Tensor 精度低于 Per-Channel（所有权重共用一个 scale）
      - 生产中通常用 Per-Channel 或 Per-Group（如 GPTQ）
    """

    @staticmethod
    def quantize(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将 FP32/BF16 权重量化为 INT8。

        Args:
            weight: [...] 任意形状的浮点权重

        Returns:
            weight_q: INT8 张量，形状与 weight 相同
            scale:    scalar tensor，反量化时需要
        """
        # 计算 scale：max(|W|) / 127
        abs_max = weight.abs().max().clamp(min=1e-8)
        scale   = abs_max / 127.0

        # 量化：round + clamp
        weight_q = (weight / scale).round().clamp(-128, 127).to(torch.int8)

        return weight_q, scale

    @staticmethod
    def dequantize(weight_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """
        INT8 反量化回浮点。

        Args:
            weight_q: INT8 张量
            scale:    量化时的 scale

        Returns:
            weight_deq: FP32 浮点张量
        """
        return weight_q.to(torch.float32) * scale

    @staticmethod
    def quantize_per_channel(
        weight: torch.Tensor,
        axis: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Per-Channel AbsMax 量化（精度更高）。
        每个输出通道独立计算 scale。

        Args:
            weight: [out_features, in_features]
            axis:   量化轴，0 表示按输出通道

        Returns:
            weight_q: INT8 [out_features, in_features]
            scales:   [out_features, 1]
        """
        # 沿非量化维度求最大绝对值
        reduce_dims = [i for i in range(weight.dim()) if i != axis]
        abs_max = weight.abs()
        for dim in sorted(reduce_dims, reverse=True):
            abs_max = abs_max.max(dim=dim).values
        abs_max = abs_max.clamp(min=1e-8)

        scales = (abs_max / 127.0)

        # 广播 scale 到 weight 形状
        shape = [1] * weight.dim()
        shape[axis] = -1
        scales_bc = scales.view(shape)

        weight_q = (weight / scales_bc).round().clamp(-128, 127).to(torch.int8)

        # scales 保存为列向量 [out_features, 1]，方便反量化时 matmul
        return weight_q, scales.unsqueeze(-1)


# =============================================================================
# 2. INT8 量化线性层（替换 nn.Linear）
# =============================================================================

class QuantizedLinear(nn.Module):
    """
    量化后的线性层：权重存储为 INT8，推理时反量化后计算。

    这是 "Weight-Only Quantization" 方案：
      - 权重：INT8（显存减半）
      - 激活：FP16/BF16（保持精度）
      - 计算：反量化权重 -> FP16 matmul

    更激进的方案（W8A8）同时量化激活，需要特殊内核支持（如 cutlass）。
    """

    def __init__(
        self,
        weight_q:  torch.Tensor,   # INT8 量化权重
        scales:    torch.Tensor,   # 量化 scale（per-channel: [out_features, 1]）
        bias:      Optional[torch.Tensor] = None,
        per_channel: bool = True,
    ):
        super().__init__()
        self.per_channel = per_channel

        # 注册为 buffer（不参与梯度，随模型 device 移动）
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("scales",   scales)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

        self.in_features  = weight_q.shape[1]
        self.out_features = weight_q.shape[0]

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        per_channel: bool = True,
    ) -> "QuantizedLinear":
        """从标准 nn.Linear 创建量化层。"""
        weight = linear.weight.data.float()

        if per_channel:
            weight_q, scales = AbsMaxQuantizer.quantize_per_channel(weight, axis=0)
        else:
            weight_q, scales = AbsMaxQuantizer.quantize(weight)
            # per-tensor scale 扩展为 [1, 1] 方便统一处理
            scales = scales.unsqueeze(0)

        bias = linear.bias.data if linear.bias is not None else None

        return cls(weight_q, scales, bias, per_channel=per_channel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        反量化权重后做 FP16 matmul。

        x: [..., in_features]
        """
        # 反量化：INT8 -> FP32 -> 转换为输入 dtype
        weight_deq = (
            self.weight_q.to(torch.float32) * self.scales
        ).to(x.dtype)   # [out_features, in_features]

        return nn.functional.linear(x, weight_deq, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"per_channel={self.per_channel}, dtype=INT8"
        )


# =============================================================================
# 3. 手动 INT8 量化入口（替换模型中所有 nn.Linear）
# =============================================================================

def quantize_model_int8_manual(
    model: MiniLLMForCausalLM,
    skip_modules: Tuple[str, ...] = ("lm_head", "embed_tokens"),
    per_channel: bool = True,
) -> MiniLLMForCausalLM:
    """
    将模型中所有 nn.Linear 替换为 QuantizedLinear（INT8）。

    Args:
        model:        待量化的模型
        skip_modules: 不量化的模块名（通常跳过 lm_head 和 embedding）
        per_channel:  是否使用 per-channel 量化

    Returns:
        量化后的模型（in-place 修改）
    """
    quantized_count = 0

    def _replace_linear(module: nn.Module, prefix: str = ""):
        nonlocal quantized_count
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name

            # 跳过指定模块
            if any(skip in full_name for skip in skip_modules):
                logger.debug(f"[Quant] 跳过: {full_name}")
                continue

            if isinstance(child, nn.Linear):
                # 替换为量化版本
                quantized_layer = QuantizedLinear.from_linear(child, per_channel=per_channel)
                setattr(module, name, quantized_layer)
                quantized_count += 1
                logger.debug(f"[Quant] INT8: {full_name} "
                             f"[{child.in_features} -> {child.out_features}]")
            else:
                _replace_linear(child, full_name)

    _replace_linear(model)
    logger.info(f"[Quant] 手动 INT8 量化完成，共替换 {quantized_count} 个线性层")

    return model


# =============================================================================
# 4. bitsandbytes 量化（INT8 / NF4）
# =============================================================================

def quantize_model_bnb(
    model_config: ModelConfig,
    ckpt_path: str,
    load_in_8bit: bool = False,
    load_in_4bit: bool = True,
    bnb_4bit_compute_dtype: torch.dtype = torch.bfloat16,
    bnb_4bit_quant_type: str = "nf4",       # "nf4" 或 "fp4"
    bnb_4bit_use_double_quant: bool = True,  # QLoRA 中的双重量化
) -> MiniLLMForCausalLM:
    """
    使用 bitsandbytes 加载量化模型。

    NF4（Normal Float 4）：
      - 基于正态分布的非均匀 4bit 量化，精度优于 FP4
      - 配合 Double Quantization 进一步压缩 scale 的存储开销
      - 这是 QLoRA 论文的核心技术：https://arxiv.org/abs/2305.14314

    Args:
        load_in_8bit:             使用 LLM.int8() 量化
        load_in_4bit:             使用 NF4/FP4 量化（优先级高于 8bit）
        bnb_4bit_compute_dtype:   量化计算时的激活精度（推荐 bfloat16）
        bnb_4bit_quant_type:      "nf4"（推荐）或 "fp4"
        bnb_4bit_use_double_quant:双重量化，将 scale 也量化，节省约 0.5 bit/param

    Returns:
        量化后的模型
    """
    try:
        import bitsandbytes as bnb
        from transformers import BitsAndBytesConfig
    except ImportError:
        raise ImportError(
            "bitsandbytes 未安装。请运行：pip install bitsandbytes"
        )

    quantization_config = BitsAndBytesConfig(
        load_in_8bit=load_in_8bit and not load_in_4bit,
        load_in_4bit=load_in_4bit,
        bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
    )

    # 先正常加载模型结构，再替换为量化层
    model = MiniLLMForCausalLM(model_config)

    # 加载权重
    if ckpt_path and os.path.exists(ckpt_path):
        state_dict = torch.load(
            os.path.join(ckpt_path, "pytorch_model.bin"),
            map_location="cpu",
        )
        model.load_state_dict(state_dict, strict=False)

    # 将 Linear 替换为 bnb 量化版本
    model = _replace_with_bnb_linear(
        model,
        quantization_config=quantization_config,
        skip_modules=("lm_head", "embed_tokens"),
    )

    logger.info(
        f"[Quant] bitsandbytes 量化完成："
        f"{'INT4(NF4)' if load_in_4bit else 'INT8'}"
    )
    return model


def _replace_with_bnb_linear(
    model: nn.Module,
    quantization_config,
    skip_modules: Tuple[str, ...] = (),
    prefix: str = "",
) -> nn.Module:
    """递归将 nn.Linear 替换为 bnb.nn.Linear4bit 或 Linear8bitLt。"""
    try:
        import bitsandbytes as bnb
    except ImportError:
        raise ImportError("bitsandbytes 未安装")

    for name, module in list(model.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name

        if any(skip in full_name for skip in skip_modules):
            continue

        if isinstance(module, nn.Linear):
            if quantization_config.load_in_4bit:
                new_module = bnb.nn.Linear4bit(
                    module.in_features,
                    module.out_features,
                    bias=module.bias is not None,
                    compute_dtype=quantization_config.bnb_4bit_compute_dtype,
                    compress_statistics=quantization_config.bnb_4bit_use_double_quant,
                    quant_type=quantization_config.bnb_4bit_quant_type,
                )
            else:
                new_module = bnb.nn.Linear8bitLt(
                    module.in_features,
                    module.out_features,
                    bias=module.bias is not None,
                    has_fp16_weights=False,
                    threshold=6.0,
                )
            # 复制权重
            new_module.weight = bnb.nn.Params4bit(
                module.weight.data,
                requires_grad=False,
                quant_type=quantization_config.bnb_4bit_quant_type,
            ) if quantization_config.load_in_4bit else module.weight
            if module.bias is not None:
                new_module.bias = module.bias

            setattr(model, name, new_module)
        else:
            _replace_with_bnb_linear(
                module, quantization_config, skip_modules, full_name
            )

    return model


# =============================================================================
# 5. 量化对比工具
# =============================================================================

class QuantBenchmark:
    """
    量化前后的对比工具，测量：
      - 模型文件大小
      - 推理延迟（单次 forward）
      - 输出精度差异（KL divergence）
    """

    @staticmethod
    def model_size_mb(model: nn.Module) -> float:
        """估算模型参数占用的显存/内存（MB）。"""
        total_bytes = 0
        for name, param in model.named_parameters():
            total_bytes += param.nelement() * param.element_size()
        for name, buf in model.named_buffers():
            total_bytes += buf.nelement() * buf.element_size()
        return total_bytes / (1024 ** 2)

    @staticmethod
    def measure_latency(
        model: nn.Module,
        input_ids: torch.Tensor,
        num_runs: int = 20,
        warmup_runs: int = 5,
    ) -> Dict[str, float]:
        """
        测量推理延迟。

        Returns:
            dict: mean_ms, std_ms, min_ms
        """
        device = next(model.parameters()).device
        input_ids = input_ids.to(device)

        model.eval()
        latencies = []

        with torch.no_grad():
            # Warmup
            for _ in range(warmup_runs):
                _ = model(input_ids=input_ids)
                if device.type == "cuda":
                    torch.cuda.synchronize()

            # 正式测量
            for _ in range(num_runs):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                _ = model(input_ids=input_ids)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                latencies.append((time.perf_counter() - t0) * 1000)

        import statistics
        return {
            "mean_ms": statistics.mean(latencies),
            "std_ms":  statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
            "min_ms":  min(latencies),
        }

    @staticmethod
    def measure_kl_divergence(
        model_fp: nn.Module,
        model_q:  nn.Module,
        input_ids: torch.Tensor,
    ) -> float:
        """
        计算量化模型与原始模型输出分布的 KL 散度。
        KL(fp || q) = Σ p_fp * log(p_fp / p_q)

        较小的 KL 说明量化对输出分布影响小。

        Returns:
            mean_kl: 各 token 位置 KL 散度的均值
        """
        device_fp = next(model_fp.parameters()).device
        device_q  = next(model_q.parameters()).device

        model_fp.eval()
        model_q.eval()

        with torch.no_grad():
            logits_fp = model_fp(input_ids=input_ids.to(device_fp))["logits"]
            logits_q  = model_q (input_ids=input_ids.to(device_q)) ["logits"]

        # 转为概率分布
        probs_fp = torch.softmax(logits_fp.float(), dim=-1)  # [B, S, V]
        probs_q  = torch.softmax(logits_q.float().to(device_fp), dim=-1)

        # KL(fp || q) per token
        kl = (probs_fp * (probs_fp.clamp(min=1e-10).log() - probs_q.clamp(min=1e-10).log()))
        kl = kl.sum(dim=-1)  # [B, S]

        return kl.mean().item()

    @classmethod
    def compare(
        cls,
        model_fp:  nn.Module,
        model_q:   nn.Module,
        input_ids: torch.Tensor,
        model_name_fp: str = "FP32/BF16",
        model_name_q:  str = "INT8",
    ) -> Dict:
        """
        运行完整的量化前后对比，打印报告并返回结果 dict。
        """
        logger.info("=" * 55)
        logger.info("量化对比报告")
        logger.info("=" * 55)

        # 模型大小
        size_fp = cls.model_size_mb(model_fp)
        size_q  = cls.model_size_mb(model_q)
        logger.info(f"{'模型大小':<20} {model_name_fp:>10}: {size_fp:>8.1f} MB")
        logger.info(f"{'模型大小':<20} {model_name_q:>10}: {size_q:>8.1f} MB  "
                    f"({size_q/size_fp*100:.1f}% of original)")

        # 推理延迟
        lat_fp = cls.measure_latency(model_fp, input_ids)
        lat_q  = cls.measure_latency(model_q,  input_ids)
        logger.info(f"{'推理延迟 (mean)':<20} {model_name_fp:>10}: {lat_fp['mean_ms']:>8.2f} ms")
        logger.info(f"{'推理延迟 (mean)':<20} {model_name_q:>10}: {lat_q['mean_ms']:>8.2f} ms  "
                    f"(speedup: {lat_fp['mean_ms']/lat_q['mean_ms']:.2f}x)")

        # KL 散度
        kl = cls.measure_kl_divergence(model_fp, model_q, input_ids)
        logger.info(f"{'KL Divergence':<20} {'fp vs q':>10}: {kl:>8.6f}")

        logger.info("=" * 55)

        return {
            f"size_{model_name_fp}_mb": size_fp,
            f"size_{model_name_q}_mb":  size_q,
            "size_ratio":               size_q / size_fp,
            f"latency_{model_name_fp}_ms": lat_fp["mean_ms"],
            f"latency_{model_name_q}_ms":  lat_q["mean_ms"],
            "speedup":                  lat_fp["mean_ms"] / lat_q["mean_ms"],
            "kl_divergence":            kl,
        }


# =============================================================================
# 6. 统一量化入口
# =============================================================================

def quantize_for_inference(
    model: MiniLLMForCausalLM,
    method: str = "int8_manual",
    **kwargs,
) -> MiniLLMForCausalLM:
    """
    统一量化入口，根据 method 选择量化方案。

    Args:
        model:  待量化的模型（已加载权重）
        method: 量化方法
                "int8_manual"  — 手动 AbsMax INT8（展示原理）
                "int8_bnb"     — bitsandbytes INT8
                "int4_bnb"     — bitsandbytes NF4（推荐用于推理节省显存）

    Returns:
        量化后的模型
    """
    method = method.lower()

    if method == "int8_manual":
        return quantize_model_int8_manual(
            model,
            skip_modules=kwargs.get("skip_modules", ("lm_head", "embed_tokens")),
            per_channel=kwargs.get("per_channel", True),
        )

    elif method == "int8_bnb":
        return _apply_bnb_to_existing_model(model, load_in_8bit=True, load_in_4bit=False)

    elif method == "int4_bnb":
        return _apply_bnb_to_existing_model(model, load_in_8bit=False, load_in_4bit=True)

    else:
        raise ValueError(
            f"未知量化方法: '{method}'，"
            f"可选: 'int8_manual', 'int8_bnb', 'int4_bnb'"
        )


def _apply_bnb_to_existing_model(
    model: MiniLLMForCausalLM,
    load_in_8bit: bool = False,
    load_in_4bit: bool = True,
) -> MiniLLMForCausalLM:
    """对已有模型实例应用 bitsandbytes 量化（不重新加载权重）。"""
    try:
        from transformers import BitsAndBytesConfig
        import bitsandbytes  # noqa: F401
    except ImportError:
        raise ImportError("请安装 bitsandbytes：pip install bitsandbytes")

    config = BitsAndBytesConfig(
        load_in_8bit=load_in_8bit,
        load_in_4bit=load_in_4bit,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    return _replace_with_bnb_linear(
        model, config, skip_modules=("lm_head", "embed_tokens")
    )
