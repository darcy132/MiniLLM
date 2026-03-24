"""
eval/perplexity.py — 困惑度（Perplexity）评估脚本

PPL = exp(-1/N * Σ log P(token_i | context))

支持：
  - 标准 PPL 评估（整段文本滑动窗口）
  - 量化模型 vs 原始模型 PPL 对比
  - 多数据集批量评估

使用方式：
    python eval/perplexity.py \
        --ckpt_path  checkpoints/sft/checkpoint-1000 \
        --data_path  data/eval.jsonl \
        --tokenizer  path/to/tokenizer.model \
        --model_size 100M \
        --stride     512
"""

import os
import sys
import math
import logging
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader, Dataset
from accelerate import Accelerator

from model.config import get_config
from model.transformer import MiniLLMForCausalLM
from data.dataset import MiniLLMTokenizer

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# =============================================================================
# 滑动窗口 PPL 数据集
# =============================================================================

class SlidingWindowDataset(Dataset):
    """
    滑动窗口切割长文本，用于 PPL 评估。

    相比直接截断，滑动窗口能利用更长的上下文：
      window: [0, max_len)，[stride, stride+max_len)，...

    只对每个窗口的最后 (max_len - stride) 个 token 计算 loss，
    前 stride 个 token 作为 context（不计入 PPL）。
    """

    def __init__(
        self,
        token_ids: list,
        max_seq_length: int = 2048,
        stride: int = 512,
    ):
        self.token_ids     = token_ids
        self.max_seq_length = max_seq_length
        self.stride        = stride

        # 构建窗口起始位置列表
        self.starts = list(range(0, len(token_ids) - max_seq_length + 1, stride))
        if not self.starts:
            # 文本较短，只有一个窗口
            self.starts = [0]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict:
        start = self.starts[idx]
        end   = min(start + self.max_seq_length, len(self.token_ids))

        chunk = self.token_ids[start:end]

        # padding 到 max_seq_length
        pad_len        = self.max_seq_length - len(chunk)
        input_ids      = chunk + [0] * pad_len
        attention_mask = [1]   * len(chunk) + [0] * pad_len

        # labels：只对非 context 部分（后 max_len - stride 个位置）计算
        # context 部分（前 stride 个 token）设为 -100
        if idx == 0:
            # 第一个窗口：所有 token 都计算
            context_len = 0
        else:
            context_len = min(self.stride, len(chunk))

        labels = [-100] * context_len + chunk[context_len:]
        labels = labels + [-100] * pad_len  # padding 位置不计

        return {
            "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels":         torch.tensor(labels,         dtype=torch.long),
        }


# =============================================================================
# PPL 评估核心函数
# =============================================================================

@torch.no_grad()
def evaluate_perplexity(
    model: MiniLLMForCausalLM,
    token_ids: list,
    max_seq_length: int = 2048,
    stride: int = 512,
    batch_size: int = 4,
    device: torch.device = None,
) -> dict:
    """
    对 token_ids 计算滑动窗口 PPL。

    Returns:
        dict:
          ppl:        float，困惑度
          nll:        float，平均负对数似然
          num_tokens: int，参与计算的 token 数
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    dataset = SlidingWindowDataset(
        token_ids=token_ids,
        max_seq_length=max_seq_length,
        stride=stride,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    total_nll    = 0.0
    total_tokens = 0

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        # lm_loss 是均值，需要还原为总 NLL
        lm_loss = outputs["lm_loss"]
        if lm_loss is None:
            continue

        # 统计本 batch 中有效 token 数（labels != -100）
        num_valid = (labels[:, 1:] != -100).sum().item()  # shift 后的有效 token
        if num_valid == 0:
            continue

        total_nll    += lm_loss.item() * num_valid
        total_tokens += num_valid

    if total_tokens == 0:
        return {"ppl": float("inf"), "nll": float("inf"), "num_tokens": 0}

    avg_nll = total_nll / total_tokens
    try:
        ppl = math.exp(avg_nll)
    except OverflowError:
        ppl = float("inf")

    return {
        "ppl":        ppl,
        "nll":        avg_nll,
        "num_tokens": total_tokens,
    }


# =============================================================================
# 量化对比评估
# =============================================================================

def evaluate_quantization_ppl(
    model_config,
    ckpt_path: str,
    token_ids: list,
    tokenizer,
    max_seq_length: int = 2048,
    stride: int = 512,
    batch_size: int = 2,
):
    """
    分别评估原始模型和量化模型的 PPL，输出对比报告。
    """
    from utils.quantization import quantize_for_inference, QuantBenchmark

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 原始模型 ---------------------------------------------------------- #
    logger.info("加载原始模型（BF16）...")
    model_fp = MiniLLMForCausalLM(model_config).to(device)
    if ckpt_path:
        state = torch.load(
            os.path.join(ckpt_path, "pytorch_model.bin"),
            map_location=device,
        )
        model_fp.load_state_dict(state, strict=False)
    model_fp = model_fp.to(torch.bfloat16)

    result_fp = evaluate_perplexity(
        model_fp, token_ids, max_seq_length, stride, batch_size, device
    )
    logger.info(f"[BF16]  PPL = {result_fp['ppl']:.2f}  "
                f"NLL = {result_fp['nll']:.4f}  "
                f"tokens = {result_fp['num_tokens']}")

    # ---- INT8 量化模型 ----------------------------------------------------- #
    logger.info("量化为 INT8...")
    model_int8 = quantize_for_inference(model_fp, method="int8_manual")

    result_int8 = evaluate_perplexity(
        model_int8, token_ids, max_seq_length, stride, batch_size, device
    )
    logger.info(f"[INT8]  PPL = {result_int8['ppl']:.2f}  "
                f"NLL = {result_int8['nll']:.4f}  "
                f"tokens = {result_int8['num_tokens']}")

    # ---- 大小对比 ---------------------------------------------------------- #
    size_fp   = QuantBenchmark.model_size_mb(model_fp)
    size_int8 = QuantBenchmark.model_size_mb(model_int8)

    logger.info("=" * 50)
    logger.info(f"BF16  大小: {size_fp:.1f} MB   PPL: {result_fp['ppl']:.2f}")
    logger.info(f"INT8  大小: {size_int8:.1f} MB  "
                f"({size_int8/size_fp*100:.1f}%)  "
                f"PPL: {result_int8['ppl']:.2f}  "
                f"(+{result_int8['ppl']-result_fp['ppl']:.2f})")
    logger.info("=" * 50)

    return {
        "fp_ppl":   result_fp["ppl"],
        "int8_ppl": result_int8["ppl"],
        "ppl_delta": result_int8["ppl"] - result_fp["ppl"],
        "size_fp_mb":   size_fp,
        "size_int8_mb": size_int8,
        "compression_ratio": size_fp / size_int8,
    }


# =============================================================================
# CLI 入口
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="MiniLLM PPL 评估")

    parser.add_argument("--ckpt_path",      type=str, required=True)
    parser.add_argument("--data_path",      type=str, required=True,
                        help="评估数据 JSONL，每行含 'text' 字段")
    parser.add_argument("--tokenizer",      type=str, required=True)
    parser.add_argument("--tokenizer_backend", type=str, default="sentencepiece")
    parser.add_argument("--model_size",     type=str, default="100M")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--stride",         type=int, default=512,
                        help="滑动窗口步长，越小 PPL 越准确但越慢")
    parser.add_argument("--batch_size",     type=int, default=4)
    parser.add_argument("--compare_quant",  action="store_true",
                        help="同时评估 INT8 量化模型并输出对比")
    parser.add_argument("--max_tokens",     type=int, default=500000,
                        help="最多使用多少 token 评估（-1 表示全部）")

    return parser.parse_args()


def main():
    args = parse_args()

    import json
    model_config = get_config(args.model_size)
    tokenizer    = MiniLLMTokenizer(args.tokenizer, backend=args.tokenizer_backend)
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 读取评估数据并 tokenize ------------------------------------------ #
    all_tokens = []
    with open(args.data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                text = json.loads(line).get("text", "")
                ids  = tokenizer.encode(text, add_bos=True, add_eos=True)
                all_tokens.extend(ids)
            except Exception:
                continue

            if args.max_tokens > 0 and len(all_tokens) >= args.max_tokens:
                all_tokens = all_tokens[:args.max_tokens]
                break

    logger.info(f"评估 token 数: {len(all_tokens):,}")

    if args.compare_quant:
        # 量化对比模式
        evaluate_quantization_ppl(
            model_config=model_config,
            ckpt_path=args.ckpt_path,
            token_ids=all_tokens,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            stride=args.stride,
            batch_size=args.batch_size,
        )
    else:
        # 标准 PPL 评估
        model = MiniLLMForCausalLM(model_config).to(device)
        state = torch.load(
            os.path.join(args.ckpt_path, "pytorch_model.bin"),
            map_location=device,
        )
        model.load_state_dict(state, strict=False)
        model = model.to(torch.bfloat16)

        result = evaluate_perplexity(
            model=model,
            token_ids=all_tokens,
            max_seq_length=args.max_seq_length,
            stride=args.stride,
            batch_size=args.batch_size,
            device=device,
        )
        logger.info(f"PPL = {result['ppl']:.2f}  |  "
                    f"NLL = {result['nll']:.4f}  |  "
                    f"tokens = {result['num_tokens']:,}")


if __name__ == "__main__":
    main()
