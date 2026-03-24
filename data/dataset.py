"""
MiniLLM Data Pipeline
覆盖：
  - Tokenizer 封装（基于 sentencepiece / tiktoken）
  - PretrainDataset：流式加载 + token packing（不浪费任何 token）
  - SFTDataset：Instruction 格式，mask prompt loss
  - DPODataset：chosen / rejected 对
  - 统一 collate_fn
"""

import os
import json
import random
import logging
from typing import Dict, List, Optional, Iterator

import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset

logger = logging.getLogger(__name__)

# =============================================================================
# 特殊 Token 常量
# =============================================================================

IGNORE_INDEX   = -100      # CrossEntropyLoss 忽略标记
BOS_TOKEN_ID   = 1         # <s>
EOS_TOKEN_ID   = 2         # </s>
PAD_TOKEN_ID   = 0         # <pad>

# Prompt 模板（与 LLaMA-2 Chat 对齐）
PROMPT_TEMPLATE = (
    "<s>[INST] {system}\n\n{user} [/INST] {assistant}</s>"
)
PROMPT_TEMPLATE_NO_SYS = (
    "<s>[INST] {user} [/INST] {assistant}</s>"
)


# =============================================================================
# Tokenizer 封装
# =============================================================================

class MiniLLMTokenizer:
    """
    轻量 Tokenizer 封装，支持两种后端：
      - sentencepiece（训练自定义词表，推荐用于 pretrain）
      - transformers AutoTokenizer（直接复用现有词表，如 LLaMA tokenizer）

    统一接口：encode / decode / batch_encode
    """

    def __init__(self, model_path: str, backend: str = "sentencepiece"):
        """
        Args:
            model_path: tokenizer 模型路径
                        sentencepiece: .model 文件路径
                        transformers:  模型目录或 HF hub name
            backend:    "sentencepiece" 或 "transformers"
        """
        self.backend = backend
        self.bos_id  = BOS_TOKEN_ID
        self.eos_id  = EOS_TOKEN_ID
        self.pad_id  = PAD_TOKEN_ID

        if backend == "sentencepiece":
            import sentencepiece as spm
            self.sp = spm.SentencePieceProcessor()
            self.sp.Load(model_path)
            self.vocab_size = self.sp.GetPieceSize()

        elif backend == "transformers":
            from transformers import AutoTokenizer
            self.hf_tok = AutoTokenizer.from_pretrained(model_path)
            self.hf_tok.pad_token = self.hf_tok.eos_token
            self.vocab_size = len(self.hf_tok)
            # 对齐特殊 token id
            self.bos_id = self.hf_tok.bos_token_id or BOS_TOKEN_ID
            self.eos_id = self.hf_tok.eos_token_id or EOS_TOKEN_ID
            self.pad_id = self.hf_tok.pad_token_id  or PAD_TOKEN_ID

        else:
            raise ValueError(f"不支持的 backend: {backend}")

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        if self.backend == "sentencepiece":
            ids = self.sp.Encode(text)
        else:
            ids = self.hf_tok.encode(text, add_special_tokens=False)

        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        if self.backend == "sentencepiece":
            return self.sp.Decode(ids)
        else:
            return self.hf_tok.decode(ids, skip_special_tokens=True)

    def batch_encode(
        self,
        texts: List[str],
        max_length: int,
        padding: bool = True,
        truncation: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        批量编码，返回 input_ids 和 attention_mask。
        用于 SFT / DPO 的 collate_fn。
        """
        all_ids = [self.encode(t, add_bos=True, add_eos=True) for t in texts]

        if truncation:
            all_ids = [ids[:max_length] for ids in all_ids]

        max_len = max(len(ids) for ids in all_ids)

        input_ids      = []
        attention_mask = []

        for ids in all_ids:
            pad_len = max_len - len(ids)
            if padding:
                input_ids.append(ids + [self.pad_id] * pad_len)
                attention_mask.append([1] * len(ids) + [0] * pad_len)
            else:
                input_ids.append(ids)
                attention_mask.append([1] * len(ids))

        return {
            "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


# =============================================================================
# Pretrain Dataset（Token Packing，流式）
# =============================================================================

class PretrainDataset(IterableDataset):
    """
    预训练数据集。

    核心设计：Token Packing
      将多条文本的 token 流拼接成连续的序列，再按 max_seq_length 切块。
      每个训练样本都是满长度的，不存在浪费的 padding。

    数据格式（JSONL）：
      每行一个 JSON 对象，包含 "text" 字段。
      {"text": "这是一段训练文本..."}

    支持多卡分片：
      IterableDataset 需要配合 worker_init_fn 或手动分片，
      这里通过 shard_id / num_shards 参数支持多进程不重复读取。
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: MiniLLMTokenizer,
        max_seq_length: int = 2048,
        shard_id: int = 0,
        num_shards: int = 1,
        shuffle_buffer: int = 10000,
        seed: int = 42,
    ):
        super().__init__()
        self.data_path      = data_path
        self.tokenizer      = tokenizer
        self.max_seq_length = max_seq_length
        self.shard_id       = shard_id
        self.num_shards     = num_shards
        self.shuffle_buffer = shuffle_buffer
        self.seed           = seed

    def _read_jsonl(self) -> Iterator[str]:
        """流式读取 JSONL 文件，按 shard 分片。"""
        with open(self.data_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                # 简单轮询分片：第 shard_id 个 worker 处理 line_idx % num_shards == shard_id 的行
                if line_idx % self.num_shards != self.shard_id:
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    yield obj.get("text", "")
                except json.JSONDecodeError:
                    continue

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """
        无限循环生成 packed 训练样本。

        算法：
          1. 维护一个 token buffer
          2. 不断读取文本并 tokenize，追加到 buffer
          3. 当 buffer 长度 >= max_seq_length + 1 时，切出一个样本
             （+1 是因为 label 需要 shift，所以实际需要 seq_len+1 个 token）
        """
        rng = random.Random(self.seed + self.shard_id)
        token_buffer: List[int] = []
        shuffle_buf: List[str]  = []

        def flush_shuffle():
            """从 shuffle buffer 中随机抽取文本并 tokenize 到 token_buffer。"""
            rng.shuffle(shuffle_buf)
            for text in shuffle_buf:
                if text:
                    ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
                    token_buffer.extend(ids)
            shuffle_buf.clear()

        chunk_size = self.max_seq_length + 1  # seq_len + 1（label shift）

        while True:  # 无限循环，支持多 epoch
            for text in self._read_jsonl():
                shuffle_buf.append(text)

                if len(shuffle_buf) >= self.shuffle_buffer:
                    flush_shuffle()

                # 切出完整的样本
                while len(token_buffer) >= chunk_size:
                    chunk = token_buffer[:chunk_size]
                    token_buffer = token_buffer[chunk_size:]

                    input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
                    labels    = torch.tensor(chunk[1:],  dtype=torch.long)

                    yield {
                        "input_ids":      input_ids,
                        "attention_mask": torch.ones_like(input_ids),
                        "labels":         labels,
                    }

            # 处理末尾残留的 shuffle buffer
            if shuffle_buf:
                flush_shuffle()


# =============================================================================
# SFT Dataset
# =============================================================================

class SFTDataset(Dataset):
    """
    监督微调数据集。

    数据格式（JSONL）：
      {"instruction": "...", "input": "...", "output": "..."}
      或
      {"system": "...", "user": "...", "assistant": "..."}

    核心设计：Prompt Masking
      只对 assistant 回复部分计算 loss，prompt 部分设为 IGNORE_INDEX(-100)。
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: MiniLLMTokenizer,
        max_seq_length: int = 2048,
    ):
        self.tokenizer      = tokenizer
        self.max_seq_length = max_seq_length
        self.samples        = self._load(data_path)
        logger.info(f"[SFTDataset] 加载 {len(self.samples)} 条样本，来自 {data_path}")

    def _load(self, data_path: str) -> List[Dict]:
        samples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return samples

    def _format_sample(self, sample: Dict) -> tuple:
        """
        将原始样本格式化为 (prompt_str, response_str)。
        支持两种数据格式。
        """
        if "user" in sample:
            # 格式一：system / user / assistant
            system    = sample.get("system", "You are a helpful assistant.")
            user      = sample["user"]
            assistant = sample.get("assistant", "")
        else:
            # 格式二：instruction / input / output（Alpaca 风格）
            instruction = sample.get("instruction", "")
            inp         = sample.get("input", "")
            user        = f"{instruction}\n{inp}".strip() if inp else instruction
            assistant   = sample.get("output", "")
            system      = "You are a helpful assistant."

        prompt = f"<s>[INST] {system}\n\n{user} [/INST] "
        return prompt, assistant

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        prompt_str, response_str = self._format_sample(sample)

        # 分别 tokenize prompt 和 response
        prompt_ids   = self.tokenizer.encode(prompt_str,   add_bos=False, add_eos=False)
        response_ids = self.tokenizer.encode(response_str, add_bos=False, add_eos=True)

        # 拼接
        input_ids = prompt_ids + response_ids

        # Truncation
        if len(input_ids) > self.max_seq_length:
            input_ids = input_ids[:self.max_seq_length]

        # Labels：prompt 部分设为 IGNORE_INDEX，只计算 response 的 loss
        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = (
            [IGNORE_INDEX] * prompt_len
            + input_ids[prompt_len:]
        )

        # Padding（到 max_seq_length）
        seq_len  = len(input_ids)
        pad_len  = self.max_seq_length - seq_len
        input_ids      = input_ids + [PAD_TOKEN_ID] * pad_len
        labels         = labels    + [IGNORE_INDEX] * pad_len
        attention_mask = [1] * seq_len + [0] * pad_len

        return {
            "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels":         torch.tensor(labels,         dtype=torch.long),
        }


# =============================================================================
# DPO Dataset
# =============================================================================

class DPODataset(Dataset):
    """
    DPO 偏好数据集。

    数据格式（JSONL）：
      {
        "prompt":   "用户的问题...",
        "chosen":   "更好的回答...",
        "rejected": "更差的回答..."
      }

    每条样本返回 chosen 和 rejected 两路完整的 token 序列。
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: MiniLLMTokenizer,
        max_seq_length: int = 2048,
    ):
        self.tokenizer      = tokenizer
        self.max_seq_length = max_seq_length
        self.samples        = self._load(data_path)
        logger.info(f"[DPODataset] 加载 {len(self.samples)} 条样本，来自 {data_path}")

    def _load(self, data_path: str) -> List[Dict]:
        samples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "prompt" in obj and "chosen" in obj and "rejected" in obj:
                        samples.append(obj)
                except json.JSONDecodeError:
                    continue
        return samples

    def _encode_pair(
        self,
        prompt: str,
        response: str,
    ) -> Dict[str, torch.Tensor]:
        """
        将 (prompt, response) 编码为模型输入。
        prompt 部分 labels 设为 IGNORE_INDEX，只计算 response 的 loss。
        """
        prompt_ids   = self.tokenizer.encode(
            f"<s>[INST] {prompt} [/INST] ", add_bos=False, add_eos=False
        )
        response_ids = self.tokenizer.encode(response, add_bos=False, add_eos=True)

        input_ids  = (prompt_ids + response_ids)[:self.max_seq_length]
        prompt_len = min(len(prompt_ids), len(input_ids))

        labels = (
            [IGNORE_INDEX] * prompt_len
            + input_ids[prompt_len:]
        )

        seq_len = len(input_ids)
        pad_len = self.max_seq_length - seq_len
        input_ids      = input_ids + [PAD_TOKEN_ID] * pad_len
        labels         = labels    + [IGNORE_INDEX] * pad_len
        attention_mask = [1] * seq_len + [0] * pad_len

        return {
            "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels":         torch.tensor(labels,         dtype=torch.long),
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample   = self.samples[idx]
        prompt   = sample["prompt"]
        chosen   = sample["chosen"]
        rejected = sample["rejected"]

        chosen_enc   = self._encode_pair(prompt, chosen)
        rejected_enc = self._encode_pair(prompt, rejected)

        return {
            "chosen_input_ids":        chosen_enc["input_ids"],
            "chosen_attention_mask":   chosen_enc["attention_mask"],
            "chosen_labels":           chosen_enc["labels"],
            "rejected_input_ids":      rejected_enc["input_ids"],
            "rejected_attention_mask": rejected_enc["attention_mask"],
            "rejected_labels":         rejected_enc["labels"],
        }


# =============================================================================
# DataLoader 工厂
# =============================================================================

def build_dataloader(
    dataset,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    shuffle: bool = True,
    collate_fn=None,
) -> DataLoader:
    """
    统一的 DataLoader 构建入口。
    IterableDataset（PretrainDataset）不传 shuffle，由内部 shuffle buffer 处理。
    """
    is_iterable = isinstance(dataset, IterableDataset)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and not is_iterable),
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=True,    # 训练时丢弃最后不完整的 batch，保证 shape 一致
    )
