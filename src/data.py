"""平行语料读取、清洗、分词缓存与 PyTorch Dataset/Collate"""

import json
import os
import random
import re
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset, Sampler

from tokenizer import BOS_ID, EOS_ID, PAD_ID


def clean_pair(en: str, zh: str) -> Tuple[str, str] | None:
    """基础清洗：去控制字符、过滤过长/过短/比例失衡的句子对"""
    if not isinstance(en, str) or not isinstance(zh, str):
        return None
    en = re.sub(r"[\x00-\x1f\x7f]", " ", en).strip()
    zh = re.sub(r"[\x00-\x1f\x7f]", " ", zh).strip()
    zh = re.sub(r"\s+", " ", zh)
    en = re.sub(r"\s+", " ", en)

    en_words = en.split()
    zh_len = len(zh)
    if not (3 <= len(en_words) <= 80 and 2 <= zh_len <= 150):
        return None
    ratio = zh_len / max(len(en_words), 1)
    if ratio > 12 or ratio < 0.4:
        return None
    if len(re.findall(r"[\u4e00-\u9fff]", zh)) < max(1, zh_len // 4):
        return None
    if len(re.findall(r"[A-Za-z]", en)) < max(1, len(en) // 4):
        return None
    return en, zh


def load_parquet_pairs(path: str, max_pairs: int = 0, seed: int = 42) -> List[Tuple[str, str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["translation"])
    col = table.column("translation").to_pylist()
    pairs = []
    for item in col:
        if isinstance(item, dict):
            en, zh = item.get("en"), item.get("zh")
        else:
            continue
        cleaned = clean_pair(en, zh)
        if cleaned is not None:
            pairs.append(cleaned)
    if max_pairs and len(pairs) > max_pairs:
        rng = random.Random(seed)
        rng.shuffle(pairs)
        pairs = pairs[:max_pairs]
    return pairs


def write_jsonl(path: str, pairs: List[Tuple[str, str]]):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for en, zh in pairs:
            f.write(json.dumps({"en": en, "zh": zh}, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[Tuple[str, str]]:
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pairs.append((d["en"], d["zh"]))
    return pairs


def tokenize_pairs(
    pairs: List[Tuple[str, str]],
    src_tok,
    tgt_tok,
    direction: str,
    max_len: int = 80,
) -> List[Tuple[List[int], List[int]]]:
    """返回 (src_ids, tgt_ids)，其中 tgt_ids 已包含 <bos> 与 <eos>"""
    out = []
    for en, zh in pairs:
        src_text, tgt_text = (zh, en) if direction == "zh2en" else (en, zh)
        src_ids = src_tok.encode(src_text)
        tgt_ids = tgt_tok.encode(tgt_text, bos=True, eos=True)
        if not (2 <= len(src_ids) <= max_len and 3 <= len(tgt_ids) <= max_len):
            continue
        out.append((src_ids, tgt_ids))
    return out


class TranslationDataset(Dataset):
    def __init__(self, examples: List[Tuple[List[int], List[int]]]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class LengthBucketBatchSampler(Sampler):
    """
    长度分桶批采样器：在保持整体随机性的前提下，将长度相近的样本放入同一批次，
    显著减少 padding 浪费，提高 GPU 利用率。
    """

    def __init__(self, examples, batch_size: int, seed: int = 42, mega_mult: int = 50):
        self.lengths = [max(len(s), len(t)) for s, t in examples]
        self.batch_size = batch_size
        self.seed = seed
        self.mega_size = batch_size * mega_mult
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches = []
        for start in range(0, len(indices), self.mega_size):
            chunk = indices[start : start + self.mega_size]
            chunk.sort(key=lambda i: self.lengths[i])
            for b in range(0, len(chunk) - self.batch_size + 1, self.batch_size):
                batches.append(chunk[b : b + self.batch_size])
        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self):
        return len(self.lengths) // self.batch_size


def make_collate_fn(pad_idx: int = PAD_ID):
    def collate(batch: List[Tuple[List[int], List[int]]]) -> Dict[str, torch.Tensor]:
        src_seqs = [torch.tensor(s, dtype=torch.long) for s, _ in batch]
        # 解码器输入 = tgt[:-1]，标签 = tgt[1:]（teacher forcing 右移一位）
        tgt_in = [torch.tensor(t[:-1], dtype=torch.long) for _, t in batch]
        tgt_out = [torch.tensor(t[1:], dtype=torch.long) for _, t in batch]

        src = torch.nn.utils.rnn.pad_sequence(src_seqs, batch_first=True, padding_value=pad_idx)
        tgt = torch.nn.utils.rnn.pad_sequence(tgt_in, batch_first=True, padding_value=pad_idx)
        label = torch.nn.utils.rnn.pad_sequence(tgt_out, batch_first=True, padding_value=pad_idx)
        return {"src": src, "tgt": tgt, "label": label}

    return collate


def bleu_tokenize(text: str, lang: str) -> List[str]:
    """BLEU 分词：英文按词，中文按汉字（与 sacrebleu 的 zh 分词口径一致）"""
    if lang == "zh":
        return [c for c in text.strip() if not c.isspace()]
    return re.findall(r"[a-z0-9]+|[^\s\w]", text.lower())
