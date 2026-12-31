"""数据准备脚本：清洗 OPUS-100 语料 → 训练 SentencePiece BPE → 缓存分词结果

示例：
    python src/prepare_data.py --data-dir data --max-train 120000 --vocab-size 8000
"""

import argparse
import os
import pickle
import random

from data import (
    load_parquet_pairs,
    read_jsonl,
    tokenize_pairs,
    write_jsonl,
)
from tokenizer import SpmTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--max-train", type=int, default=120000)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = args.data_dir
    raw_dir = os.path.join(data_dir, "raw")
    tok_dir = os.path.join(data_dir, "tokenizer")
    proc_dir = os.path.join(data_dir, "processed")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(tok_dir, exist_ok=True)
    os.makedirs(proc_dir, exist_ok=True)

    splits = {}
    for split in ["train", "val", "test"]:
        pq_path = os.path.join(raw_dir, f"{split}.parquet")
        jsonl_path = os.path.join(raw_dir, f"{split}.jsonl")
        if os.path.exists(jsonl_path):
            pairs = read_jsonl(jsonl_path)
        else:
            print(f"读取并清洗 {pq_path} ...")
            pairs = load_parquet_pairs(
                pq_path,
                max_pairs=args.max_train if split == "train" else 0,
                seed=args.seed,
            )
            write_jsonl(jsonl_path, pairs)
        splits[split] = pairs
        print(f"  {split}: {len(pairs)} 句对")

    # 分别训练中/英 BPE 词表
    tokenizers = {}
    for lang in ["en", "zh"]:
        model_prefix = os.path.join(tok_dir, lang)
        if os.path.exists(model_prefix + ".model"):
            tokenizers[lang] = SpmTokenizer(model_prefix + ".model")
            print(f"复用已有 {lang} 分词器，词表 {tokenizers[lang].vocab_size}")
            continue
        sentences = [p[0] if lang == "en" else p[1] for p in splits["train"]]
        random.Random(args.seed).shuffle(sentences)
        print(f"训练 {lang} SentencePiece BPE（词表 {args.vocab_size}）...")
        tokenizers[lang] = SpmTokenizer.train(
            sentences[:100000],
            model_prefix=model_prefix,
            vocab_size=args.vocab_size,
            character_coverage=0.9999 if lang == "en" else 0.9995,
        )
        print(f"  {lang} 词表大小: {tokenizers[lang].vocab_size}")

    for direction, src_lang, tgt_lang in [("zh2en", "zh", "en"), ("en2zh", "en", "zh")]:
        ddir = os.path.join(proc_dir, direction)
        os.makedirs(ddir, exist_ok=True)
        for split in ["train", "val", "test"]:
            cache_path = os.path.join(ddir, f"{split}.pkl")
            if os.path.exists(cache_path):
                continue
            examples = tokenize_pairs(
                splits[split],
                tokenizers[src_lang],
                tokenizers[tgt_lang],
                direction,
                max_len=args.max_len,
            )
            with open(cache_path, "wb") as f:
                pickle.dump(examples, f)
            print(f"{direction}/{split}: {len(examples)} 条分词样本")
    print("数据准备完成。")


if __name__ == "__main__":
    main()
