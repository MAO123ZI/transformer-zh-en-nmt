"""基于 SentencePiece 的 BPE 分词器封装（中/英各训练一个子词词表）"""

import os
import unicodedata
from typing import Iterable, List

import sentencepiece as spm

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


class SpmTokenizer:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.vocab_size = self.sp.get_piece_size()
        self.pad_id = self.sp.pad_id()
        self.unk_id = self.sp.unk_id()
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> List[int]:
        # 使用 identity 归一化规则（避免 Windows 版 SentencePiece 预编译 charsmap 路径问题），
        # 在 Python 侧统一做 NFKC 归一化，等效于 nmt_nfkc 的主要效果。
        text = unicodedata.normalize("NFKC", text)
        return self.sp.encode(text, out_type=int, add_bos=bos, add_eos=eos)

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        return self.sp.decode(ids)

    @classmethod
    def train(
        cls,
        sentences: Iterable[str],
        model_prefix: str,
        vocab_size: int = 8000,
        character_coverage: float = 0.9995,
        num_threads: int = 4,
    ) -> "SpmTokenizer":
        """使用 SentencePieceTrainer 从文本迭代器训练 BPE 模型"""
        os.makedirs(os.path.dirname(os.path.abspath(model_prefix)), exist_ok=True)
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(sentences),
            model_prefix=model_prefix,
            model_type="bpe",
            normalization_rule_name="identity",
            vocab_size=vocab_size,
            character_coverage=character_coverage,
            pad_id=PAD_ID,
            unk_id=UNK_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            unk_surface="\u200b",
            num_threads=num_threads,
            hard_vocab_limit=False,
            shuffle_input_sentence=True,
            input_sentence_size=500000,
            max_sentence_length=4096,
            train_extremely_large_corpus=False,
            add_dummy_prefix=True,
            byte_fallback=True,
        )
        return cls(model_prefix + ".model")
