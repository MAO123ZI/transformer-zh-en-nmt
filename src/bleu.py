"""语料级 BLEU-4 实现（Papineni et al., 2002；含 brevity penalty 与平滑）"""

import math
from collections import Counter
from typing import List, Sequence, Tuple

from data import bleu_tokenize


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(
    hypotheses: List[str],
    references: List[str],
    lang: str = "en",
    max_n: int = 4,
    smooth: bool = True,
) -> Tuple[float, List[float], float]:
    """
    返回 (BLEU-4, [p1, p2, p3, p4], brevity_penalty)。
    smooth=True 使用平滑计数（当某阶 n-gram 匹配为 0 时分子 +1），
    避免早期训练出现全 0 导致无法观察趋势。
    """
    assert len(hypotheses) == len(references)
    hyps = [bleu_tokenize(h, lang) for h in hypotheses]
    refs = [bleu_tokenize(r, lang) for r in references]

    clipped = [0] * max_n
    total_hyp = [0] * max_n
    total_ref = [0] * max_n
    c_len = 0
    r_len = 0

    for h, r in zip(hyps, refs):
        c_len += len(h)
        r_len += len(r)
        for n in range(1, max_n + 1):
            h_ng = _ngrams(h, n)
            r_ng = _ngrams(r, n)
            total_hyp[n - 1] += sum(h_ng.values())
            total_ref[n - 1] += sum(r_ng.values())
            clipped[n - 1] += sum((h_ng & r_ng).values())

    precisions = []
    log_prec_sum = 0.0
    for n in range(1, max_n + 1):
        num = clipped[n - 1] + (1 if smooth else 0)
        den = max(total_hyp[n - 1] + (1 if smooth else 0), 1)
        p = num / den if den > 0 else 0.0
        precisions.append(p)
        log_prec_sum += math.log(max(p, 1e-12)) / max_n

    bp = 1.0 if c_len > r_len else math.exp(1 - r_len / max(c_len, 1))
    # 惯例以 0–100 分制报告 BLEU（与 sacrebleu 一致）
    bleu = 100.0 * bp * math.exp(log_prec_sum)
    return bleu, precisions, bp
