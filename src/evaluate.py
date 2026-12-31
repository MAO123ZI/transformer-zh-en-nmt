"""在测试集上评估 BLEU-4（贪心 vs 束搜索）并输出样例与报告数据

示例：
    python src/evaluate.py --direction zh2en --out-dir outputs/zh2en
"""

import argparse
import json
import os

import torch
import torch.nn as nn

from bleu import corpus_bleu
from data import read_jsonl
from decode import beam_search, greedy_decode
from tokenizer import PAD_ID, SpmTokenizer
from translate import load_model


@torch.no_grad()
def decode_all(model, raw_pairs, src_tok, tgt_tok, direction, beam_size, max_len, device):
    src_texts = [p[1] if direction == "zh2en" else p[0] for p in raw_pairs]
    refs = [p[0] if direction == "zh2en" else p[1] for p in raw_pairs]
    hyps = []
    batch_size = 32
    for start in range(0, len(src_texts), batch_size):
        chunk = src_texts[start : start + batch_size]
        ids = [src_tok.encode(t)[: max_len - 2] or [src_tok.unk_id] for t in chunk]
        src = nn.utils.rnn.pad_sequence(
            [torch.tensor(x, dtype=torch.long) for x in ids],
            batch_first=True, padding_value=PAD_ID,
        ).to(device)
        if beam_size <= 1:
            out = greedy_decode(model, src, src_tok.bos_id, src_tok.eos_id, PAD_ID, max_len)
            out_ids = [
                [t for t in row if t not in (PAD_ID, src_tok.bos_id, src_tok.eos_id)]
                for row in out.tolist()
            ]
        else:
            out_ids = beam_search(
                model, src, src_tok.bos_id, src_tok.eos_id, PAD_ID,
                beam_size=beam_size, max_len=max_len,
            )
        hyps.extend([tgt_tok.decode(ids, skip_special=True) for ids in out_ids])
    return hyps, refs, src_texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=["zh2en", "en2zh"], default="zh2en")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=80)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join("outputs", args.direction)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(out_dir, device, args.ckpt)
    src_tok = SpmTokenizer(os.path.join(args.data_dir, "tokenizer", cfg["src_lang"] + ".model"))
    tgt_tok = SpmTokenizer(os.path.join(args.data_dir, "tokenizer", cfg["tgt_lang"] + ".model"))
    pairs = read_jsonl(os.path.join(args.data_dir, "raw", "test.jsonl"))[: args.max_samples]
    tgt_lang = cfg["tgt_lang"]

    results = {"direction": args.direction, "num_samples": len(pairs), "checkpoint": args.ckpt}
    for name, beam in [("greedy", 1), ("beam4", args.beam_size)]:
        hyps, refs, srcs = decode_all(
            model, pairs, src_tok, tgt_tok, args.direction, beam, args.max_len, device
        )
        bleu, precs, bp = corpus_bleu(hyps, refs, lang=tgt_lang, smooth=False)
        bleu_s, _, _ = corpus_bleu(hyps, refs, lang=tgt_lang, smooth=True)
        results[name] = {
            "bleu4": round(bleu, 2),
            "bleu4_smoothed": round(bleu_s, 2),
            "precisions": [round(p, 4) for p in precs],
            "bp": round(bp, 4),
        }
        print(
            f"[{args.direction}] {name}: BLEU-4 = {bleu:.2f} (smoothed {bleu_s:.2f}) "
            f"| p1-p4 {[round(p,3) for p in precs]} | BP {bp:.3f}"
        )
        if name == "beam4":
            # 尝试用 sacrebleu 交叉验证（中文用 char 分词）
            try:
                import sacrebleu
                tok = "zh" if tgt_lang == "zh" else "13a"
                sb = sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok)
                results[name]["sacrebleu"] = round(sb.score, 2)
                print(f"  sacrebleu 交叉验证 ({tok}): {sb.score:.2f}")
            except Exception as e:
                print(f"  sacrebleu 不可用: {e}")
            results["samples"] = [
                {"src": s, "ref": r, "hyp": h} for s, r, h in zip(srcs[:10], refs[:10], hyps[:10])
            ]
            print("\n样例翻译：")
            for s, r, h in list(zip(srcs, refs, hyps))[:5]:
                print(f"  SRC: {s[:100]}")
                print(f"  REF: {r[:100]}")
                print(f"  HYP: {h[:100]}\n")

    with open(os.path.join(out_dir, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("评估结果已保存:", os.path.join(out_dir, "evaluation.json"))


if __name__ == "__main__":
    main()
