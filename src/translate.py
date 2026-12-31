"""翻译推理与注意力可视化

示例：
    python src/translate.py --direction zh2en --text "我喜欢学习机器学习。" --visualize
    python src/translate.py --direction en2zh --file inputs.txt --beam-size 4
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from decode import beam_search, greedy_decode
from model import Transformer
from tokenizer import SpmTokenizer


def load_model(out_dir: str, device: torch.device, ckpt_name: str = "best.pt"):
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    model = Transformer(
        src_vocab_size=cfg["src_vocab_size"],
        tgt_vocab_size=cfg["tgt_vocab_size"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        d_ff=cfg["d_ff"],
        max_len=cfg["max_len"],
        dropout=0.0,
        pad_idx=cfg["pad_idx"],
    ).to(device)
    ckpt = torch.load(os.path.join(out_dir, ckpt_name), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def setup_font():
    for font in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]:
        try:
            matplotlib.font_manager.findfont(font, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [font]
            plt.rcParams["axes.unicode_minus"] = False
            return font
        except Exception:
            continue
    return "DejaVu Sans"


def visualize_attention(
    model,
    src_ids,
    tgt_ids,
    src_tok,
    tgt_tok,
    out_path: str,
    kind: str = "decoder_cross",
    layer: int = -1,
    head: int = 0,
):
    """绘制指定层/头的注意力权重热力图"""
    setup_font()
    src = torch.tensor([src_ids], dtype=torch.long, device=next(model.parameters()).device)
    tgt = torch.tensor([tgt_ids], dtype=torch.long, device=next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        _, attns = model(src, tgt, need_weights=True)
    weights = attns[kind][layer][0, head].cpu().numpy()

    src_labels = [src_tok.decode([i], skip_special=True).replace("▁", " ") for i in src_ids]
    tgt_labels = [tgt_tok.decode([i], skip_special=True).replace("▁", " ") for i in tgt_ids]

    fig, ax = plt.subplots(figsize=(max(6, len(src_labels) * 0.7), max(4, len(tgt_labels) * 0.55)))
    im = ax.imshow(weights, cmap="viridis", aspect="auto", vmin=0, vmax=max(weights.max(), 0.01))
    ax.set_xticks(range(len(src_labels)))
    ax.set_xticklabels(src_labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(tgt_labels)))
    ax.set_yticklabels(tgt_labels, fontsize=8)
    ax.set_xlabel("Source tokens (Encoder)" if kind == "decoder_cross" else "Source tokens")
    ax.set_ylabel("Target tokens (Decoder)" if kind == "decoder_cross" else "Source tokens")
    title = f"{kind} attention | layer {layer}, head {head}"
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def translate_texts(
    model,
    texts,
    src_tok,
    tgt_tok,
    direction,
    beam_size=4,
    max_len=80,
    device=None,
):
    device = device or next(model.parameters()).device
    results = []
    for text in texts:
        src_ids = src_tok.encode(text)[: max_len - 2] or [src_tok.unk_id]
        src = torch.tensor([src_ids], dtype=torch.long, device=device)
        if beam_size <= 1:
            out = greedy_decode(model, src, src_tok.bos_id, src_tok.eos_id, model.pad_idx, max_len)
            ids = [t for t in out[0].tolist() if t not in (model.pad_idx, src_tok.bos_id, src_tok.eos_id)]
        else:
            ids = beam_search(
                model, src, src_tok.bos_id, src_tok.eos_id, model.pad_idx,
                beam_size=beam_size, max_len=max_len,
            )[0]
            ids = [t for t in ids if t != src_tok.eos_id]
        results.append(tgt_tok.decode(ids, skip_special=True))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=["zh2en", "en2zh"], default="zh2en")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--text", default=None)
    parser.add_argument("--file", default=None)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join("outputs", args.direction)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(out_dir, device, args.ckpt)
    src_lang, tgt_lang = cfg["src_lang"], cfg["tgt_lang"]
    src_tok = SpmTokenizer(os.path.join(args.data_dir, "tokenizer", src_lang + ".model"))
    tgt_tok = SpmTokenizer(os.path.join(args.data_dir, "tokenizer", tgt_lang + ".model"))

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
    elif args.text:
        texts = [args.text]
    else:
        texts = (
            ["今天天气很好，我们一起去公园散步吧。", "深度学习需要大量数据和计算资源。"]
            if args.direction == "zh2en"
            else ["Machine translation is a classic NLP task.", "Attention allows the model to focus on relevant words."]
        )

    translations = translate_texts(
        model, texts, src_tok, tgt_tok, args.direction, args.beam_size, args.max_len, device
    )
    for src_text, pred in zip(texts, translations):
        print(f"[{src_lang}] {src_text}")
        print(f"[{tgt_lang}] {pred}\n")

    if args.visualize and texts:
        src_ids = src_tok.encode(texts[0])[: args.max_len - 2]
        # 用参考/预测的前若干 token 作为解码器输入展示对齐
        tgt_ids = [tgt_tok.bos_id] + tgt_tok.encode(translations[0])[:20]
        p1 = visualize_attention(
            model, src_ids, tgt_ids, src_tok, tgt_tok,
            os.path.join(out_dir, "attn_decoder_cross.png"), "decoder_cross", -1, 0,
        )
        p2 = visualize_attention(
            model, src_ids, src_ids, src_tok, tgt_tok,
            os.path.join(out_dir, "attn_encoder_self.png"), "encoder_self", -1, 0,
        )
        print("注意力热力图已保存:", p1, p2)


if __name__ == "__main__":
    main()
