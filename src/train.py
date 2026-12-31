"""Transformer 中英/英中机器翻译训练脚本

示例：
    python src/train.py --direction zh2en --data-dir data --out-dir outputs/zh2en --epochs 8
    python src/train.py --direction en2zh --data-dir data --out-dir outputs/en2zh --epochs 8
"""

import argparse
import json
import math
import os
import pickle
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from bleu import corpus_bleu
from data import LengthBucketBatchSampler, TranslationDataset, make_collate_fn, read_jsonl
from decode import beam_search
from model import Transformer
from tokenizer import BOS_ID, EOS_ID, PAD_ID, SpmTokenizer


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    """线性 warmup + 余弦退火"""
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def evaluate_loss(model, loader, criterion, device, use_amp: bool) -> float:
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            src = batch["src"].to(device, non_blocking=True)
            tgt = batch["tgt"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(src, tgt)
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)).float(), label.reshape(-1)
                )
            n = (label != PAD_ID).sum().item()
            total_loss += loss.item() * n
            total_tokens += n
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def evaluate_bleu(
    model,
    raw_pairs,
    src_tok,
    tgt_tok,
    direction: str,
    device,
    eval_samples: int,
    beam_size: int,
    max_len: int,
    tgt_lang: str,
):
    model.eval()
    pairs = raw_pairs[:eval_samples]
    src_texts = [p[1] if direction == "zh2en" else p[0] for p in pairs]
    refs = [p[0] if direction == "zh2en" else p[1] for p in pairs]

    hypotheses = []
    batch_size = 32
    for start in range(0, len(src_texts), batch_size):
        chunk = src_texts[start : start + batch_size]
        ids = [src_tok.encode(t)[: max_len - 2] or [src_tok.unk_id] for t in chunk]
        src = nn.utils.rnn.pad_sequence(
            [torch.tensor(x, dtype=torch.long) for x in ids],
            batch_first=True,
            padding_value=PAD_ID,
        ).to(device)
        if beam_size <= 1:
            from decode import greedy_decode

            out_ids = greedy_decode(
                model, src, src_tok.bos_id, src_tok.eos_id, PAD_ID, max_len
            ).tolist()
            out_ids = [
                [t for t in row if t not in (PAD_ID, src_tok.bos_id, src_tok.eos_id)]
                for row in out_ids
            ]
        else:
            out_ids = beam_search(
                model,
                src,
                src_tok.bos_id,
                src_tok.eos_id,
                PAD_ID,
                beam_size=beam_size,
                max_len=max_len,
            )
        hypotheses.extend([tgt_tok.decode(ids, skip_special=True) for ids in out_ids])

    bleu, precisions, bp = corpus_bleu(hypotheses, refs, lang=tgt_lang)
    return bleu, precisions, bp, hypotheses, refs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=["zh2en", "en2zh"], default="zh2en")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=600)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("--eval-samples", type=int, default=400)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join("outputs", args.direction)
    os.makedirs(out_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"
    print(f"设备: {device} | AMP: {use_amp} | 方向: {args.direction}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | 显存: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

    src_lang, tgt_lang = ("zh", "en") if args.direction == "zh2en" else ("en", "zh")
    src_tok = SpmTokenizer(os.path.join(args.data_dir, "tokenizer", src_lang + ".model"))
    tgt_tok = SpmTokenizer(os.path.join(args.data_dir, "tokenizer", tgt_lang + ".model"))

    with open(os.path.join(args.data_dir, "processed", args.direction, "train.pkl"), "rb") as f:
        train_examples = pickle.load(f)
    with open(os.path.join(args.data_dir, "processed", args.direction, "val.pkl"), "rb") as f:
        val_examples = pickle.load(f)
    raw_val = read_jsonl(os.path.join(args.data_dir, "raw", "val.jsonl"))
    print(f"训练集: {len(train_examples)} | 验证集: {len(val_examples)}")

    model = Transformer(
        src_vocab_size=src_tok.vocab_size,
        tgt_vocab_size=tgt_tok.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        max_len=args.max_len + 32,
        dropout=args.dropout,
        pad_idx=PAD_ID,
    ).to(device)
    print(f"模型参数量: {model.count_parameters():,}")
    model_cfg = {
        "direction": args.direction,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "src_vocab_size": src_tok.vocab_size,
        "tgt_vocab_size": tgt_tok.vocab_size,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "d_ff": args.d_ff,
        "max_len": args.max_len + 32,
        "dropout": args.dropout,
        "pad_idx": PAD_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(model_cfg, f, indent=2, ensure_ascii=False)

    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_ID, label_smoothing=args.label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_dataset = TranslationDataset(train_examples)
    train_sampler = LengthBucketBatchSampler(train_examples, args.batch_size, seed=args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=make_collate_fn(PAD_ID),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        TranslationDataset(val_examples[:1000]),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(PAD_ID),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    start_epoch = 0
    global_step = 0
    best_bleu = -1.0

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_bleu = ckpt.get("best_bleu", -1.0)
        global_step = ckpt.get("global_step", 0)
        print(f"从 {args.resume} 恢复：epoch {start_epoch}, best BLEU {best_bleu:.2f}")

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        running_loss, running_tokens = 0.0, 0
        for batch in train_loader:
            lr = get_lr(global_step, args.lr, args.warmup_steps, total_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            src = batch["src"].to(device, non_blocking=True)
            tgt = batch["tgt"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(src, tgt)
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)).float(), label.reshape(-1)
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            n = (label != PAD_ID).sum().item()
            running_loss += loss.item() * n
            running_tokens += n
            global_step += 1
            if global_step % 500 == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0
                print(
                    f"  step {global_step}/{total_steps} | loss {running_loss/running_tokens:.3f} "
                    f"| lr {lr:.2e} | peak VRAM {mem:.2f} GB",
                    flush=True,
                )

        train_loss = running_loss / max(running_tokens, 1)
        val_loss = evaluate_loss(model, val_loader, criterion, device, use_amp)
        bleu, precs, bp, hyps, refs = evaluate_bleu(
            model,
            raw_val,
            src_tok,
            tgt_tok,
            args.direction,
            device,
            args.eval_samples,
            args.beam_size,
            args.max_len,
            tgt_lang,
        )
        elapsed = time.time() - t0
        record = {
            "epoch": epoch + 1,
            "step": global_step,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_bleu": round(bleu, 2),
            "precisions": [round(p, 4) for p in precs],
            "bp": round(bp, 4),
            "lr": lr,
            "seconds": round(elapsed, 1),
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"Epoch {epoch+1}/{args.epochs} | train_loss {train_loss:.3f} | val_loss {val_loss:.3f} "
            f"| val_BLEU-4 {bleu:.2f} (p1-p4: {[round(p,3) for p in precs]}, BP {bp:.3f}) "
            f"| {elapsed:.1f}s",
            flush=True,
        )
        if epoch == 0 or epoch == args.epochs - 1:
            print("  样例:", refs[0][:120], " -> ", hyps[0][:120], flush=True)

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": model_cfg,
            "epoch": epoch,
            "global_step": global_step,
            "best_bleu": best_bleu,
        }
        torch.save(ckpt, os.path.join(out_dir, "last.pt"))
        if bleu > best_bleu:
            best_bleu = bleu
            ckpt["best_bleu"] = best_bleu
            torch.save(ckpt, os.path.join(out_dir, "best.pt"))
            print(f"  ↳ 新最佳 BLEU: {best_bleu:.2f}，已保存 best.pt", flush=True)

    print(f"训练完成，最佳验证 BLEU-4: {best_bleu:.2f}")


if __name__ == "__main__":
    main()
