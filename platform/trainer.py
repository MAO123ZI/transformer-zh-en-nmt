"""平台训练引擎：复用 src 中的模型/分词/解码/BLEU，支持实时指标与断点续训。"""

import json
import math
import os
import pickle
import random
import re
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core import MODEL_DIR, ROOT, get_tokenizer, read_pairs_rel
from data import LengthBucketBatchSampler, TranslationDataset, make_collate_fn, read_jsonl, tokenize_pairs
from model import Transformer
from tokenizer import BOS_ID, EOS_ID, PAD_ID
from train import evaluate_bleu, evaluate_loss, get_lr, set_seed


class Trainer:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.stop_event = threading.Event()
        self.state = {
            "running": False,
            "status": "idle",
            "run_name": None,
            "config": {},
            "epoch": 0,
            "step": 0,
            "total_steps": 0,
            "metrics": [],
            "logs": [],
            "error": None,
            "best_bleu": None,
            "device": None,
        }

    def log(self, msg):
        ts = time.strftime("%H:%M:%S")
        with self.lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            if len(self.state["logs"]) > 300:
                self.state["logs"] = self.state["logs"][-300:]

    def snapshot(self):
        with self.lock:
            return {
                k: (list(v) if isinstance(v, list) else v)
                for k, v in self.state.items()
            }

    def start(self, cfg: dict):
        with self.lock:
            if self.state["running"]:
                raise RuntimeError("已有训练任务运行中，请先停止或等待完成")
            self.stop_event.clear()
            self.state.update({
                "running": True,
                "status": "starting",
                "run_name": cfg.get("run_name") or f"run_{time.strftime('%Y%m%d_%H%M%S')}",
                "config": cfg,
                "epoch": 0,
                "step": 0,
                "total_steps": 0,
                "metrics": [],
                "logs": [],
                "error": None,
                "best_bleu": None,
                "device": None,
            })
        self.thread = threading.Thread(target=self._run, args=(cfg,), daemon=True)
        self.thread.start()
        return self.snapshot()

    def stop(self):
        self.stop_event.set()
        self.log("收到停止请求，将在当前批次后安全停止并保存检查点")
        return {"stopping": True}

    def _run(self, cfg: dict):
        try:
            self._train(cfg)
        except Exception as e:
            import traceback
            self.log("训练异常: " + str(e))
            with self.lock:
                self.state["status"] = "error"
                self.state["error"] = str(e)
                self.state["running"] = False
            traceback.print_exc()
        else:
            with self.lock:
                self.state["status"] = "stopped" if self.stop_event.is_set() else "finished"
                self.state["running"] = False
            self.log("训练结束")

    def _train(self, cfg: dict):
        run_name = re.sub(r"[^A-Za-z0-9_\-]", "_", self.state["run_name"])
        out_dir = MODEL_DIR / run_name
        out_dir.mkdir(parents=True, exist_ok=True)
        self.log(f"输出目录: {out_dir.relative_to(ROOT)}")

        seed = int(cfg.get("seed", 42))
        set_seed(seed)
        requested_device = cfg.get("device", "auto")
        device = torch.device(
            "cuda" if (requested_device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
        )
        use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
        with self.lock:
            self.state["device"] = str(device)
            self.state["status"] = "running"
        self.log(f"设备: {device} | AMP: {use_amp} | PyTorch: {torch.__version__}")
        if device.type == "cuda":
            self.log(f"GPU: {torch.cuda.get_device_name(0)} | 显存 {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

        direction = cfg.get("direction", "zh2en")
        src_lang, tgt_lang = ("zh", "en") if direction == "zh2en" else ("en", "zh")
        src_tok, tgt_tok = get_tokenizer(src_lang), get_tokenizer(tgt_lang)

        max_len = int(cfg.get("max_len", 80))
        data_path = (cfg.get("data_path") or "").strip()
        eval_samples = int(cfg.get("eval_samples", 200))
        beam_size = int(cfg.get("beam_size", 4))
        epochs = int(cfg.get("epochs", 3))
        batch_size = int(cfg.get("batch_size", 32))
        lr = float(cfg.get("lr", 5e-4))
        warmup_steps = int(cfg.get("warmup_steps", 200))
        label_smoothing = float(cfg.get("label_smoothing", 0.1))
        grad_clip = float(cfg.get("grad_clip", 1.0))
        optimizer_name = cfg.get("optimizer", "AdamW").lower()
        aug_methods = cfg.get("aug_methods", [])

        # 数据准备：优先使用用户选择的数据文件，否则使用项目预处理缓存
        if data_path:
            raw_pairs = read_pairs_rel(data_path)
            rng = random.Random(seed)
            rng.shuffle(raw_pairs)
            if aug_methods:
                from core import _augment_one
                extra = []
                for en, zh in raw_pairs[: int(len(raw_pairs) * float(cfg.get("aug_ratio", 0.2)))]:
                    a = _augment_one(en, zh, aug_methods, rng)
                    if a:
                        extra.append(a)
                raw_pairs = raw_pairs + extra
                self.log(f"在线数据增强生成 {len(extra)} 条，总计 {len(raw_pairs)} 条")
            val_split = max(100, int(len(raw_pairs) * 0.1))
            raw_val = raw_pairs[-val_split:]
            raw_train = raw_pairs[:-val_split]
            train_examples = tokenize_pairs(raw_train, src_tok, tgt_tok, direction, max_len)
            val_examples = tokenize_pairs(raw_val, src_tok, tgt_tok, direction, max_len)
            self.log(f"自定义数据: {data_path} | 训练 {len(train_examples)} | 验证 {len(val_examples)}")
        else:
            with open(ROOT / "data" / "processed" / direction / "train.pkl", "rb") as f:
                train_examples = pickle.load(f)
            with open(ROOT / "data" / "processed" / direction / "val.pkl", "rb") as f:
                val_examples = pickle.load(f)
            raw_val = read_jsonl(str(ROOT / "data" / "raw" / "val.jsonl"))
            self.log(f"预处理缓存: 训练 {len(train_examples)} | 验证 {len(val_examples)}")

        if len(train_examples) < batch_size:
            raise ValueError(f"训练样本不足一个批次（{len(train_examples)} < {batch_size}）")

        model_cfg = {
            "direction": direction,
            "src_lang": src_lang,
            "tgt_lang": tgt_lang,
            "src_vocab_size": src_tok.vocab_size,
            "tgt_vocab_size": tgt_tok.vocab_size,
            "d_model": int(cfg.get("d_model", 128)),
            "n_heads": int(cfg.get("n_heads", 4)),
            "n_layers": int(cfg.get("n_layers", 2)),
            "d_ff": int(cfg.get("d_ff", 512)),
            "max_len": max_len + 32,
            "dropout": float(cfg.get("dropout", 0.1)),
            "pad_idx": PAD_ID,
            "bos_id": BOS_ID,
            "eos_id": EOS_ID,
        }
        arch_keys = ("src_vocab_size", "tgt_vocab_size", "d_model", "n_heads",
                     "n_layers", "d_ff", "max_len", "dropout", "pad_idx")
        model = Transformer(**{k: model_cfg[k] for k in arch_keys}).to(device)
        self.log(f"模型参数量: {model.count_parameters():,}")
        (out_dir / "config.json").write_text(json.dumps(model_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=label_smoothing)
        if optimizer_name == "adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
        elif optimizer_name == "sgd":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        train_loader = DataLoader(
            TranslationDataset(train_examples),
            batch_sampler=LengthBucketBatchSampler(train_examples, batch_size, seed=seed),
            collate_fn=make_collate_fn(PAD_ID),
            pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            TranslationDataset(val_examples[:600]),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=make_collate_fn(PAD_ID),
            pin_memory=device.type == "cuda",
        )

        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * epochs
        start_epoch = 0
        global_step = 0
        best_bleu = -1.0
        resume_path = (cfg.get("resume") or "").strip()
        if resume_path:
            p = (ROOT / resume_path).resolve()
            if ROOT.resolve() not in p.parents:
                raise ValueError("非法断点文件路径")
            if not p.exists():
                raise FileNotFoundError(f"断点文件不存在: {resume_path}")
            ckpt = torch.load(str(p), map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            if "optimizer" in ckpt and optimizer_name == "adamw":
                try:
                    optimizer.load_state_dict(ckpt["optimizer"])
                except Exception:
                    self.log("优化器状态结构不匹配，仅恢复模型权重")
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            global_step = int(ckpt.get("global_step", 0))
            best_bleu = float(ckpt.get("best_bleu", -1.0))
            with self.lock:
                self.state["epoch"] = start_epoch
                self.state["step"] = global_step
                self.state["best_bleu"] = round(best_bleu, 2) if best_bleu > 0 else None
            self.log(f"断点续训: {resume_path} | 起始 epoch {start_epoch + 1} | 历史最佳 BLEU {best_bleu:.2f}")

        with self.lock:
            self.state["total_steps"] = total_steps

        metrics_path = out_dir / "metrics.jsonl"
        for epoch in range(start_epoch, epochs):
            if self.stop_event.is_set():
                break
            model.train()
            t0 = time.time()
            running_loss, running_tokens, running_correct = 0.0, 0, 0
            for batch in train_loader:
                if self.stop_event.is_set():
                    break
                cur_lr = get_lr(global_step, lr, warmup_steps, total_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                src = batch["src"].to(device, non_blocking=True)
                tgt = batch["tgt"].to(device, non_blocking=True)
                label = batch["label"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(src, tgt)
                    loss = criterion(logits.reshape(-1, logits.size(-1)).float(), label.reshape(-1))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()

                with torch.no_grad():
                    pred = logits.argmax(dim=-1)
                    mask = label != PAD_ID
                    running_correct += ((pred == label) & mask).sum().item()
                n = int((label != PAD_ID).sum().item())
                running_loss += loss.item() * n
                running_tokens += n
                global_step += 1

                if global_step % 50 == 0:
                    with self.lock:
                        self.state["step"] = global_step
                    self.log(
                        f"step {global_step}/{total_steps} | loss {running_loss/max(running_tokens,1):.3f} "
                        f"| acc {running_correct/max(running_tokens,1):.3f} | lr {cur_lr:.2e}"
                    )

            train_loss = running_loss / max(running_tokens, 1)
            train_acc = running_correct / max(running_tokens, 1)
            val_loss = evaluate_loss(model, val_loader, criterion, device, use_amp)
            val_acc, val_tokens, val_correct = 0.0, 0, 0
            model.eval()
            with torch.no_grad():
                for batch in val_loader:
                    src = batch["src"].to(device, non_blocking=True)
                    tgt = batch["tgt"].to(device, non_blocking=True)
                    label = batch["label"].to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        logits = model(src, tgt)
                    pred = logits.argmax(dim=-1)
                    mask = label != PAD_ID
                    val_correct += int(((pred == label) & mask).sum().item())
                    val_tokens += int(mask.sum().item())
            val_acc = val_correct / max(val_tokens, 1)

            # 验证集 BLEU（用于选优与准确率对比）
            bleu, precs, bp, _, _ = evaluate_bleu(
                model, raw_val, src_tok, tgt_tok, direction, device,
                min(eval_samples, len(raw_val)), beam_size, max_len, tgt_lang,
            )
            elapsed = time.time() - t0
            record = {
                "epoch": epoch + 1,
                "step": global_step,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
                "val_bleu": round(bleu, 2),
                "precisions": [round(x, 4) for x in precs],
                "bp": round(bp, 4),
                "lr": cur_lr,
                "seconds": round(elapsed, 1),
            }
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            partial = self.stop_event.is_set()
            completed_epochs = epoch if partial else epoch + 1
            with self.lock:
                self.state["metrics"].append(record)
                self.state["epoch"] = completed_epochs
                self.state["step"] = global_step
            self.log(
                f"Epoch {epoch+1}/{epochs}{' (提前停止)' if partial else ''} | train_loss {train_loss:.3f} val_loss {val_loss:.3f} "
                f"| train_acc {train_acc:.3f} val_acc {val_acc:.3f} | BLEU-4 {bleu:.2f} | {elapsed:.1f}s"
            )

            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": model_cfg,
                "epoch": completed_epochs - 1,
                "global_step": global_step,
                "best_bleu": best_bleu,
                "run_name": run_name,
            }
            torch.save(ckpt, str(out_dir / "last.pt"))
            if bleu > best_bleu:
                best_bleu = bleu
                ckpt["best_bleu"] = best_bleu
                torch.save(ckpt, str(out_dir / "best.pt"))
                with self.lock:
                    self.state["best_bleu"] = round(best_bleu, 2)
                self.log(f"新最佳 BLEU-4: {best_bleu:.2f}，已更新 best.pt")


trainer = Trainer()
