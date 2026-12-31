"""平台核心能力：算力基准、数据管理/增强、模型解析、权重加载与推理。

全部复用项目已有的 src/model.py、src/tokenizer.py、src/decode.py、
src/bleu.py 和 data/tokenizer/，不重复实现 Transformer。
"""

import ctypes
import json
import math
import os
import platform as sys_platform
import random
import re
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bleu import corpus_bleu  # noqa: E402
from data import clean_pair, read_jsonl, write_jsonl  # noqa: E402
from decode import beam_search, greedy_decode  # noqa: E402
from model import Transformer  # noqa: E402
from tokenizer import BOS_ID, EOS_ID, PAD_ID, SpmTokenizer  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
TOKENIZER_DIR = ROOT / "data" / "tokenizer"
SPLIT_DIR = ROOT / "data" / "platform" / "splits"
AUG_DIR = ROOT / "data" / "platform" / "augmented"
MODEL_DIR = ROOT / "platform_models"
EXPORT_DIR = MODEL_DIR / "exports"

for d in (SPLIT_DIR, AUG_DIR, MODEL_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

_hw_cache = None
_tok_cache = {}
_model_cache = {}
_meta_cache = {}

DEFAULT_CFG = {
    "src_vocab_size": 8000,
    "tgt_vocab_size": 8000,
    "d_model": 128,
    "n_heads": 4,
    "n_layers": 2,
    "d_ff": 512,
    "max_len": 112,
    "dropout": 0.1,
    "pad_idx": PAD_ID,
    "bos_id": BOS_ID,
    "eos_id": EOS_ID,
}


def _total_ram_gb():
    try:
        if sys_platform.system() == "Windows":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(st.ullTotalPhys / 1024 ** 3, 1)
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 ** 2, 1)
    except Exception:
        pass
    return None


def _benchmark(device: torch.device):
    """实测矩阵乘法吞吐，返回 GFLOPS。"""
    is_cuda = device.type == "cuda"
    n = 1024 if is_cuda else 256
    iters = 20 if is_cuda else 6
    dtype = torch.float16 if is_cuda else torch.float32
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    # 预热
    for _ in range(2):
        _ = a @ b
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    if is_cuda:
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    gflops = (2 * n ** 3 * iters) / elapsed / 1e9
    return round(gflops, 2), n, dtype


def hardware_info(force_benchmark: bool = False):
    """检测本地算力并给出推荐训练设备。"""
    global _hw_cache
    if _hw_cache is not None and not force_benchmark:
        return _hw_cache

    cuda_ok = torch.cuda.is_available()
    gpu = {
        "available": cuda_ok,
        "count": torch.cuda.device_count() if cuda_ok else 0,
        "name": torch.cuda.get_device_name(0) if cuda_ok else None,
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2) if cuda_ok else 0,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if cuda_ok else None,
    }
    if cuda_ok:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    gpu_bench, cpu_bench = None, None
    try:
        cpu_gflops, cpu_n, cpu_dtype = _benchmark(torch.device("cpu"))
        cpu_bench = {"gflops": cpu_gflops, "matrix": cpu_n, "dtype": str(cpu_dtype).replace("torch.", "")}
    except Exception as e:
        cpu_bench = {"error": str(e)}
    if cuda_ok:
        try:
            g, n, dt = _benchmark(torch.device("cuda"))
            gpu_bench = {"gflops": g, "matrix": n, "dtype": str(dt).replace("torch.", "")}
        except Exception as e:
            gpu_bench = {"error": str(e)}

    recommended = "cuda" if cuda_ok else "cpu"
    _hw_cache = {
        "torch_version": torch.__version__,
        "python_version": sys_platform.python_version(),
        "os": f"{sys_platform.system()} {sys_platform.release()}",
        "cpu_cores": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
        "gpu": gpu,
        "benchmark": {"gpu": gpu_bench, "cpu": cpu_bench},
        "recommended_device": recommended,
        "amp_supported": cuda_ok,
    }
    return _hw_cache


def get_tokenizer(lang: str):
    key = lang
    if key not in _tok_cache:
        path = TOKENIZER_DIR / f"{lang}.model"
        if not path.exists():
            raise FileNotFoundError(f"分词器不存在: {path}")
        # Windows 中文用户名下 SentencePiece C++ 的 model_file 绝对路径可能报 NOT_FOUND，
        # 直接以字节流加载模型原型可彻底规避路径编码问题。
        tok = SpmTokenizer.__new__(SpmTokenizer)
        tok.model_path = str(path)
        tok.sp = __import__("sentencepiece").SentencePieceProcessor(model_proto=path.read_bytes())
        tok.vocab_size = tok.sp.get_piece_size()
        tok.pad_id = tok.sp.pad_id()
        tok.unk_id = tok.sp.unk_id()
        tok.bos_id = tok.sp.bos_id()
        tok.eos_id = tok.sp.eos_id()
        _tok_cache[key] = tok
    return _tok_cache[key]


def _resolve_inside(root: Path, rel: str) -> Path:
    """限制路径必须位于 root 之内，避免越权访问。"""
    p = (root / rel).resolve()
    root_r = root.resolve()
    if root_r not in p.parents and p != root_r:
        raise ValueError("非法路径")
    return p


def list_split_files():
    out = []
    for p in sorted(RAW_DIR.glob("*.jsonl")):
        out.append({
            "path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "name": p.name,
            "group": "raw",
            "size": p.stat().st_size,
        })
    for p in sorted(SPLIT_DIR.rglob("*.jsonl")):
        out.append({
            "path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "name": f"{p.parent.name}/{p.name}",
            "group": "split",
            "size": p.stat().st_size,
        })
    for p in sorted(AUG_DIR.glob("*.jsonl")):
        out.append({
            "path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "name": f"augmented/{p.name}",
            "group": "augmented",
            "size": p.stat().st_size,
        })
    return out


def read_pairs_rel(rel: str):
    p = _resolve_inside(ROOT, rel)
    if not p.exists():
        raise FileNotFoundError(f"数据文件不存在: {rel}")
    return read_jsonl(str(p))


def pairs_stats(pairs):
    if not pairs:
        return {"count": 0}
    zh_lens = [len(z) for _, z in pairs]
    en_lens = [len(e.split()) for e, _ in pairs]
    def hist(vals, bins=10):
        lo, hi = min(vals), max(vals)
        step = max(1, (hi - lo + 1) / bins)
        counts = [0] * bins
        for v in vals:
            i = min(bins - 1, int((v - lo) / step))
            counts[i] += 1
        return [{"from": round(lo + i * step, 1), "to": round(lo + (i + 1) * step, 1), "count": counts[i]} for i in range(bins)]
    return {
        "count": len(pairs),
        "zh_avg_len": round(sum(zh_lens) / len(zh_lens), 2),
        "zh_max_len": max(zh_lens),
        "en_avg_len": round(sum(en_lens) / len(en_lens), 2),
        "en_max_len": max(en_lens),
        "zh_hist": hist(zh_lens),
        "en_hist": hist(en_lens),
    }


def sample_rows(pairs, offset=0, limit=20, direction="zh2en"):
    rows = []
    for i, (en, zh) in enumerate(pairs[offset: offset + limit], start=offset):
        src, tgt = (zh, en) if direction == "zh2en" else (en, zh)
        rows.append({
            "id": i,
            "en": en,
            "zh": zh,
            "src": src,
            "tgt": tgt,
            "src_len": len(src),
            "tgt_len": len(tgt),
        })
    return rows


def split_dataset(rel_path, train_ratio, val_ratio, seed, name):
    pairs = read_pairs_rel(rel_path)
    if len(pairs) < 10:
        raise ValueError("样本数过少，无法划分")
    rng = random.Random(seed)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    n = len(idx)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    groups = {
        "train": [pairs[i] for i in idx[:n_train]],
        "val": [pairs[i] for i in idx[n_train: n_train + n_val]],
        "test": [pairs[i] for i in idx[n_train + n_val:]],
    }
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", name.strip()) or "split"
    out_dir = SPLIT_DIR / safe
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in groups.items():
        write_jsonl(str(out_dir / f"{k}.jsonl"), v)
    return {
        "name": safe,
        "dir": str(out_dir.relative_to(ROOT)).replace("\\", "/"),
        "seed": seed,
        "ratios": [train_ratio, val_ratio, round(1 - train_ratio - val_ratio, 4)],
        "counts": {k: len(v) for k, v in groups.items()},
        "files": [str((out_dir / f"{k}.jsonl").relative_to(ROOT)).replace("\\", "/") for k in groups],
    }


AUG_METHODS = {
    "word_dropout": "源端随机词丢弃（提高鲁棒性）",
    "adjacent_swap": "源端相邻词局部交换",
    "case_noise": "英文大小写扰动",
    "punct_noise": "句末标点扰动",
    "bidirectional": "双向句对互换（同时扩充两个方向）",
}


def _augment_one(en, zh, methods, rng, rate=0.15):
    src_lang_is_zh = rng.random() < 0.5
    src_text, tgt_text = (zh, en) if src_lang_is_zh else (en, zh)
    moved = False

    if "word_dropout" in methods:
        if src_lang_is_zh:
            tokens = list(src_text)
            if len(tokens) > 8:
                kept = [c for c in tokens if rng.random() > rate]
                if len(kept) >= 4 and len(kept) < len(tokens):
                    src_text = "".join(kept)
                    moved = True
        else:
            tokens = src_text.split()
            if len(tokens) > 5:
                kept = [w for w in tokens if rng.random() > rate]
                if len(kept) >= 3 and len(kept) < len(tokens):
                    src_text = " ".join(kept)
                    moved = True

    if "adjacent_swap" in methods and not src_lang_is_zh:
        tokens = src_text.split()
        if len(tokens) > 4:
            i = rng.randrange(len(tokens) - 1)
            tokens[i], tokens[i + 1] = tokens[i + 1], tokens[i]
            src_text = " ".join(tokens)
            moved = True

    if "case_noise" in methods:
        candidate = en if not src_lang_is_zh else zh
        if not src_lang_is_zh:
            en = en.upper() if rng.random() < 0.5 else en[:1].lower() + en[1:]
            moved = True

    if "punct_noise" in methods:
        if src_text.endswith("。"):
            src_text = src_text[:-1] + ("！" if rng.random() < 0.5 else "")
            moved = True
        elif src_text.endswith("."):
            src_text = src_text[:-1] + ("!" if rng.random() < 0.5 else "")
            moved = True
        elif rng.random() < 0.4:
            src_text = src_text + ("。" if src_lang_is_zh else ".")
            moved = True

    if "bidirectional" in methods:
        # 互换方向：中文作为源时生成英文源句；英文作为源时生成中文源句
        src_text, tgt_text = (tgt_text, src_text) if rng.random() < 0.5 else (src_text, tgt_text)
        moved = True

    if not moved:
        return None
    return (src_text, tgt_text) if src_lang_is_zh else (tgt_text, src_text)


def augment_data(rel_path, methods, ratio, seed, count, name=None, export=False):
    pairs = read_pairs_rel(rel_path)
    rng = random.Random(seed)
    target_n = min(int(len(pairs) * ratio), int(count))
    if target_n < 1:
        raise ValueError("增强数量过小，请提高增强比例或数量上限")
    chosen = rng.sample(pairs, min(target_n, len(pairs)))
    out = []
    pairs_map = []
    for en, zh in chosen:
        aug = _augment_one(en, zh, methods, rng, rate=0.15)
        if aug is not None:
            out.append(aug)
            pairs_map.append((en, zh))
    if not out:
        raise ValueError("未生成任何增强样本，请至少勾选一种增强策略")

    preview = sample_rows(out, 0, 8)
    for i, row in enumerate(preview):
        orig_en, orig_zh = pairs_map[i]
        row["original_en"] = orig_en
        row["original_zh"] = orig_zh
    result = {
        "method_labels": {m: AUG_METHODS.get(m, m) for m in methods},
        "generated": len(out),
        "preview": preview,
        "methods": methods,
    }
    if export and name:
        safe = re.sub(r"[^A-Za-z0-9_\-]", "_", name.strip()) or "aug"
        path = AUG_DIR / f"{safe}.jsonl"
        # 原数据 + 增强数据合并导出，便于直接训练
        write_jsonl(str(path), pairs + out)
        result["export_path"] = str(path.relative_to(ROOT)).replace("\\", "/")
        result["total_rows"] = len(pairs) + len(out)
    return result


def _config_from_path(ckpt_path: Path, ckpt=None):
    cfg = None
    cfg_file = ckpt_path.parent / "config.json"
    if cfg_file.exists():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    if cfg is None and isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
        cfg = ckpt["config"]
    if cfg is None:
        name = ckpt_path.parent.name
        cfg = dict(DEFAULT_CFG)
        cfg["direction"] = name if name in ("zh2en", "en2zh") else "zh2en"
        cfg["src_lang"], cfg["tgt_lang"] = ("zh", "en") if cfg["direction"] == "zh2en" else ("en", "zh")
    merged = dict(DEFAULT_CFG)
    merged.update(cfg)
    return merged


def list_models():
    items = []
    roots = [
        (ROOT / "outputs", "trained"),
        (MODEL_DIR, "platform"),
    ]
    for base, group in roots:
        for p in sorted(base.rglob("*.pt")):
            if "exports" in p.parts:
                continue
            cfg = _config_from_path(p)
            sig = (str(p), p.stat().st_mtime, p.stat().st_size)
            if sig in _meta_cache:
                bleu, epoch = _meta_cache[sig]
            else:
                bleu = None
                epoch = None
                try:
                    ck = torch.load(str(p), map_location="cpu", weights_only=False)
                    if isinstance(ck, dict):
                        bleu = ck.get("best_bleu")
                        epoch = ck.get("epoch")
                except Exception:
                    pass
                _meta_cache[sig] = (bleu, epoch)
            items.append({
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "name": p.name,
                "group": group,
                "direction": cfg.get("direction", "zh2en"),
                "size_mb": round(p.stat().st_size / 1024 ** 2, 2),
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
                "config": cfg,
                "best_bleu": round(float(bleu), 2) if bleu is not None else None,
                "epoch": epoch,
                "deletable": group == "platform",
            })
    for p in sorted(EXPORT_DIR.iterdir()):
        if p.is_file():
            items.append({
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "name": p.name,
                "group": "export",
                "direction": "-",
                "size_mb": round(p.stat().st_size / 1024 ** 2, 2),
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
                "config": {},
                "best_bleu": None,
                "epoch": None,
                "deletable": True,
            })
    return items


def load_checkpoint(rel_path: str, device=None, use_cache: bool = False):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = _resolve_inside(ROOT, rel_path)
    if not path.exists():
        raise FileNotFoundError(f"权重文件不存在: {rel_path}")
    key = (str(path), str(device))
    if use_cache and key in _model_cache:
        return _model_cache[key]

    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    cfg = _config_from_path(path, ckpt)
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
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    res = (model, cfg, ckpt)
    if use_cache:
        _model_cache[key] = res
    return res


def describe_model(rel_path: str, device=None):
    model, cfg, ckpt = load_checkpoint(rel_path, device)
    modules = []
    seen = {}
    for name, mod in model.named_modules():
        if name == "" or isinstance(mod, nn.Dropout):
            continue
        n_params = sum(p.numel() for p in mod.parameters(recurse=False))
        if n_params == 0 and mod.__class__.__name__ not in ("EncoderLayer", "DecoderLayer", "MultiHeadAttention"):
            continue
        entry = {
            "name": name,
            "type": mod.__class__.__name__,
            "params": n_params,
            "detail": "",
        }
        if isinstance(mod, nn.Linear):
            entry["detail"] = f"{mod.in_features} -> {mod.out_features}"
        elif isinstance(mod, nn.Embedding):
            entry["detail"] = f"{mod.num_embeddings} x {mod.embedding_dim}"
        elif isinstance(mod, nn.LayerNorm):
            entry["detail"] = f"normalized_shape={mod.normalized_shape}"
        modules.append(entry)
        seen[mod.__class__.__name__] = seen.get(mod.__class__.__name__, 0) + 1

    # 前向形状冒烟验证
    dummy_src = torch.randint(4, min(100, cfg["src_vocab_size"]), (2, 12), device=next(model.parameters()).device)
    dummy_tgt = torch.randint(4, min(100, cfg["tgt_vocab_size"]), (2, 10), device=next(model.parameters()).device)
    with torch.no_grad():
        logits = model(dummy_src, dummy_tgt)
    return {
        "path": rel_path,
        "config": cfg,
        "total_params": model.count_parameters(),
        "module_count": sum(1 for _ in model.modules()),
        "component_counts": seen,
        "modules": modules[:120],
        "forward_test": {
            "src_shape": list(dummy_src.shape),
            "tgt_shape": list(dummy_tgt.shape),
            "logits_shape": list(logits.shape),
            "ok": True,
        },
        "checkpoint": {
            "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
            "best_bleu": ckpt.get("best_bleu") if isinstance(ckpt, dict) else None,
            "has_optimizer": isinstance(ckpt, dict) and "optimizer" in ckpt,
        },
        "tied_embeddings": model.output_proj.weight.data_ptr() == model.tgt_embed.weight.data_ptr(),
    }


def _tokens_to_labels(ids, tok):
    out = []
    for i in ids:
        if i in (PAD_ID, BOS_ID, EOS_ID):
            continue
        s = tok.decode([i], skip_special=True).replace("▁", " ")
        out.append(s if s.strip() else tok.decode([i]))
    return out


def infer_text(rel_path, text, beam_size=4, max_len=80, device=None,
               attn_layer=-1, attn_head=0, direction=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_checkpoint(rel_path, device, use_cache=True)
    direction = direction or cfg.get("direction", "zh2en")
    src_lang, tgt_lang = ("zh", "en") if direction == "zh2en" else ("en", "zh")
    src_tok, tgt_tok = get_tokenizer(src_lang), get_tokenizer(tgt_lang)

    t0 = time.perf_counter()
    src_ids = src_tok.encode(text)[: max_len - 2] or [src_tok.unk_id]
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        if beam_size <= 1:
            out = greedy_decode(model, src, src_tok.bos_id, src_tok.eos_id, PAD_ID, max_len)
            ids = [t for t in out[0].tolist() if t not in (PAD_ID, BOS_ID, EOS_ID)]
        else:
            ids = beam_search(
                model, src, src_tok.bos_id, src_tok.eos_id, PAD_ID,
                beam_size=beam_size, max_len=max_len,
            )[0]
            ids = [t for t in ids if t != EOS_ID]
        # 注意力权重（用预测结果作为解码器输入以展示对齐）
        dec_in = [BOS_ID] + ids[:24]
        tgt = torch.tensor([dec_in], dtype=torch.long, device=device)
        _, attns = model(src, tgt, need_weights=True)
        enc_w = attns["encoder_self"][attn_layer][0, attn_head].cpu().tolist() if attns["encoder_self"] else []
        # 交叉注意力包含 <bos> 行，去掉后与 tgt_tokens 一一对应
        cross_w = attns["decoder_cross"][attn_layer][0, attn_head][1:].cpu().tolist() if attns["decoder_cross"] else []
        logits = model(src, tgt)
        probs = torch.softmax(logits[0].float(), dim=-1)
        chosen = torch.tensor(dec_in[1:], device=device)
        conf = probs[torch.arange(len(dec_in) - 1, device=device), chosen].mean().item() if len(dec_in) > 1 else 0.0
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "direction": direction,
        "source": text,
        "translation": tgt_tok.decode(ids, skip_special=True),
        "src_tokens": _tokens_to_labels(src_ids, src_tok),
        "tgt_tokens": _tokens_to_labels(dec_in[1:], tgt_tok),
        "encoder_self": enc_w,
        "decoder_cross": cross_w,
        "attention_layer": attn_layer,
        "attention_head": attn_head,
        "n_layers": cfg["n_layers"],
        "n_heads": cfg["n_heads"],
        "confidence": round(conf, 4),
        "elapsed_ms": elapsed_ms,
        "beam_size": beam_size,
        "device": str(device),
    }


def infer_batch(rel_path, texts, beam_size=4, max_len=80, device=None, direction=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_checkpoint(rel_path, device, use_cache=True)
    direction = direction or cfg.get("direction", "zh2en")
    src_lang, tgt_lang = ("zh", "en") if direction == "zh2en" else ("en", "zh")
    src_tok, tgt_tok = get_tokenizer(src_lang), get_tokenizer(tgt_lang)
    results = []
    t0 = time.perf_counter()
    for text in texts:
        r = infer_text(rel_path, text, beam_size, max_len, device, direction=direction)
        results.append({"source": text, "translation": r["translation"]})
    return {"direction": direction, "results": results, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


def evaluate_pair_bleu(rel_path, pairs, beam_size=4, max_len=80, device=None, direction=None, samples=200):
    """在平台上对指定数据集做 BLEU 快速评估。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_checkpoint(rel_path, device, use_cache=True)
    direction = direction or cfg.get("direction", "zh2en")
    src_lang, tgt_lang = ("zh", "en") if direction == "zh2en" else ("en", "zh")
    src_tok, tgt_tok = get_tokenizer(src_lang), get_tokenizer(tgt_lang)
    pairs = pairs[:samples]
    src_texts = [z if direction == "zh2en" else e for e, z in pairs]
    refs = [e if direction == "zh2en" else z for e, z in pairs]
    hyps = []
    for text in src_texts:
        r = infer_text(rel_path, text, beam_size, max_len, device, direction=direction)
        hyps.append(r["translation"])
    bleu, precs, bp = corpus_bleu(hyps, refs, lang=tgt_lang)
    return {"bleu": round(bleu, 2), "precisions": [round(p, 4) for p in precs], "bp": round(bp, 4), "samples": len(pairs)}


def export_model(rel_path: str, fmt: str, name: str = None):
    """格式转换：TorchScript / 纯权重 / 配置 JSON / ONNX(可选)。"""
    path = _resolve_inside(ROOT, rel_path)
    if not path.exists():
        raise FileNotFoundError(rel_path)
    stem = re.sub(r"[^A-Za-z0-9_\-]", "_", name or path.stem)
    model, cfg, ckpt = load_checkpoint(rel_path, torch.device("cpu"))
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    if fmt == "state_dict":
        out = EXPORT_DIR / f"{stem}_weights.pt"
        torch.save(model.state_dict(), str(out))
    elif fmt == "config":
        out = EXPORT_DIR / f"{stem}_config.json"
        out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    elif fmt == "torchscript":
        out = EXPORT_DIR / f"{stem}.ts"
        dummy_src = torch.randint(4, 100, (1, 10))
        dummy_tgt = torch.randint(4, 100, (1, 8))
        traced = torch.jit.trace(model, (dummy_src, dummy_tgt), strict=False)
        # 通过内存缓冲区序列化，规避 Windows 中文路径下 C++ save 的路径编码问题
        import io
        buf = io.BytesIO()
        torch.jit.save(traced, buf)
        out.write_bytes(buf.getvalue())
    elif fmt == "onnx":
        try:
            import onnx  # noqa: F401
        except ImportError:
            raise RuntimeError("当前环境未安装 onnx，可先 pip install onnx 再转换")
        out = EXPORT_DIR / f"{stem}.onnx"
        dummy_src = torch.randint(4, 100, (1, 10))
        dummy_tgt = torch.randint(4, 100, (1, 8))
        torch.onnx.export(
            model, (dummy_src, dummy_tgt), str(out),
            input_names=["src", "tgt"], output_names=["logits"],
            dynamic_axes={"src": {0: "batch", 1: "src_len"}, "tgt": {0: "batch", 1: "tgt_len"}, "logits": {0: "batch", 1: "tgt_len"}},
            opset_version=17,
        )
    else:
        raise ValueError(f"不支持的格式: {fmt}")

    return {
        "format": fmt,
        "path": str(out.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": round(out.stat().st_size / 1024 ** 2, 2),
    }


def delete_model_file(rel_path: str):
    p = _resolve_inside(ROOT, rel_path)
    allowed = (MODEL_DIR / "exports").resolve()
    platform_models = MODEL_DIR.resolve()
    if allowed not in p.parents and platform_models not in p.parents:
        raise ValueError("只允许删除平台生成或导出的模型文件")
    if p.resolve() in (platform_models, allowed):
        raise ValueError("非法删除目标")
    if not p.exists():
        raise FileNotFoundError(rel_path)
    p.unlink()
    return {"deleted": rel_path}


def save_uploaded_model(filename: str, data: bytes):
    safe = re.sub(r"[^A-Za-z0-9_\-.()]", "_", Path(filename).name)
    if not safe.endswith((".pt", ".pth", ".ckpt", ".ts")):
        raise ValueError("仅支持 .pt / .pth / .ckpt / .ts 文件")
    target = MODEL_DIR / "uploads" / safe
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"path": str(target.relative_to(ROOT)).replace("\\", "/"), "size_mb": round(len(data) / 1024 ** 2, 2)}
