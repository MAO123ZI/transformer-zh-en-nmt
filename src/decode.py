"""自回归解码：贪心搜索与束搜索（Beam Search）"""

import torch
import torch.nn.functional as F


@torch.no_grad()
def greedy_decode(
    model,
    src: torch.Tensor,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_len: int = 80,
):
    """逐词贪心解码，返回 (B, L) 的 token 序列（不含 <bos>）"""
    memory, _ = model.encode(src)
    B = src.size(0)
    ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src.device)

    for _ in range(max_len - 1):
        dec_out, _ = model.decode(ys, memory, src)
        logits = model.output_proj(dec_out)
        next_tok = logits[:, -1].argmax(dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
        ys = torch.cat([ys, next_tok.unsqueeze(-1)], dim=1)
        finished = finished | (next_tok == eos_id)
        if finished.all():
            break
    return ys[:, 1:]


@torch.no_grad()
def beam_search(
    model,
    src: torch.Tensor,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    beam_size: int = 4,
    max_len: int = 80,
    length_penalty: float = 0.6,
):
    """
    批量束搜索，返回 List[List[int]]，每条为最佳候选（不含 <bos>，含 <eos>）。
    分数按 (length + 1)^length_penalty 做长度归一化（Wu et al., 2016）。
    """
    model.eval()
    B = src.size(0)
    K = beam_size
    memory, _ = model.encode(src)
    S, D = memory.size(1), memory.size(2)

    # 每个样本复制 K 份 memory/src
    mem_exp = memory.unsqueeze(1).expand(B, K, S, D).reshape(B * K, S, D)
    src_exp = src.unsqueeze(1).expand(B, K, src.size(1)).reshape(B * K, src.size(1))

    seqs = torch.full((B, K, 1), bos_id, dtype=torch.long, device=src.device)
    scores = torch.full((B, K), -1e9, dtype=torch.float32, device=src.device)
    scores[:, 0] = 0.0
    done = torch.zeros(B, K, dtype=torch.bool, device=src.device)

    for step in range(max_len - 1):
        flat_seqs = seqs.reshape(B * K, -1)
        dec_out, _ = model.decode(flat_seqs, mem_exp, src_exp)
        logits = model.output_proj(dec_out)
        logp = F.log_softmax(logits[:, -1, :].float(), dim=-1).reshape(B, K, -1)
        V = logp.size(-1)

        # 已结束的 beam 只保留 pad 转移（得分不变），避免继续生成
        logp = logp.masked_fill(done.unsqueeze(-1), -1e9)
        logp[:, :, pad_id] = torch.where(
            done,
            torch.zeros_like(logp[:, :, pad_id]),
            torch.full_like(logp[:, :, pad_id], -1e9),
        )

        total = scores.unsqueeze(-1) + logp
        flat_total = total.reshape(B, K * V)
        top_scores, top_idx = flat_total.topk(K, dim=-1)
        beam_idx = top_idx // V
        tok = top_idx % V

        seqs = torch.gather(seqs, 1, beam_idx.unsqueeze(-1).expand(-1, -1, seqs.size(-1)))
        seqs = torch.cat([seqs, tok.unsqueeze(-1)], dim=-1)
        scores = top_scores
        done = torch.gather(done, 1, beam_idx) | (tok == eos_id)

        if done.all():
            break

    # 长度归一化后取最佳候选
    lengths = (seqs[:, :, 1:] != pad_id).sum(dim=-1).clamp(min=1).float()
    norm_scores = scores / (lengths.pow(length_penalty))
    best = norm_scores.argmax(dim=-1)
    results = []
    for i in range(B):
        ids = seqs[i, best[i], 1:].tolist()
        if eos_id in ids:
            ids = ids[: ids.index(eos_id) + 1]
        else:
            ids = [t for t in ids if t != pad_id]
        results.append(ids)
    return results
