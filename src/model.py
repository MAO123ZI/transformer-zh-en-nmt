"""
Transformer 编码器-解码器（从零实现，不调用 nn.Transformer）

核心组件：
  1. 缩放点积注意力 ScaledDotProductAttention
  2. 多头注意力 MultiHeadAttention
  3. 正弦位置编码 PositionalEncoding
  4. 前馈网络 PositionwiseFeedForward
  5. 编码器层 / 解码器层（含掩码自注意力与交叉注意力）
  6. 完整 Transformer（支持注意力权重导出，便于可视化分析）
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_pad_mask(ids: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """生成 padding 掩码，形状 (B, 1, 1, S)，True 表示需要被屏蔽的位置。"""
    return (ids == pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(size: int, device: torch.device) -> torch.Tensor:
    """生成下三角因果掩码，形状 (1, 1, T, T)，屏蔽未来位置。"""
    return torch.triu(
        torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1
    ).unsqueeze(0).unsqueeze(0)


class PositionalEncoding(nn.Module):
    """
    正弦/余弦位置编码（Vaswani et al., 2017）：

        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    优点：对任意长度可外推，且 PE(pos+k) 可表示为 PE(pos) 的线性变换，
    便于模型学习相对位置关系。
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)[:, : (d_model + 1) // 2]
        # (1, max_len, d_model)，注册为 buffer 以便随模型保存/迁移设备
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class ScaledDotProductAttention(nn.Module):
    """
    缩放点积注意力：

        Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V

    除以 sqrt(d_k) 是为了防止 d_k 较大时点积方差变大，使 softmax 进入饱和区、梯度变小。
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            # 布尔掩码 True = 屏蔽；使用 -inf 让 softmax 对应权重约为 0
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)
        attn_dropped = self.dropout(attn)
        out = torch.matmul(attn_dropped, v)
        return out, (attn if need_weights else None)


class MultiHeadAttention(nn.Module):
    """
    多头注意力：把 d_model 拆成 h 个子空间，每个头独立计算缩放点积注意力，
    拼接后再经 W_O 投影回 d_model，使模型能同时关注不同位置、不同语义关系。
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.attention = ScaledDotProductAttention(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, S_q, _ = q.size()
        S_k = k.size(1)

        def split_heads(x: torch.Tensor, seq_len: int) -> torch.Tensor:
            return x.view(B, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        q_h = split_heads(self.w_q(q), S_q)
        k_h = split_heads(self.w_k(k), S_k)
        v_h = split_heads(self.w_v(v), S_k)

        if mask is not None and mask.dim() == 4:
            # 掩码广播到所有头
            pass

        out_h, attn = self.attention(q_h, k_h, v_h, mask, need_weights=need_weights)
        # 拼接多头: (B, n_heads, S_q, d_k) -> (B, S_q, d_model)
        out = out_h.transpose(1, 2).contiguous().view(B, S_q, self.d_model)
        return self.w_o(out), attn


class PositionwiseFeedForward(nn.Module):
    """逐位置前馈网络：FFN(x) = W2 · GELU(W1 x + b1) + b2"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """编码器层：多头自注意力 + 逐位置 FFN（Pre-LN + 残差连接）"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, src_mask: torch.Tensor, need_weights: bool = False
    ):
        h = self.norm1(x)
        attn_out, attn = self.self_attn(h, h, h, src_mask, need_weights=need_weights)
        x = x + self.drop1(attn_out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x, attn


class DecoderLayer(nn.Module):
    """
    解码器层：
      1. 掩码多头自注意力（因果掩码 + padding 掩码，防止看到未来 token）
      2. 编码器-解码器交叉注意力（Q 来自解码器，K/V 来自编码器输出）
      3. 逐位置 FFN
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
        need_weights: bool = False,
    ):
        h = self.norm1(x)
        self_out, _ = self.self_attn(h, h, h, tgt_mask, need_weights=False)
        x = x + self.drop(self_out)

        h = self.norm2(x)
        cross_out, cross_attn = self.cross_attn(
            h, memory, memory, src_mask, need_weights=need_weights
        )
        x = x + self.drop(cross_out)

        x = x + self.drop(self.ffn(self.norm3(x)))
        return x, cross_attn


class Transformer(nn.Module):
    """完整的 Transformer 编码器-解码器神经机器翻译模型"""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 512,
        max_len: int = 256,
        dropout: float = 0.1,
        pad_idx: int = 0,
        share_embedding: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        self.src_pos = PositionalEncoding(d_model, max_len, dropout)
        self.tgt_pos = PositionalEncoding(d_model, max_len, dropout)

        self.encoder = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.output_proj = nn.Linear(d_model, tgt_vocab_size, bias=False)
        if share_embedding:
            # 目标端嵌入与输出层权重绑定：减少参数量并改善小数据泛化
            self.output_proj.weight = self.tgt_embed.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # 重新将 padding_idx 对应的嵌入置零
        with torch.no_grad():
            self.src_embed.weight[self.pad_idx].zero_()
            self.tgt_embed.weight[self.pad_idx].zero_()

    def encode(
        self, src: torch.Tensor, need_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[list]]:
        src_mask = make_pad_mask(src, self.pad_idx)
        x = self.src_pos(self.src_embed(src) * math.sqrt(self.d_model))
        enc_attns = []
        for layer in self.encoder:
            x, attn = layer(x, src_mask, need_weights=need_weights)
            if attn is not None:
                enc_attns.append(attn)
        return self.final_norm(x), (enc_attns if need_weights else None)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src: torch.Tensor,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        src_mask = make_pad_mask(src, self.pad_idx)
        tgt_pad_mask = make_pad_mask(tgt, self.pad_idx)
        causal_mask = make_causal_mask(tgt.size(1), tgt.device)
        tgt_mask = tgt_pad_mask | causal_mask
        x = self.tgt_pos(self.tgt_embed(tgt) * math.sqrt(self.d_model))
        cross_attns = []
        for layer in self.decoder:
            x, attn = layer(x, memory, src_mask, tgt_mask, need_weights=need_weights)
            if attn is not None:
                cross_attns.append(attn)
        return self.final_norm(x), (cross_attns if need_weights else None)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        need_weights: bool = False,
    ):
        """
        src: (B, S)，tgt: (B, T) —— 训练时为右移的目标序列（<bos> y1 ... y_{T-1}）
        返回 logits: (B, T, tgt_vocab_size)，以及可选的注意力权重列表
        """
        memory, enc_attns = self.encode(src, need_weights=need_weights)
        dec_out, cross_attns = self.decode(tgt, memory, src, need_weights=need_weights)
        logits = self.output_proj(dec_out)
        if need_weights:
            return logits, {"encoder_self": enc_attns, "decoder_cross": cross_attns}
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
