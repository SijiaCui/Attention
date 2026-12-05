import math
import torch
import torch.nn as nn


def sinusoidal_pe(max_len, d):
    pos = torch.arange(max_len).float()[:, None]
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(max_len, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class MHA(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.h, self.d_k = n_heads, d_model // n_heads
        self.w_q, self.w_k = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.w_v, self.w_o = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):            # mask: True=可见，可广播到 (B,h,Lq,Lk)
        B = q.size(0)
        split = lambda t: t.view(B, -1, self.h, self.d_k).transpose(1, 2)
        q, k, v = split(self.w_q(q)), split(self.w_k(k)), split(self.w_v(v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        out = self.drop(scores.softmax(-1)) @ v
        return self.w_o(out.transpose(1, 2).reshape(B, -1, self.h * self.d_k))


def feed_forward(d_model, d_ff, dropout):
    return nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(d_ff, d_model))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MHA(d_model, n_heads, dropout)
        self.ffn = feed_forward(d_model, d_ff, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        # Post-LN（原论文）：x = LayerNorm(x + Dropout(Sublayer(x)))
        x = self.norm1(x + self.drop(self.attn(x, x, x, src_mask)))
        return self.norm2(x + self.drop(self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MHA(d_model, n_heads, dropout)
        self.cross_attn = MHA(d_model, n_heads, dropout)
        self.ffn = feed_forward(d_model, d_ff, dropout)
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(3)])
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, tgt_mask, src_mask):
        y = self.norms[0](y + self.drop(self.self_attn(y, y, y, tgt_mask)))   # 因果自注意力
        # 交叉注意力：Q 来自解码器，K/V 来自编码器输出
        y = self.norms[1](y + self.drop(self.cross_attn(y, memory, memory, src_mask)))
        return self.norms[2](y + self.drop(self.ffn(y)))


class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, n_heads=8, n_layers=6,
                 d_ff=2048, dropout=0.1, max_len=5000, pad_id=0):
        super().__init__()
        self.d_model, self.pad_id = d_model, pad_id
        self.src_emb = nn.Embedding(src_vocab, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model)
        self.register_buffer("pe", sinusoidal_pe(max_len, d_model))
        self.encoder = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.decoder = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.generator = nn.Linear(d_model, tgt_vocab)
        self.drop = nn.Dropout(dropout)

    def embed(self, emb, ids):
        return self.drop(emb(ids) * math.sqrt(self.d_model) + self.pe[: ids.size(1)])

    def encode(self, src):
        src_mask = (src != self.pad_id)[:, None, None, :]            # (B, 1, 1, S)
        x = self.embed(self.src_emb, src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, tgt, memory, src_mask):
        T = tgt.size(1)
        causal = torch.ones(T, T, dtype=torch.bool, device=tgt.device).tril()
        tgt_mask = (tgt != self.pad_id)[:, None, None, :] & causal   # (B, 1, T, T)
        y = self.embed(self.tgt_emb, tgt)
        for layer in self.decoder:
            y = layer(y, memory, tgt_mask, src_mask)
        return y

    def forward(self, src, tgt):          # tgt 为右移一位的目标序列（以 BOS 开头）
        memory, src_mask = self.encode(src)
        return self.generator(self.decode(tgt, memory, src_mask))   # (B, T, tgt_vocab)
