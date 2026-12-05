import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 32000
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    max_len: int = 2048
    rope_base: float = 10000.0
    eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_cache(head_dim, max_len, base):
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    freqs = torch.outer(torch.arange(max_len).float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)                  # (max_len, head_dim)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):                                 # x: (B, h, T, head_dim)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.h_kv, self.hd = c.n_heads, c.n_kv_heads, c.d_model // c.n_heads
        self.wq = nn.Linear(c.d_model, self.h * self.hd, bias=False)
        self.wk = nn.Linear(c.d_model, self.h_kv * self.hd, bias=False)
        self.wv = nn.Linear(c.d_model, self.h_kv * self.hd, bias=False)
        self.wo = nn.Linear(self.h * self.hd, c.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.h_kv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.h_kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k = k.repeat_interleave(self.h // self.h_kv, dim=1)    # GQA
        v = v.repeat_interleave(self.h // self.h_kv, dim=1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.hd)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        out = scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v
        return self.wo(out.transpose(1, 2).reshape(B, T, -1))


class FeedForward(nn.Module):                                # SwiGLU
    def __init__(self, d, multiple_of=64):
        super().__init__()
        hidden = multiple_of * ((int(8 * d / 3) + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(d, hidden, bias=False)             # gate
        self.w3 = nn.Linear(d, hidden, bias=False)             # up
        self.w2 = nn.Linear(hidden, d, bias=False)             # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(c.d_model, c.eps), Attention(c)
        self.ffn_norm, self.ffn = RMSNorm(c.d_model, c.eps), FeedForward(c.d_model)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)         # Pre-Norm + 残差
        return x + self.ffn(self.ffn_norm(x))


class LLaMA(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.norm = RMSNorm(c.d_model, c.eps)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight              # 输入输出 embedding 共享（可选）
        cos, sin = rope_cache(c.d_model // c.n_heads, c.max_len, c.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.cos[:T], self.sin[:T])
        logits = self.lm_head(self.norm(x))                    # (B, T, V)
        loss = None
        if targets is not None:       # targets 通常就是 idx，prompt / padding 处填 -100
            loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), targets[:, 1:].flatten(),
                                   ignore_index=-100)          # 第 t 位预测第 t+1 位
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):                        # 无 KV cache：每步重算整段
            logits, _ = self(idx[:, -self.c.max_len:])
            logits = logits[:, -1] / temperature
            if top_k is not None:
                kth = logits.topk(top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            next_id = torch.multinomial(logits.softmax(-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
