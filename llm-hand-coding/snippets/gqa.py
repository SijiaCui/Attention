import math
import torch
import torch.nn as nn


class GroupedQueryAttention(nn.Module):
    """n_kv_heads == n_heads 即 MHA；n_kv_heads == 1 即 MQA"""

    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.h, self.h_kv = n_heads, n_kv_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.d_k, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)  # K/V 投影更窄
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.o_proj = nn.Linear(n_heads * self.d_k, d_model, bias=False)

    def forward(self, x, causal=True):
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.h, self.d_k).transpose(1, 2)     # (B, h, L, d)
        k = self.k_proj(x).view(B, L, self.h_kv, self.d_k).transpose(1, 2)  # (B, h_kv, L, d)
        v = self.v_proj(x).view(B, L, self.h_kv, self.d_k).transpose(1, 2)
        # 每 g 个 query 头共用一组 K/V：第 i 个 query 头对应第 i // g 个 kv 头
        g = self.h // self.h_kv
        k = k.repeat_interleave(g, dim=1)                                   # (B, h, L, d)
        v = v.repeat_interleave(g, dim=1)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        if causal:
            mask = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~mask, float("-inf"))
        out = scores.softmax(dim=-1) @ v                                    # (B, h, L, d)
        return self.o_proj(out.transpose(1, 2).reshape(B, L, -1))
