import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_q, x_kv=None, mask=None):
        """
        x_q: (B, L, D)；x_kv 为 None 时是 self-attention，否则是 cross-attention
        mask: bool，True=可见，可广播到 (B, h, L, S)，如 padding mask (B, 1, 1, S)
        """
        x_kv = x_q if x_kv is None else x_kv
        B, L, _ = x_q.shape
        S = x_kv.size(1)
        # (B, L, D) -> (B, L, h, d_k) -> (B, h, L, d_k)
        q = self.q_proj(x_q).view(B, L, self.h, self.d_k).transpose(1, 2)
        k = self.k_proj(x_kv).view(B, S, self.h, self.d_k).transpose(1, 2)
        v = self.v_proj(x_kv).view(B, S, self.h, self.d_k).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)        # (B, h, L, S)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        attn = self.dropout(scores.softmax(dim=-1))
        out = attn @ v                                                  # (B, h, L, d_k)
        out = out.transpose(1, 2).contiguous().view(B, L, self.h * self.d_k)
        return self.o_proj(out)
