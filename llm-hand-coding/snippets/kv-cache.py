import math
import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.h, self.d_k = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)          # 合并的 QKV 投影
        self.o_proj = nn.Linear(d_model, d_model)

    def forward(self, x, kv_cache=None):
        """
        x: (B, T, D)。prefill 时 T = prompt 长度；decode 时 T = 1
        kv_cache: (k_past, v_past)，形状 (B, h, T_past, d_k)，第一次调用为 None
        返回: 输出 (B, T, D)，以及更新后的 cache
        """
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = [t.view(B, T, self.h, self.d_k).transpose(1, 2) for t in (q, k, v)]
        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat([k_past, k], dim=2)                # 在序列维上拼接
            v = torch.cat([v_past, v], dim=2)
        new_cache = (k, v)

        S = k.size(2)                                        # S = T_past + T
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)   # (B, h, T, S)
        # 新 token 中第 i 个位于全局位置 S-T+i，只能看到它及之前的位置
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        scores = scores.masked_fill(~mask, float("-inf"))
        out = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out), new_cache


# 用法：先 prefill 整段 prompt，再逐个 token 解码
# y, cache = attn(prompt_emb)
# for _ in range(n):
#     y, cache = attn(next_tok_emb, cache)
