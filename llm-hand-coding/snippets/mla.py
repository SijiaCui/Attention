import math
import torch
import torch.nn as nn


def apply_rope(x, pos, base=10000.0):
    """x: (..., T, d)，pos: (T,)；rotate_half 写法"""
    d = x.size(-1)
    inv_freq = 1.0 / base ** (torch.arange(0, d, 2, device=x.device).float() / d)
    ang = pos[:, None].float() * inv_freq[None, :]              # (T, d/2)
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class MLA(nn.Module):
    """DeepSeek-V2 的 Multi-head Latent Attention（简化：省略了压缩向量上的 RMSNorm）"""

    def __init__(self, d_model=512, n_heads=8, d_head=64, d_c=128, d_cq=192, d_rope=32):
        super().__init__()
        self.h, self.dh, self.dr = n_heads, d_head, d_rope
        # Q 路径：先压缩再展开
        self.w_dq = nn.Linear(d_model, d_cq, bias=False)
        self.w_uq = nn.Linear(d_cq, n_heads * d_head, bias=False)
        self.w_qr = nn.Linear(d_cq, n_heads * d_rope, bias=False)    # 每个头的 RoPE 部分
        # KV 路径：压缩成 latent c_kv，推理时只缓存它
        self.w_dkv = nn.Linear(d_model, d_c, bias=False)
        self.w_uk = nn.Linear(d_c, n_heads * d_head, bias=False)
        self.w_uv = nn.Linear(d_c, n_heads * d_head, bias=False)
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)           # 所有头共享的 RoPE key
        self.w_o = nn.Linear(n_heads * d_head, d_model, bias=False)

    def forward(self, x, cache=None):
        B, T, _ = x.shape
        h, dh, dr = self.h, self.dh, self.dr
        start = 0 if cache is None else cache[0].size(1)
        pos = torch.arange(start, start + T, device=x.device)

        c_q = self.w_dq(x)
        q_c = self.w_uq(c_q).view(B, T, h, dh).transpose(1, 2)                  # (B,h,T,dh)
        q_r = apply_rope(self.w_qr(c_q).view(B, T, h, dr).transpose(1, 2), pos)  # (B,h,T,dr)

        c_kv = self.w_dkv(x)                                                     # (B,T,d_c)
        k_r = apply_rope(self.w_kr(x).unsqueeze(1), pos)                         # (B,1,T,dr)
        if cache is not None:            # 缓存 latent + 共享 RoPE key，而不是完整的 K/V
            c_kv = torch.cat([cache[0], c_kv], dim=1)
            k_r = torch.cat([cache[1], k_r], dim=2)
        new_cache = (c_kv, k_r)
        S = c_kv.size(1)

        k_c = self.w_uk(c_kv).view(B, S, h, dh).transpose(1, 2)                  # (B,h,S,dh)
        v = self.w_uv(c_kv).view(B, S, h, dh).transpose(1, 2)
        # 内容部分 + 位置部分，等价于 [q_c; q_r] 与 [k_c; k_r] 拼接后做点积
        scores = q_c @ k_c.transpose(-2, -1) + q_r @ k_r.transpose(-2, -1)
        scores = scores / math.sqrt(dh + dr)
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        scores = scores.masked_fill(~mask, float("-inf"))
        out = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, h * dh)
        return self.w_o(out), new_cache
