import torch


def rope_freqs(head_dim, max_len, base=10000.0):
    # θ_i = base^(-2i/d)，i = 0 .. d/2-1；返回位置 m 上的角度 m·θ_i
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    t = torch.arange(max_len).float()
    return torch.outer(t, inv_freq)                                  # (max_len, d/2)


# 写法一：相邻两维 (x0,x1)、(x2,x3)… 看作一个复数，乘上 e^{i·mθ}（Meta 原版 LLaMA）
def apply_rope_complex(x, freqs):
    # x: (B, h, L, d)，freqs: (L, d/2)
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))   # (B,h,L,d/2)
    rot = torch.polar(torch.ones_like(freqs), freqs)                      # cos + i·sin
    return torch.view_as_real(xc * rot).flatten(-2).type_as(x)


# 写法二：前一半与后一半配对旋转（HuggingFace 写法）
def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, freqs):
    emb = torch.cat([freqs, freqs], dim=-1)                          # (L, d)
    return x * emb.cos() + rotate_half(x) * emb.sin()


# 用法：q、k 旋转，v 不旋转
# freqs = rope_freqs(head_dim, max_len)[:L]
# q, k = apply_rope(q, freqs), apply_rope(k, freqs)
