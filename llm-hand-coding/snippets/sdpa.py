import math
import torch
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None, is_causal=False, dropout_p=0.0):
    """
    q: (..., L, d)   k: (..., S, d)   v: (..., S, d_v)
    mask: bool，True 表示可以看到，能广播到 (..., L, S)
    """
    d = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)          # (..., L, S)
    if is_causal:
        L, S = q.size(-2), k.size(-2)
        # 右下对齐：第 i 个 query 能看到前 S-L+i+1 个 key，兼容 KV cache 增量解码
        causal = torch.ones(L, S, dtype=torch.bool, device=q.device).tril(S - L)
        scores = scores.masked_fill(~causal, float("-inf"))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = scores.softmax(dim=-1)                             # 在 key 维上归一化
    if dropout_p > 0:
        attn = F.dropout(attn, p=dropout_p)
    return attn @ v, attn                                     # (..., L, d_v)
