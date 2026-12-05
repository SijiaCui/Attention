import math
import torch


def flash_attention(q, k, v, block_q=64, block_k=64, causal=False):
    """
    用 PyTorch 模拟 FlashAttention 前向：分块 + online softmax，
    全程不生成 L×S 的注意力矩阵。q: (L, d)  k, v: (S, d)；causal 时假设 L == S
    """
    L, d = q.shape
    S = k.size(0)
    scale = 1.0 / math.sqrt(d)
    out = torch.empty(L, v.size(1), dtype=q.dtype, device=q.device)
    for i in range(0, L, block_q):                       # 外循环：Q 块（FA2 的顺序）
        qi = q[i:i + block_q] * scale                    # (Bq, d)
        n = qi.size(0)
        m = q.new_full((n, 1), float("-inf"))            # 每行当前的最大值
        l = q.new_zeros(n, 1)                            # 每行当前的 softmax 分母
        acc = q.new_zeros(n, v.size(1))                  # 未归一化的输出累加
        for j in range(0, S, block_k):                   # 内循环：K/V 块
            if causal and j > i + n - 1:
                break                                    # 整块都在未来，跳过
            s = qi @ k[j:j + block_k].T                  # (Bq, Bk)
            if causal:
                qpos = torch.arange(i, i + n, device=q.device)[:, None]
                kpos = torch.arange(j, j + s.size(1), device=q.device)[None, :]
                s = s.masked_fill(kpos > qpos, float("-inf"))
            m_new = torch.maximum(m, s.max(dim=-1, keepdim=True).values)
            p = torch.exp(s - m_new)                     # 以新最大值为基准
            alpha = torch.exp(m - m_new)                 # 旧累计量的修正因子
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            acc = alpha * acc + p @ v[j:j + block_k]
            m = m_new
        out[i:i + block_q] = acc / l                     # 最后统一除以分母
    return out
