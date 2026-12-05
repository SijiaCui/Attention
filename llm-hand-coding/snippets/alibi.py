import math
import torch


def alibi_slopes(n_heads):
    """每个头一个斜率；头数为 2 的幂时 m_i = 2^(-8i/n)，i = 1..n"""
    def pow2_slopes(n):
        start = 2 ** (-8 / n)
        return [start ** (i + 1) for i in range(n)]

    if math.log2(n_heads).is_integer():
        return torch.tensor(pow2_slopes(n_heads))
    m = 2 ** math.floor(math.log2(n_heads))       # 非 2 的幂：从 2m 的序列里补奇数项
    extra = pow2_slopes(2 * m)[0::2][: n_heads - m]
    return torch.tensor(pow2_slopes(m) + extra)


def alibi_bias(n_heads, L):
    pos = torch.arange(L)
    rel = pos[None, :] - pos[:, None]              # (L, L)：j - i，因果部分 ≤ 0
    return alibi_slopes(n_heads)[:, None, None] * rel   # (h, L, L)


# 用法：scores = q @ k.T / sqrt(d) + alibi_bias(h, L)，再加因果 mask 和 softmax
# 不需要任何位置编码
