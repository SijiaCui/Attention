"""
Self-Attention 实现
包含：
  1. NumPy 版本（手动推导，便于理解原理）
  2. PyTorch 版本（Module 封装，可训练）
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def softmax_np(x: np.ndarray) -> np.ndarray:
    """数值稳定的 softmax（沿最后一个轴）"""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    # axis=-1 表示对最后一个维度进行 softmax，keepdims=True 保持维度不变，方便后续广播操作。

    return e / e.sum(axis=-1, keepdims=True)


def self_attention_np(
    X: np.ndarray,          # (seq_len, d_model)
    W_q: np.ndarray,        # (d_model, d_k)
    W_k: np.ndarray,        # (d_model, d_k)
    W_v: np.ndarray,        # (d_model, d_v)
    mask: np.ndarray = None # (seq_len, seq_len)，可选因果掩码
) -> tuple[np.ndarray, np.ndarray]:
    """
    单头 Self-Attention（NumPy）

    返回：
        output      (seq_len, d_v)
        attn_weights (seq_len, seq_len)
    """
    d_k = W_q.shape[-1]

    # @ 是矩阵乘法，等价于 np.dot(X, W_q)
    Q = X @ W_q          # (seq_len, d_k)
    K = X @ W_k          # (seq_len, d_k)
    V = X @ W_v          # (seq_len, d_v)

    # 缩放点积注意力分数
    scores = Q @ K.T / math.sqrt(d_k)   # (seq_len, seq_len)

    # 为什么要除以 sqrt(d_k)？因为 Q 和 K 的维度越大，点积的值就越大，可能导致 softmax 输出过于平坦（接近 one-hot），从而影响训练稳定性。缩放可以缓解这个问题。

    # 可选：因果掩码（上三角置为 -inf）
    if mask is not None:
        scores = np.where(mask == 0, -1e9, scores)

    attn = softmax_np(scores)            # (seq_len, seq_len)
    output = attn @ V                    # (seq_len, d_v)

    return output, attn


class SingleHeadSelfAttention(nn.Module):
    """单头 Self-Attention（PyTorch）"""

    def __init__(self, d_model: int, d_k: int, d_v: int, causal: bool = False):
        super().__init__()
        self.d_k    = d_k
        self.causal = causal

        self.W_q = nn.Linear(d_model, d_k, bias=False)
        self.W_k = nn.Linear(d_model, d_k, bias=False)
        self.W_v = nn.Linear(d_model, d_v, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq_len, d_model)
        返回: output (batch, seq_len, d_v), attn (batch, seq_len, seq_len)
        """
        Q: torch.Tensor = self.W_q(x)   # (B, T, d_k)
        K: torch.Tensor = self.W_k(x)   # (B, T, d_k)
        V: torch.Tensor = self.W_v(x)   # (B, T, d_v)

        # 缩放点积
        scores = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(self.d_k)  # (B, T, T)

        # 因果掩码（下三角保留，其余置 -inf）
        if self.causal:
            T = scores.size(1)
            mask = torch.tril(torch.ones(T, T, device=x.device)).bool()
            scores = scores.masked_fill(~mask, float('-inf'))

        attn   = F.softmax(scores, dim=-1)   # (B, T, T)
        output = torch.bmm(attn, V)          # (B, T, d_v)

        return output, attn


class MultiHeadSelfAttention(nn.Module):
    """多头 Self-Attention（PyTorch）"""

    def __init__(self, d_model: int, num_heads: int, causal: bool = False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.num_heads = num_heads
        self.d_k       = d_model // num_heads
        self.causal    = causal

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, d_model) → (B, heads, T, d_k)"""
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq_len, d_model)
        返回: output (batch, seq_len, d_model), attn (batch, heads, seq_len, seq_len)
        """
        B, T, _ = x.shape

        Q = self._split_heads(self.W_q(x))   # (B, H, T, d_k)
        K = self._split_heads(self.W_k(x))
        V = self._split_heads(self.W_v(x))

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, H, T, T)

        if self.causal:
            mask = torch.tril(torch.ones(T, T, device=x.device)).bool()
            scores = scores.masked_fill(~mask, float('-inf'))

        attn   = F.softmax(scores, dim=-1)                 # (B, H, T, T)
        values = torch.matmul(attn, V)                     # (B, H, T, d_k)

        # 合并多头
        out = values.transpose(1, 2).contiguous().view(B, T, -1)  # (B, T, d_model)
        out = self.W_o(out)

        return out, attn


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)

    # SEQ_LEN: 序列长度，几个token
    # D_MODEL: 每个token的特征维度（输入/输出维度）
    # D_K: 注意力中 Q/K 的维度（通常小于 D_MODEL）
    # D_V: 注意力中 V 的维度（通常小于 D_MODEL）
    
    SEQ_LEN, D_MODEL, D_K, D_V = 5, 8, 4, 4

    # ── NumPy 演示 ──────────────────────────────
    print("=" * 50)
    print("【NumPy 单头 Self-Attention】")
    X     = np.random.randn(SEQ_LEN, D_MODEL)
    W_q   = np.random.randn(D_MODEL, D_K) * 0.1
    W_k   = np.random.randn(D_MODEL, D_K) * 0.1
    W_v   = np.random.randn(D_MODEL, D_V) * 0.1

    out_np, attn_np = self_attention_np(X, W_q, W_k, W_v)
    print(f"输入形状:    {X.shape}")
    print(f"输出形状:    {out_np.shape}")
    print(f"注意力权重:\n{np.round(attn_np, 3)}")

    # 因果掩码版本
    causal_mask = np.tril(np.ones((SEQ_LEN, SEQ_LEN)))
    out_causal, attn_causal = self_attention_np(X, W_q, W_k, W_v, mask=causal_mask)
    print(f"\n[因果掩码] 注意力权重:\n{np.round(attn_causal, 3)}")

    # ── PyTorch 单头演示 ─────────────────────────
    print("\n" + "=" * 50)
    print("【PyTorch 单头 Self-Attention】")
    model_single = SingleHeadSelfAttention(D_MODEL, D_K, D_V, causal=False)
    x_pt = torch.randn(2, SEQ_LEN, D_MODEL)   # batch=2
    out_pt, attn_pt = model_single(x_pt)
    print(f"输入形状:  {tuple(x_pt.shape)}")
    print(f"输出形状:  {tuple(out_pt.shape)}")
    print(f"注意力形状:{tuple(attn_pt.shape)}")

    # ── PyTorch 多头演示 ─────────────────────────
    print("\n" + "=" * 50)
    print("【PyTorch 多头 Self-Attention（4 heads）】")
    model_multi = MultiHeadSelfAttention(D_MODEL, num_heads=4, causal=True)
    out_mh, attn_mh = model_multi(x_pt)
    print(f"输入形状:  {tuple(x_pt.shape)}")
    print(f"输出形状:  {tuple(out_mh.shape)}")
    print(f"注意力形状:{tuple(attn_mh.shape)}  (batch, heads, seq, seq)")

    # 参数量统计
    total = sum(p.numel() for p in model_multi.parameters())
    print(f"多头模型参数量: {total}")
