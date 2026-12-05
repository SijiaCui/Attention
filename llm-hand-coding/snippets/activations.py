import math
import torch


def softmax(x, dim=-1):
    x = x - x.max(dim=dim, keepdim=True).values       # 减最大值，防止 exp 溢出
    e = x.exp()
    return e / e.sum(dim=dim, keepdim=True)


def log_softmax(x, dim=-1):
    # log-sum-exp 技巧：log Σe^x = m + log Σe^(x-m)
    m = x.max(dim=dim, keepdim=True).values
    return x - m - (x - m).exp().sum(dim=dim, keepdim=True).log()


def sigmoid(x):
    # 稳定写法：exp 的参数始终 ≤ 0，正负两侧都不会溢出
    e = torch.exp(-torch.where(x >= 0, x, -x))     # 即 e^{-|x|}；abs() 在 0 处梯度为 0，会算错
    return torch.where(x >= 0, 1 / (1 + e), e / (1 + e))


def gelu(x):                    # 精确版：x·Φ(x)，Φ 为标准正态 CDF
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


def gelu_tanh(x):               # tanh 近似（GPT-2 / BERT 使用）
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def silu(x):                    # 又名 Swish，SwiGLU 的门控激活
    return x * sigmoid(x)
