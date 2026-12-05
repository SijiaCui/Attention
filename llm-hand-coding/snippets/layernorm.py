import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d))     # 缩放
        self.beta = nn.Parameter(torch.zeros(d))     # 平移

    def forward(self, x):
        # 对每个 token 的特征维（最后一维）归一化，与 batch 无关
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)     # 有偏方差（除以 d）
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta
