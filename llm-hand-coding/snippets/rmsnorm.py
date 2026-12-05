import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        # 不减均值、没有 bias：x / sqrt(mean(x²) + eps) * g
        x_fp32 = x.float()                           # 半精度时先转 fp32 算统计量
        rms_inv = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms_inv).type_as(x) * self.weight
