import math
import torch


def sinusoidal_pe(max_len, d_model, base=10000.0):
    """PE(pos, 2i) = sin(pos / base^(2i/d))，PE(pos, 2i+1) = cos(pos / base^(2i/d))"""
    pos = torch.arange(max_len).float().unsqueeze(1)                    # (L, 1)
    # 1 / base^(2i/d) 用 exp(-2i·ln(base)/d) 计算，数值更稳
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(base) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)                                  # 偶数维
    pe[:, 1::2] = torch.cos(pos * div)                                  # 奇数维
    return pe


# 用法（原论文）：x = embedding(ids) * sqrt(d_model) + pe[:L]
# 在 nn.Module 里用 self.register_buffer("pe", sinusoidal_pe(max_len, d))
