import torch
import torch.nn as nn


class Dropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        assert 0 <= p <= 1
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x                                     # 推理时什么都不做
        if self.p == 1:
            return torch.zeros_like(x)
        mask = (torch.rand_like(x) > self.p).to(x.dtype)   # 以 1-p 的概率保留
        return x * mask / (1 - self.p)                   # inverted dropout：训练时放大
