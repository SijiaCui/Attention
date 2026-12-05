import torch
import torch.nn as nn


class BatchNorm1d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        # buffer：不参与梯度，但会随 state_dict 保存、随 .to(device) 移动
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):                            # x: (N, C)，在 batch 维上统计
        if self.training:
            n = x.size(0)
            mean = x.mean(dim=0)
            var = ((x - mean) ** 2).mean(dim=0)      # 归一化用有偏方差
            with torch.no_grad():                    # 滑动平均用无偏方差（与 PyTorch 一致）
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean)
                self.running_var.mul_(1 - self.momentum).add_(
                    self.momentum * var * n / (n - 1))
        else:
            mean, var = self.running_mean, self.running_var
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta
