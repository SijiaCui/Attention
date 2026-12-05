import torch


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
        self.t = [0] * len(self.params)                       # 每个参数各自的步数（同 PyTorch）
        self.m = [torch.zeros_like(p) for p in self.params]     # 一阶矩（动量）
        self.v = [torch.zeros_like(p) for p in self.params]     # 二阶矩

    @torch.no_grad()
    def step(self):
        b1, b2 = self.betas
        for i, (p, m, v) in enumerate(zip(self.params, self.m, self.v)):
            if p.grad is None:
                continue                           # 没有梯度的参数不更新，步数也不加
            self.t[i] += 1
            t = self.t[i]
            g = p.grad
            p.mul_(1 - self.lr * self.wd)          # 解耦权重衰减：直接作用在参数上，不进梯度
            m.mul_(b1).add_(g, alpha=1 - b1)       # m = β1·m + (1-β1)·g
            v.mul_(b2).addcmul_(g, g, value=1 - b2)   # v = β2·v + (1-β2)·g²
            m_hat = m / (1 - b1 ** t)              # 偏差修正
            v_hat = v / (1 - b2 ** t)
            p.addcdiv_(m_hat, v_hat.sqrt() + self.eps, value=-self.lr)

    def zero_grad(self):
        for p in self.params:
            p.grad = None


# Adam（L2 正则）的区别只在一行：g = p.grad + wd * p，而不是 p.mul_(1 - lr * wd)
