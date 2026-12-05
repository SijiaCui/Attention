import torch
import torch.nn.functional as F


def bce_with_logits(logits, targets):
    # 稳定写法：max(x, 0) - x·y + log(1 + e^{-|x|})，对 x 很大或很小都不会溢出
    loss = logits.clamp(min=0) - logits * targets + torch.log1p(torch.exp(-logits.abs()))
    return loss.mean()


def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """二分类 / 多标签 focal loss（RetinaNet）。targets ∈ {0, 1}，与 logits 同形状"""
    p = torch.sigmoid(logits)
    ce = logits.clamp(min=0) - logits * targets + torch.log1p(torch.exp(-logits.abs()))
    p_t = p * targets + (1 - p) * (1 - targets)                 # 分给真实类别的概率
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * ce).mean()           # 易分样本 p_t→1，权重→0


def focal_loss_multiclass(logits, target, gamma=2.0, alpha=None):
    """logits: (N, C)，target: (N,)；alpha: (C,) 每类权重，可选"""
    logp_t = F.log_softmax(logits, dim=-1).gather(-1, target[:, None]).squeeze(-1)
    loss = -(1 - logp_t.exp()) ** gamma * logp_t
    if alpha is not None:
        loss = alpha[target] * loss
    return loss.mean()
