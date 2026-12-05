import torch


def cross_entropy(logits, target, ignore_index=-100, label_smoothing=0.0, reduction="mean"):
    """
    logits: (N, C)   target: (N,) 类别下标；结果与 F.cross_entropy 一致
    """
    logp = logits - logits.logsumexp(dim=-1, keepdim=True)        # 稳定的 log_softmax
    valid = target != ignore_index
    t = target.masked_fill(~valid, 0)                              # 先换成合法下标再 gather
    nll = -logp.gather(-1, t.unsqueeze(-1)).squeeze(-1)            # -log p_y
    if label_smoothing > 0:
        smooth = -logp.mean(dim=-1)                                # 与均匀分布的交叉熵
        loss = (1 - label_smoothing) * nll + label_smoothing * smooth
    else:
        loss = nll
    loss = loss.masked_fill(~valid, 0.0)           # 不用乘法：忽略位置若是 inf，inf × 0 = NaN
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.sum() / valid.sum().clamp(min=1)                  # 只在有效位置上平均


# 语言模型：logits (B, T, V) 与 input_ids (B, T) 错开一位
# loss = cross_entropy(logits[:, :-1].reshape(-1, V), input_ids[:, 1:].reshape(-1))
