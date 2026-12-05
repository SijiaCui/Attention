import torch
import torch.nn.functional as F


def kl_div(p_logits, q_logits):
    """KL(P ‖ Q) = Σ p·(log p − log q)，按样本平均。P 通常是 target / teacher"""
    logp = F.log_softmax(p_logits, dim=-1)
    logq = F.log_softmax(q_logits, dim=-1)
    return (logp.exp() * (logp - logq)).sum(dim=-1).mean()


# 对应的 PyTorch 写法：注意 input 是 log Q，target 是 P，顺序与数学记号相反
# F.kl_div(logq, logp, reduction="batchmean", log_target=True)


def distill_loss(student_logits, teacher_logits, T=2.0):
    # Hinton 蒸馏：软化后的 KL(teacher ‖ student)，乘 T² 让梯度量级不随 T 变化
    return kl_div(teacher_logits / T, student_logits / T) * T * T


def kl_estimators(logp, logp_ref):
    """
    RLHF 中估计 KL(π ‖ π_ref)：只有从 π 采样到的 token 的 log 概率
    logp, logp_ref: (N,)，当前策略 / 参考策略在采样 token 上的 log-prob
    """
    log_r = logp_ref - logp                     # r = π_ref / π
    k1 = -log_r                                 # 无偏，方差大，单个样本可能为负
    k2 = 0.5 * log_r ** 2                       # 有偏，方差小
    k3 = log_r.exp() - 1 - log_r                # 无偏且恒 ≥ 0（GRPO 使用）
    return k1.mean(), k2.mean(), k3.mean()
