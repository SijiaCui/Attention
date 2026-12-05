import torch


def grpo_advantages(rewards, group_size, eps=1e-4):
    """rewards: (B·G,)，同一个 prompt 的 G 个回答相邻排列"""
    r = rewards.view(-1, group_size)
    adv = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + eps)
    return adv.view(-1)                       # 组内标准化，代替 critic 当 baseline


def grpo_loss(logp, logp_old, logp_ref, adv, mask, clip_eps=0.2, beta=0.04):
    """
    logp / logp_old / logp_ref: (N, T)，当前 / 采样时 / 参考策略在每个 token 上的 log-prob
    adv: (N,) 序列级优势，广播到该序列每个 token；mask: (N, T)，response token 为 1
    """
    ratio = torch.exp(logp - logp_old)
    a = adv.unsqueeze(-1)
    pg = -torch.min(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a)
    log_r = logp_ref - logp
    kl = torch.exp(log_r) - log_r - 1         # k3 估计，直接加进 loss（而不是 reward）
    per_token = (pg + beta * kl) * mask
    # 原版：先在每条回答内按长度平均，再在回答间平均
    # DAPO：per_token.sum() / mask.sum()，按 token 总数平均
    return (per_token.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)).mean()
