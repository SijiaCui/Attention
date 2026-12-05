import torch


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """
    rewards, dones: (T,)   values: (T+1,)，最后一个是 bootstrap 用的 V(s_T)
    返回 advantages (T,) 和 returns (T,)
    """
    T = rewards.size(0)
    adv = torch.zeros(T)
    gae = 0.0
    for t in reversed(range(T)):                                # 从后往前递推
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * not_done - values[t]   # TD 误差
        gae = delta + gamma * lam * not_done * gae
        adv[t] = gae
    returns = adv + values[:-1]                                 # value 的回归目标
    return adv, returns


def ppo_loss(logp_new, logp_old, adv, v_new, v_old, returns, clip_eps=0.2, vf_coef=0.5):
    """所有输入形状相同（逐 token 或逐步）；adv 通常已在 batch 内标准化"""
    ratio = torch.exp(logp_new - logp_old)                      # π_θ / π_old
    surr1 = ratio * adv
    surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
    pg_loss = -torch.min(surr1, surr2).mean()                   # 取悲观下界
    # value loss 也做 clip，防止 critic 一步走太远
    v_clip = v_old + (v_new - v_old).clamp(-clip_eps, clip_eps)
    vf_loss = 0.5 * torch.max((v_new - returns) ** 2, (v_clip - returns) ** 2).mean()
    clip_frac = ((ratio - 1).abs() > clip_eps).float().mean()   # 监控更新幅度
    return pg_loss + vf_coef * vf_loss, pg_loss, vf_loss, clip_frac
