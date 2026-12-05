import torch


def speculative_verify(p_target, q_draft, draft_tokens):
    """
    投机采样的验证步骤（Leviathan et al. 2023 / Chen et al. 2023）
    p_target: (K+1, V) 大模型一次前向得到的 K+1 个位置的分布
    q_draft:  (K, V)   小模型草拟每个 token 时的分布
    draft_tokens: (K,) 小模型草拟的 token
    返回本轮最终输出的 token 列表（长度 1 ~ K+1）
    """
    out = []
    for i, x in enumerate(draft_tokens.tolist()):
        accept_prob = torch.clamp(p_target[i, x] / q_draft[i, x], max=1.0)
        if torch.rand(()) < accept_prob:                     # 以 min(1, p/q) 接受
            out.append(x)
            continue
        residual = (p_target[i] - q_draft[i]).clamp(min=0)    # 拒绝：从 max(0, p-q) 重采样
        out.append(torch.multinomial(residual / residual.sum(), 1).item())
        return out                                            # 后面的草稿全部作废
    out.append(torch.multinomial(p_target[-1], 1).item())     # 全部接受，额外白送一个
    return out
