import torch
import torch.nn.functional as F


def sequence_logprob(logits, labels, loss_mask):
    """
    logits: (B, T, V)  labels: (B, T)
    loss_mask: (B, T)，response 部分为 1，prompt 与 padding 为 0
    返回每条序列 response 部分的 log π(y|x) 之和: (B,)
    """
    logits = logits[:, :-1]                       # 第 t 个位置预测第 t+1 个 token
    labels = labels[:, 1:]
    mask = loss_mask[:, 1:].float()
    logp = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(dim=-1)


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    """四个输入都是 (B,) 的序列 log-prob；ref 来自冻结的参考模型（通常是 SFT 模型）"""
    chosen_reward = beta * (pi_chosen - ref_chosen)          # 隐式奖励 β·log(π / π_ref)
    rejected_reward = beta * (pi_rejected - ref_rejected)
    loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()
    reward_acc = (chosen_reward > rejected_reward).float().mean()   # 监控用
    return loss, chosen_reward.detach(), rejected_reward.detach(), reward_acc
