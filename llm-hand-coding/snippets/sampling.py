import torch


def sample_next(logits, temperature=1.0, top_k=0, top_p=1.0,
                repetition_penalty=1.0, prev_ids=None):
    """logits: (B, V) 最后一个位置的 logits；prev_ids: (B, t) 已生成的 token"""
    logits = logits.clone()
    if repetition_penalty != 1.0 and prev_ids is not None:     # CTRL 式重复惩罚
        score = logits.gather(1, prev_ids)
        score = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
        logits.scatter_(1, prev_ids, score)
    if temperature == 0:                                       # 贪心
        return logits.argmax(dim=-1)
    logits = logits / temperature

    if top_k > 0:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]   # 第 k 大的值
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(dim=-1)
        # 去掉「在它之前的累计概率已经 ≥ p」的 token：保留最小集合，且至少留 1 个
        remove = probs.cumsum(dim=-1) - probs >= top_p
        remove[:, 0] = False                                    # top_p = 0 时也保留最大的一个
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)

    return torch.multinomial(logits.softmax(dim=-1), num_samples=1).squeeze(-1)
