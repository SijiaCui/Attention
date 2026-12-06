import torch
import torch.nn.functional as F


def inbatch_softmax_loss(q, d, item_ids, log_q=None, tau=0.05, hard=None):
    """双塔召回的 batch 内 softmax 损失。
    q: (B, D) query 塔输出；d: (B, D) 正例 item 塔输出，第 i 行是第 i 个 query 的正例
    item_ids: (B,) 正例 item 的 id，同一 item 在 batch 里出现多次时，其他列不能当负例
    log_q: (B,) 每个 item 被采进 batch 的对数概率（约等于流行度），做 logQ 校正
    hard: (B, H, D) 可选的难负例，它们不是按 q 采样的，不做校正"""
    q, d = F.normalize(q, dim=-1), F.normalize(d, dim=-1)
    logits = q @ d.T / tau                                    # (B, B)
    if log_q is not None:
        logits = logits - log_q.unsqueeze(0)                  # 第 j 列整体减去 log q_j
    same = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    eye = torch.eye(len(q), dtype=torch.bool, device=q.device)
    logits = logits.masked_fill(same & ~eye, float("-inf"))   # 屏蔽假负例
    if hard is not None:
        h = torch.einsum("bd,bhd->bh", q, F.normalize(hard, dim=-1)) / tau
        logits = torch.cat([logits, h], dim=1)
    labels = torch.arange(len(q), device=q.device)
    return F.cross_entropy(logits, labels)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, D = 8, 16
    q, d = torch.randn(B, D, requires_grad=True), torch.randn(B, D)
    ids = torch.tensor([0, 1, 2, 2, 3, 4, 5, 6])                # item 2 出现了两次
    freq = torch.tensor([0.30, 0.10, 0.05, 0.05, 0.20, 0.10, 0.15, 0.05])
    loss = inbatch_softmax_loss(q, d, ids, log_q=freq.log(), hard=torch.randn(B, 4, D))
    loss.backward()
    print(loss.item(), q.grad.norm().item())
