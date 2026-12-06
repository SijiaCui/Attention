import torch


def lambdarank_grad(scores, rels, sigma=1.0):
    """单个 query 的 LambdaRank 梯度（损失对每个文档分数的导数）。
    对每对 rel_i > rel_j：λ_ij = −σ / (1 + exp(σ(s_i − s_j))) · |ΔNDCG_ij|，
    s_i 上加 λ_ij，s_j 上加 −λ_ij。梯度下降时 s_i 往上推、s_j 往下压。"""
    n = len(scores)
    gain = 2.0 ** rels - 1
    ideal = torch.sort(gain, descending=True).values
    idcg = (ideal / torch.log2(torch.arange(n, dtype=scores.dtype) + 2)).sum()
    if idcg == 0:                                  # 全是 0 分文档，没有可学的序
        return torch.zeros_like(scores)
    order = torch.argsort(scores, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(n)
    disc = 1.0 / torch.log2(rank.to(scores.dtype) + 2)
    # 交换 i、j 两个文档的位置后 NDCG 的变化量
    delta = (gain[:, None] - gain[None, :]) * (disc[:, None] - disc[None, :]) / idcg
    diff = scores[:, None] - scores[None, :]
    pair = (rels[:, None] > rels[None, :]).to(scores.dtype)
    lam = -sigma * torch.sigmoid(-sigma * diff) * delta.abs() * pair
    return lam.sum(1) - lam.sum(0)


if __name__ == "__main__":
    torch.manual_seed(0)
    rels = torch.tensor([0.0, 3.0, 1.0, 0.0, 2.0])
    s = torch.randn(5)
    for step in range(200):
        s = s - 0.5 * lambdarank_grad(s, rels)     # 梯度下降
    print("排序后的相关性", rels[torch.argsort(s, descending=True)].tolist())
