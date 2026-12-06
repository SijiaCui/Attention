import torch


class Trie:
    """把所有合法的语义 ID 序列建成前缀树"""

    def __init__(self, seqs):
        self.root = {}
        for s in seqs:
            node = self.root
            for t in s:
                node = node.setdefault(int(t), {})

    def children(self, prefix):
        node = self.root
        for t in prefix:
            node = node[t]
        return list(node)


@torch.no_grad()
def constrained_beam_search(step_fn, trie, depth, beam):
    """step_fn(prefix: LongTensor (B, t)) -> logits (B, V)：给定已生成的前缀，返回下一位的 logits。
    每一步只允许走到前缀树里存在的子节点。返回 [(sid, log_prob)]，按概率从高到低。"""
    beams = [((), 0.0)]
    for t in range(depth):
        prefix = torch.tensor([p for p, _ in beams], dtype=torch.long).view(len(beams), t)
        logp = torch.log_softmax(step_fn(prefix).float(), dim=-1)
        mask = torch.full_like(logp, float("-inf"))
        for i, (p, _) in enumerate(beams):
            mask[i, trie.children(p)] = 0.0       # 不在前缀树上的 token 置 −inf
        total = torch.tensor([s for _, s in beams]).unsqueeze(1) + logp + mask
        flat = total.view(-1)
        k = min(beam, int(torch.isfinite(flat).sum()))   # 合法分支可能少于 beam
        top = flat.topk(k)
        V = logp.size(1)
        beams = [(beams[i // V][0] + (i % V,), v)
                 for v, i in zip(top.values.tolist(), top.indices.tolist())]
    return beams


if __name__ == "__main__":
    torch.manual_seed(0)
    V, L = 8, 3
    items = {tuple(torch.randint(0, V, (L,)).tolist()) for _ in range(30)}
    table = {}

    def step_fn(prefix):                          # 玩具「模型」：每个前缀对应一组固定的随机 logits
        return torch.stack([table.setdefault(tuple(p), torch.randn(V)) for p in prefix.tolist()])

    for sid, lp in constrained_beam_search(step_fn, Trie(items), L, beam=5):
        print(sid, round(lp, 3), sid in items)
