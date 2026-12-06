import importlib.util
import itertools
import math
import pathlib
import random
import sys
import traceback

import numpy as np
import torch
import torch.nn.functional as F

SNIP = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../snippets").resolve()
results = {}


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SNIP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test(name):
    def deco(fn):
        try:
            torch.manual_seed(0)
            random.seed(0)
            fn(load(name))
            results[name] = "ok"
        except Exception:
            results[name] = "FAIL\n" + traceback.format_exc()
        return fn
    return deco


@test("ndcg")
def _(m):
    from sklearn.metrics import average_precision_score, ndcg_score
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 20))
        y = rng.integers(0, 4, n).astype(float)
        s = rng.permutation(n).astype(float)          # 无并列分数
        ranked = y[np.argsort(-s)].tolist()
        for k in (1, 3, 5, n):
            ref = ndcg_score([y], [s], k=k) if y.sum() > 0 else 0.0
            assert abs(m.ndcg_at_k(ranked, k, gain="linear") - ref) < 1e-9
        # 指数增益：与按定义直接计算的结果一致
        dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ranked[:5]))
        idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(sorted(ranked, reverse=True)[:5]))
        assert abs(m.ndcg_at_k(ranked, 5) - (dcg / idcg if idcg else 0.0)) < 1e-9
        b = (y > 1).astype(int)
        if b.sum() > 0:
            assert abs(m.average_precision(b[np.argsort(-s)].tolist()) - average_precision_score(b, s)) < 1e-9
    # 只召回到部分文档时，IDCG 要按全部标注计算
    assert m.ndcg_at_k([1], 5, all_rels=[1, 3]) < m.ndcg_at_k([1], 5) == 1.0
    assert abs(m.mrr([[0, 0, 1], [1], [0, 0]]) - (1 / 3 + 1) / 3) < 1e-12
    assert m.recall_at_k([5, 1, 9], [1, 2], 2) == 0.5


@test("bm25")
def _(m):
    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(30)]
    for _ in range(30):
        docs = [[rng.choice(vocab) for _ in range(rng.randint(1, 15))] for _ in range(rng.randint(3, 40))]
        k1, b = rng.uniform(0.5, 2.0), rng.uniform(0, 1)
        bm = m.BM25(docs, k1=k1, b=b)
        N, avgdl = len(docs), sum(map(len, docs)) / len(docs)
        query = [rng.choice(vocab) for _ in range(rng.randint(1, 4))]
        brute = []
        for i, d in enumerate(docs):                  # 暴力：对每篇文档按公式逐项计算
            sc, hit = 0.0, False
            for t in set(query):
                tf, df = d.count(t), sum(t in x for x in docs)
                if tf:
                    hit = True
                    idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                    sc += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
            if hit:
                brute.append((i, sc))
        brute.sort(key=lambda x: (-x[1], x[0]))
        got = bm.search(query, k=5)
        assert [i for i, _ in got] == [i for i, _ in brute[:5]], (got, brute[:5])
        assert all(abs(a[1] - c[1]) < 1e-9 for a, c in zip(got, brute))
    # tf 饱和：词频翻倍，得分增长不到两倍
    bm = m.BM25([["a"], ["a", "a"], ["b"]], b=0)
    s1, s2 = bm.term_score("a", 0, 1), bm.term_score("a", 1, 2)
    assert s1 < s2 < 2 * s1


@test("rq-kmeans")
def _(m):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(0)
    # 4 个大簇，每个大簇内部是同样的 4 个小偏移：第一层应还原大簇，第二层应还原小偏移
    top = rng.normal(size=(4, 8)) * 100
    sub = rng.normal(size=(4, 8)) * 10
    ta, sa = rng.integers(0, 4, 2000), rng.integers(0, 4, 2000)
    x = top[ta] + sub[sa] + rng.normal(size=(2000, 8)) * 0.3
    rq = m.RQKMeans(levels=3, k=4).fit(x)
    codes = rq.encode(x)
    assert codes.shape == (2000, 3) and codes.min() >= 0 and codes.max() < 4
    assert adjusted_rand_score(ta, codes[:, 0]) == 1.0
    assert adjusted_rand_score(sa, codes[:, 1]) == 1.0
    errs = [((x - sum(rq.books[i][codes[:, i]] for i in range(l))) ** 2).mean() for l in range(1, 4)]
    assert errs[0] > errs[1] >= errs[2]
    assert np.allclose(rq.decode(codes), sum(rq.books[i][codes[:, i]] for i in range(3)))
    # 单层 k-means 与 sklearn 的目标函数一致
    c, a = m.kmeans(x, 16, seed=1)
    inertia = ((x - c[a]) ** 2).sum()
    ref = KMeans(16, n_init=10, random_state=0).fit(x).inertia_
    assert inertia <= ref * 1.02, (inertia, ref)
    # 冲突处理：加一位后全部唯一，且前缀不变
    y = rng.normal(size=(500, 4))
    small = m.RQKMeans(levels=2, k=3).fit(y).encode(y)
    sid = m.dedup(small)
    assert len({tuple(r) for r in sid.tolist()}) == 500
    assert (sid[:, :2] == small).all() and (sid[:, 2] > 0).any()


@test("trie-beam")
def _(m):
    V, L = 5, 3
    gen = torch.Generator().manual_seed(0)
    all_seqs = list(itertools.product(range(V), repeat=L))
    perm = torch.randperm(len(all_seqs), generator=gen).tolist()
    items = [all_seqs[i] for i in perm[:40]]
    table = {}

    def step_fn(prefix):
        return torch.stack([table.setdefault(tuple(p), torch.randn(V, generator=gen) * 2) for p in prefix.tolist()])

    def seq_logp(s):
        tot = 0.0
        for t in range(L):
            tot += torch.log_softmax(step_fn(torch.tensor([s[:t]], dtype=torch.long).view(1, t)), -1)[0, s[t]].item()
        return tot

    trie = m.Trie(items)
    brute = sorted(((s, seq_logp(s)) for s in items), key=lambda x: -x[1])
    # beam 不小于合法 ID 数时，约束 beam search 等价于穷举
    got = m.constrained_beam_search(step_fn, trie, L, beam=len(all_seqs))
    assert [s for s, _ in got] == [s for s, _ in brute]
    assert all(abs(a[1] - b[1]) < 1e-5 for a, b in zip(got, brute))
    # 小 beam：结果都合法、不重复、按分数降序，分数与真实序列概率一致
    valid = set(items)
    for beam in (1, 3, 8):
        got = m.constrained_beam_search(step_fn, trie, L, beam=beam)
        assert len(got) == beam and all(s in valid for s, _ in got)
        assert len({s for s, _ in got}) == beam
        assert all(got[i][1] >= got[i + 1][1] for i in range(beam - 1))
        assert all(abs(lp - seq_logp(s)) < 1e-5 for s, lp in got)
    # 合法 ID 少于 beam 时只返回合法的那几个
    few = m.Trie(items[:2])
    assert {s for s, _ in m.constrained_beam_search(step_fn, few, L, beam=10)} == set(items[:2])


@test("inbatch-logq")
def _(m):
    B, D, H, tau = 6, 8, 3, 0.1
    q, d, hard = torch.randn(B, D, dtype=torch.float64), torch.randn(B, D, dtype=torch.float64), torch.randn(B, H, D, dtype=torch.float64)
    ids = torch.tensor([3, 1, 3, 7, 2, 1])
    logq = torch.rand(B, dtype=torch.float64).log()

    def ref(log_q, use_hard):                         # 逐行写出来的参考实现
        qn, dn, hn = F.normalize(q, dim=-1), F.normalize(d, dim=-1), F.normalize(hard, dim=-1)
        total = 0.0
        for i in range(B):
            terms = []
            for j in range(B):
                if j != i and ids[j] == ids[i]:
                    continue
                terms.append((qn[i] @ dn[j]) / tau - (log_q[j] if log_q is not None else 0.0))
            if use_hard:
                terms += [(qn[i] @ hn[i, h]) / tau for h in range(H)]
            pos = (qn[i] @ dn[i]) / tau - (log_q[i] if log_q is not None else 0.0)
            total += torch.logsumexp(torch.stack(terms), 0) - pos
        return total / B

    for lq, hd in [(None, False), (logq, False), (logq, True), (None, True)]:
        got = m.inbatch_softmax_loss(q, d, ids, log_q=lq, tau=tau, hard=hard if hd else None)
        assert torch.allclose(got, ref(lq, hd), atol=1e-10), (got, ref(lq, hd))
    # 所有 item 采样概率相同时，logQ 校正不改变损失
    uni = torch.full((B,), math.log(1 / B), dtype=torch.float64)
    assert torch.allclose(m.inbatch_softmax_loss(q, d, ids, log_q=uni, tau=tau), m.inbatch_softmax_loss(q, d, ids, tau=tau))
    qq = q.clone().requires_grad_(True)
    m.inbatch_softmax_loss(qq, d, ids, log_q=logq, tau=tau, hard=hard).backward()
    assert torch.isfinite(qq.grad).all()


@test("lambdarank")
def _(m):
    for _ in range(200):
        n = random.randint(2, 12)
        s = torch.randn(n, dtype=torch.float64)
        rels = torch.randint(0, 4, (n,)).to(torch.float64)
        lam = m.lambdarank_grad(s, rels, sigma=1.5)
        # 参考：按 |ΔNDCG| 加权的 RankNet 损失（权重视为常数），对分数求 autograd 梯度
        x = s.clone().requires_grad_(True)
        order = torch.argsort(s, descending=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(n)
        gain = 2 ** rels - 1
        disc = 1 / torch.log2(rank.double() + 2)
        idcg = (torch.sort(gain, descending=True).values / torch.log2(torch.arange(n).double() + 2)).sum()
        loss = x.sum() * 0
        for i in range(n):
            for j in range(n):
                if rels[i] > rels[j]:
                    w = abs((gain[i] - gain[j]) * (disc[i] - disc[j]) / idcg)
                    loss = loss + w * F.softplus(-1.5 * (x[i] - x[j]))
        if idcg > 0 and loss.requires_grad:
            loss.backward()
            assert torch.allclose(lam, x.grad, atol=1e-10)
        assert abs(lam.sum().item()) < 1e-9
    assert (m.lambdarank_grad(torch.randn(4), torch.zeros(4)) == 0).all()
    # 用 lambda 做梯度下降，NDCG 会升到 1
    rels = torch.tensor([0.0, 3.0, 1.0, 0.0, 2.0])
    s = torch.randn(5)
    for _ in range(200):
        s = s - 0.5 * m.lambdarank_grad(s, rels)
    assert rels[torch.argsort(s, descending=True)].tolist() == [3.0, 2.0, 1.0, 0.0, 0.0]


if __name__ == "__main__":
    for k, v in results.items():
        print(f"{k:14s} {v}")
    ok = sum(v == "ok" for v in results.values())
    print(f"{ok} / {len(results)} passed")
    sys.exit(0 if ok == len(results) else 1)
