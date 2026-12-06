import numpy as np


def kmeans(x, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    # k-means++ 初始化：下一个中心按「到最近已选中心距离的平方」成比例抽样
    c = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d2 = ((x[:, None] - np.array(c)[None]) ** 2).sum(-1).min(1)
        p = d2 / d2.sum() if d2.sum() > 0 else None
        c.append(x[rng.choice(len(x), p=p)])
    c = np.array(c)
    for _ in range(iters):
        dist = ((x[:, None] - c[None]) ** 2).sum(-1)
        a = dist.argmin(1)
        new = c.copy()
        for j in range(k):
            if (a == j).any():
                new[j] = x[a == j].mean(0)
            else:                                # 空簇（死码字）：挪到离自己中心最远的点上
                far = dist[np.arange(len(x)), a].argmax()
                new[j] = x[far]
        if np.allclose(new, c):
            break
        c = new
    a = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
    return c, a


class RQKMeans:
    """残差 K-means：每一层只对上一层没解释掉的残差聚类，得到 L 位语义 ID (c1, ..., cL)"""

    def __init__(self, levels=3, k=256, seed=0):
        self.levels, self.k, self.seed = levels, k, seed

    def fit(self, x):
        self.books, r = [], np.asarray(x, dtype=np.float64)
        for level in range(self.levels):
            c, a = kmeans(r, self.k, seed=self.seed + level)
            self.books.append(c)
            r = r - c[a]
        return self

    def encode(self, x):
        codes, r = [], np.asarray(x, dtype=np.float64)
        for c in self.books:
            a = ((r[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            codes.append(a)
            r = r - c[a]
        return np.stack(codes, 1)

    def decode(self, codes):
        return sum(c[codes[:, i]] for i, c in enumerate(self.books))


def dedup(codes):
    """ID 冲突：多个 item 落在同一组 (c1..cL) 上时，追加一位序号把它们区分开（TIGER 的做法）"""
    seen, out = {}, []
    for row in map(tuple, codes.tolist()):
        j = seen.get(row, 0)
        seen[row] = j + 1
        out.append(row + (j,))
    return np.array(out)


if __name__ == "__main__":
    x = np.random.default_rng(0).normal(size=(2000, 16))
    rq = RQKMeans(levels=3, k=16).fit(x)
    codes = rq.encode(x)
    for level in range(1, 4):
        err = ((x - sum(rq.books[i][codes[:, i]] for i in range(level))) ** 2).mean()
        print(f"前 {level} 层重建 MSE {err:.4f}")
    sid = dedup(codes)
    print("冲突的 item 数", int((sid[:, -1] > 0).sum()), "示例 ID", sid[0])
