import math


def dcg_at_k(rels, k, gain="exp"):
    """rels: 按模型排序后的相关性等级，rels[0] 是排第 1 的结果"""
    s = 0.0
    for i, r in enumerate(rels[:k]):
        g = (2 ** r - 1) if gain == "exp" else r
        s += g / math.log2(i + 2)            # 第 i 位（从 0 数）的折损是 log2(i + 2)
    return s


def ndcg_at_k(rels, k, all_rels=None, gain="exp"):
    """all_rels: 该 query 下所有已标注文档的相关性。
    IDCG 要按全部标注算，只用召回到的几条会把漏召回的损失藏起来。"""
    ideal = sorted(all_rels if all_rels is not None else rels, reverse=True)
    idcg = dcg_at_k(ideal, k, gain)
    return 0.0 if idcg == 0 else dcg_at_k(rels, k, gain) / idcg


def mrr(rels_per_query):
    """每个 query 取第一个相关结果排名的倒数，再对 query 求平均"""
    total = 0.0
    for rels in rels_per_query:
        for i, r in enumerate(rels):
            if r > 0:
                total += 1.0 / (i + 1)
                break
    return total / len(rels_per_query)


def recall_at_k(ranked_ids, relevant_ids, k):
    rel = set(relevant_ids)
    return 0.0 if not rel else len(rel & set(ranked_ids[:k])) / len(rel)


def average_precision(rels, n_relevant=None):
    """二值相关性的 AP：每个命中位置的 precision 之和 / 相关文档总数"""
    hits, s = 0, 0.0
    for i, r in enumerate(rels):
        if r > 0:
            hits += 1
            s += hits / (i + 1)
    n = n_relevant if n_relevant is not None else hits
    return 0.0 if n == 0 else s / n


if __name__ == "__main__":
    ranked = [3, 2, 0, 1]                    # 模型排出来的相关性
    print(ndcg_at_k(ranked, 3), ndcg_at_k(ranked, 3, all_rels=[3, 2, 0, 1, 3]))
    print(mrr([[0, 1, 0], [1, 0]]), average_precision([1, 0, 1, 0]))
