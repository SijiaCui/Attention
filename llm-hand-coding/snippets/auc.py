import numpy as np


def auc(labels, scores):
    """
    AUC = P(正样本得分 > 负样本得分)，并列算 0.5
    秩和公式：(正样本秩和 − n₊(n₊+1)/2) / (n₊·n₋)，复杂度 O(n log n)
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    n = len(scores)
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(n)
    i = 0
    while i < n:                                     # 并列分数取平均秩
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1      # 秩从 1 开始
        i = j + 1
    n_pos = int((labels == 1).sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("只有一个类别时 AUC 无定义")
    return (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
