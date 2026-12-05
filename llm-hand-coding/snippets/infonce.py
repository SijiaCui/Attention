import torch
import torch.nn.functional as F


def info_nce(query, key, temperature=0.07):
    """
    query, key: (N, D)；第 i 个 query 的正样本是第 i 个 key，
    batch 内其余 N-1 个 key 都是负样本（in-batch negatives）
    """
    q = F.normalize(query, dim=-1)
    k = F.normalize(key, dim=-1)
    logits = q @ k.T / temperature                       # (N, N) 余弦相似度 / τ
    labels = torch.arange(q.size(0), device=q.device)    # 正样本在对角线上
    return F.cross_entropy(logits, labels)


def clip_loss(img_emb, txt_emb, logit_scale):
    """logit_scale 是可学习的 log(1/τ)，CLIP 初始化为 log(1/0.07)"""
    img = F.normalize(img_emb, dim=-1)
    txt = F.normalize(txt_emb, dim=-1)
    logits = logit_scale.exp() * img @ txt.T             # (N, N)
    labels = torch.arange(img.size(0), device=img.device)
    # 图→文、文→图两个方向的交叉熵取平均
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
