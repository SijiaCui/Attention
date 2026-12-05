import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):                                   # 每个专家是一个小 SwiGLU
    def __init__(self, d, d_ff):
        super().__init__()
        self.w1, self.w3 = nn.Linear(d, d_ff, bias=False), nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    def __init__(self, d_model, d_ff, n_experts=8, top_k=2):
        super().__init__()
        self.n, self.k = n_experts, top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(n_experts)])

    def forward(self, x):
        B, T, D = x.shape
        x = x.reshape(-1, D)                                   # (N, D)，N = B·T 个 token
        probs = self.router(x).softmax(dim=-1)                 # (N, E)
        topk_p, topk_idx = probs.topk(self.k, dim=-1)          # (N, k)
        topk_p = topk_p / topk_p.sum(dim=-1, keepdim=True)     # 在选中的 k 个专家上重新归一化

        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = (topk_idx == e).nonzero(as_tuple=True)  # 哪些 token 的第几个槽选了 e
            if tok.numel() == 0:
                continue
            y = expert(x[tok]) * topk_p[tok, slot].unsqueeze(-1)
            out.index_add_(0, tok, y)                            # 加权结果加回原位置

        # 负载均衡辅助损失（Switch Transformer）：E · Σ_i f_i · P_i
        f = F.one_hot(topk_idx, self.n).float().sum(dim=1).mean(dim=0) / self.k  # 实际分配比例
        P = probs.mean(dim=0)                                                    # 平均路由概率
        aux_loss = self.n * (f * P).sum()
        return out.view(B, T, D), aux_loss
