import torch
import torch.nn as nn
import torch.nn.functional as F


class FFN(nn.Module):
    """原版 Transformer / BERT：Linear → 激活 → Linear，隐层通常为 4d"""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class SwiGLU(nn.Module):
    """LLaMA：down( SiLU(gate(x)) ⊙ up(x) )，三个矩阵都不带 bias"""

    def __init__(self, d_model, d_ff=None, multiple_of=256):
        super().__init__()
        if d_ff is None:
            # 三个矩阵 3·d·h ≈ 原版两个矩阵 2·d·4d  →  h ≈ 8d/3，再向上取整
            d_ff = int(8 * d_model / 3)
            d_ff = multiple_of * ((d_ff + multiple_of - 1) // multiple_of)
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))
