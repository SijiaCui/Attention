import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    """x → Linear → ReLU → Linear → Softmax + CrossEntropy，不用 autograd"""

    def __init__(self, d_in, d_hidden, d_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, d_hidden))   # He 初始化
        self.b1 = np.zeros(d_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / d_hidden), (d_hidden, d_out))
        self.b2 = np.zeros(d_out)

    def forward(self, x, y):
        self.x, self.y = x, y
        self.h = x @ self.W1 + self.b1              # (N, H)
        self.a = np.maximum(self.h, 0)              # ReLU
        self.z = self.a @ self.W2 + self.b2         # (N, C)
        self.p = softmax(self.z)
        N = x.shape[0]
        return -np.log(self.p[np.arange(N), y] + 1e-12).mean()

    def backward(self):
        N = self.x.shape[0]
        dz = self.p.copy()
        dz[np.arange(N), self.y] -= 1               # softmax + CE：dL/dz = p − onehot(y)
        dz /= N                                     # 因为 loss 对 batch 取了平均
        self.dW2 = self.a.T @ dz                    # (H, C)
        self.db2 = dz.sum(axis=0)
        da = dz @ self.W2.T                         # (N, H)
        dh = da * (self.h > 0)                      # ReLU 的导数
        self.dW1 = self.x.T @ dh                    # (D, H)
        self.db1 = dh.sum(axis=0)

    def step(self, lr=0.1):
        for name in ("W1", "b1", "W2", "b2"):
            setattr(self, name, getattr(self, name) - lr * getattr(self, "d" + name))
