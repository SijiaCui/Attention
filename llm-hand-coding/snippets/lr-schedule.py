import math


def lr_at(step, max_lr, warmup_steps, total_steps, min_lr=0.0):
    """step 从 0 开始计数"""
    if step < warmup_steps:                                   # 线性 warmup
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)   # 0 → 1
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# 搭配 PyTorch：LambdaLR 的函数返回的是相对初始 lr 的倍率
# sched = torch.optim.lr_scheduler.LambdaLR(
#     opt, lambda s: lr_at(s, 1.0, warmup_steps, total_steps, min_lr=0.1))
# 每个 optimizer.step() 之后调用 sched.step()
