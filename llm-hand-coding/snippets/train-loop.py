import torch


@torch.no_grad()
def clip_grad_norm(params, max_norm, eps=1e-6):
    """按所有参数梯度拼接后的全局 L2 范数裁剪，返回裁剪前的范数"""
    grads = [p.grad for p in params if p.grad is not None]
    total_norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))
    coef = max_norm / (total_norm + eps)
    if coef < 1:                                    # 只缩小，不放大
        for g in grads:
            g.mul_(coef)
    return total_norm


def train_epoch(model, loader, opt, sched, accum_steps=4, max_norm=1.0):
    """梯度累积：accum_steps 个 micro-batch 才更新一次，等效 batch 放大 accum_steps 倍"""
    model.train()
    opt.zero_grad(set_to_none=True)
    for i, (x, y) in enumerate(loader):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        (loss / accum_steps).backward()             # 先除以步数，累积的梯度才是平均值
        if (i + 1) % accum_steps == 0:
            clip_grad_norm(list(model.parameters()), max_norm)   # 累积完、step 之前裁剪
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
