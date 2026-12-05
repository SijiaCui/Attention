import importlib.util
import itertools
import math
import pathlib
import sys
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SNIP = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../snippets").resolve()
torch.manual_seed(0)
results = {}


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SNIP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def close(a, b, tol=1e-5):
    assert torch.allclose(a, b, atol=tol, rtol=tol), f"max diff {(a - b).abs().max().item()}"


def test(name):
    def deco(fn):
        try:
            fn(load(name))
            results[name] = "ok"
        except Exception:
            results[name] = "FAIL\n" + traceback.format_exc()
        return fn
    return deco


@test("sdpa")
def _(m):
    q, k, v = torch.randn(2, 4, 6, 8), torch.randn(2, 4, 6, 8), torch.randn(2, 4, 6, 8)
    out, _ = m.scaled_dot_product_attention(q, k, v, is_causal=True)
    close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True))
    mask = torch.rand(2, 1, 6, 6) > 0.3
    mask[..., 0] = True
    out, _ = m.scaled_dot_product_attention(q, k, v, mask=mask)
    close(out, F.scaled_dot_product_attention(q, k, v, attn_mask=mask))
    # L < S（增量解码）：右下对齐等价于显式 mask
    q2 = torch.randn(2, 4, 2, 8)
    out, _ = m.scaled_dot_product_attention(q2, k, v, is_causal=True)
    explicit = torch.ones(2, 6, dtype=torch.bool).tril(4)
    close(out, F.scaled_dot_product_attention(q2, k, v, attn_mask=explicit))


@test("mha")
def _(m):
    D, H = 32, 4
    mine = m.MultiHeadAttention(D, H).eval()
    ref = nn.MultiheadAttention(D, H, batch_first=True).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mine.q_proj.weight, mine.k_proj.weight, mine.v_proj.weight]))
        ref.in_proj_bias.copy_(torch.cat([mine.q_proj.bias, mine.k_proj.bias, mine.v_proj.bias]))
        ref.out_proj.weight.copy_(mine.o_proj.weight)
        ref.out_proj.bias.copy_(mine.o_proj.bias)
    x = torch.randn(3, 7, D)
    pad = torch.zeros(3, 7, dtype=torch.bool)
    pad[1, 5:] = True
    pad[2, 3:] = True
    out = mine(x, mask=(~pad)[:, None, None, :])
    ref_out, _ = ref(x, x, x, key_padding_mask=pad)
    close(out, ref_out)
    # cross attention
    y = torch.randn(3, 4, D)
    close(mine(y, x), ref(y, x, x)[0])


@test("gqa")
def _(m):
    torch.manual_seed(1)
    mod = m.GroupedQueryAttention(64, 8, 2)
    x = torch.randn(2, 10, 64)
    out = mod(x)
    B, L = 2, 10
    q = mod.q_proj(x).view(B, L, 8, 8).transpose(1, 2)
    k = mod.k_proj(x).view(B, L, 2, 8).transpose(1, 2)
    v = mod.v_proj(x).view(B, L, 2, 8).transpose(1, 2)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    close(out, mod.o_proj(ref.transpose(1, 2).reshape(B, L, -1)))
    assert mod.k_proj.weight.shape == (16, 64)


@test("kv-cache")
def _(m):
    attn = m.CausalSelfAttention(32, 4).eval()
    x = torch.randn(2, 9, 32)
    full, _ = attn(x)
    y, cache = attn(x[:, :5])
    outs = [y]
    for t in range(5, 9):
        y, cache = attn(x[:, t:t + 1], cache)
        outs.append(y)
    close(torch.cat(outs, 1), full)
    assert cache[0].shape == (2, 4, 9, 8)


@test("flash-attention")
def _(m):
    q, k, v = torch.randn(150, 32), torch.randn(150, 32), torch.randn(150, 16)
    ref = F.scaled_dot_product_attention(q[None], k[None], v[None])[0]
    close(m.flash_attention(q, k, v, 64, 48), ref)
    refc = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
    close(m.flash_attention(q, k, v, 32, 64, causal=True), refc)
    close(m.flash_attention(q, k, v, 50, 50, causal=True), refc)
    k2, v2 = torch.randn(200, 32), torch.randn(200, 16)
    close(m.flash_attention(q, k2, v2), F.scaled_dot_product_attention(q[None], k2[None], v2[None])[0])


@test("mla")
def _(m):
    mod = m.MLA().eval()
    x = torch.randn(2, 7, 512)
    full, cache_full = mod(x)
    y, cache = mod(x[:, :4])
    outs = [y]
    for t in range(4, 7):
        y, cache = mod(x[:, t:t + 1], cache)
        outs.append(y)
    close(torch.cat(outs, 1), full, 1e-4)
    assert cache[0].shape == (2, 7, 128) and cache[1].shape == (2, 1, 7, 32)
    # 因果性：改变未来 token 不影响前面的输出
    x2 = x.clone()
    x2[:, 5:] = torch.randn(2, 2, 512)
    close(mod(x2)[0][:, :5], full[:, :5], 1e-5)


@test("sinusoidal")
def _(m):
    pe = m.sinusoidal_pe(50, 16)
    for pos in [0, 3, 49]:
        for i in range(16):
            ang = pos / 10000 ** (2 * (i // 2) / 16)
            exp = math.sin(ang) if i % 2 == 0 else math.cos(ang)
            assert abs(pe[pos, i].item() - exp) < 1e-5


@test("rope")
def _(m):
    d, L = 16, 12
    freqs = m.rope_freqs(d, 64)[:L]
    x = torch.randn(2, 3, L, d)
    # 复数写法 = 对相邻两维做 2x2 旋转
    out_c = m.apply_rope_complex(x, freqs)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    c, s = freqs.cos(), freqs.sin()
    manual = torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).flatten(-2)
    close(out_c, manual)
    # 两种写法只差维度排列：交错排列 -> 前后半排列
    perm = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])
    close(m.apply_rope(x[..., perm], freqs), out_c[..., perm])
    # 相对位置：整体平移后点积不变
    q, k = torch.randn(d), torch.randn(d)
    fr = m.rope_freqs(d, 64)
    rot = lambda v, p: m.apply_rope(v[None, None, None], fr[p:p + 1])[0, 0, 0]
    a = rot(q, 7) @ rot(k, 3)
    b = rot(q, 27) @ rot(k, 23)
    assert abs(a - b) < 1e-4, (a, b)


@test("alibi")
def _(m):
    s8 = m.alibi_slopes(8)
    close(s8, torch.tensor([2.0 ** -(i + 1) for i in range(8)]))
    assert m.alibi_slopes(12).shape == (12,)
    b = m.alibi_bias(8, 5)
    assert b.shape == (8, 5, 5) and b[0, 4, 0].item() == -0.5 * 4


@test("layernorm")
def _(m):
    ln, ref = m.LayerNorm(24), nn.LayerNorm(24)
    with torch.no_grad():
        ref.weight.normal_(); ref.bias.normal_()
        ln.gamma.copy_(ref.weight); ln.beta.copy_(ref.bias)
    x = torch.randn(4, 9, 24) * 3 + 1
    close(ln(x), ref(x))


@test("rmsnorm")
def _(m):
    rn, ref = m.RMSNorm(24), nn.RMSNorm(24, eps=1e-6)
    with torch.no_grad():
        ref.weight.normal_(); rn.weight.copy_(ref.weight)
    x = torch.randn(4, 9, 24)
    close(rn(x), ref(x))
    xh = x.half()
    out_h = rn.half()(xh)
    assert out_h.dtype == torch.float16
    close(out_h.float(), ref(x), 2e-3)


@test("batchnorm")
def _(m):
    bn, ref = m.BatchNorm1d(6), nn.BatchNorm1d(6)
    for _ in range(5):
        x = torch.randn(16, 6) * 2 + 0.5
        close(bn(x), ref(x))
    close(bn.running_mean, ref.running_mean)
    close(bn.running_var, ref.running_var)
    bn.eval(); ref.eval()
    x = torch.randn(4, 6)
    close(bn(x), ref(x))


@test("activations")
def _(m):
    x = torch.randn(5, 11) * 30
    close(m.softmax(x), F.softmax(x, -1))
    close(m.log_softmax(x), F.log_softmax(x, -1), 1e-4)
    close(m.sigmoid(x), torch.sigmoid(x))
    xx = torch.tensor([-1000.0, 1000.0])
    assert torch.isfinite(m.sigmoid(xx)).all()
    x = torch.randn(100)
    close(m.gelu(x), F.gelu(x))
    close(m.gelu_tanh(x), F.gelu(x, approximate="tanh"))
    close(m.silu(x), F.silu(x))


@test("ffn-swiglu")
def _(m):
    s = m.SwiGLU(4096)
    assert s.gate.out_features == 11008
    x = torch.randn(2, 3, 64)
    assert m.SwiGLU(64)(x).shape == x.shape
    assert m.FFN(64, 256)(x).shape == x.shape
    sw = m.SwiGLU(64, 128)
    close(sw(x), sw.down(F.silu(sw.gate(x)) * sw.up(x)))


@test("transformer")
def _(m):
    D, H, FF = 32, 4, 64
    enc = m.EncoderLayer(D, H, FF, dropout=0.0).eval()
    ref = nn.TransformerEncoderLayer(D, H, FF, dropout=0.0, batch_first=True).eval()
    with torch.no_grad():
        a = enc.attn
        ref.self_attn.in_proj_weight.copy_(torch.cat([a.w_q.weight, a.w_k.weight, a.w_v.weight]))
        ref.self_attn.in_proj_bias.copy_(torch.cat([a.w_q.bias, a.w_k.bias, a.w_v.bias]))
        ref.self_attn.out_proj.weight.copy_(a.w_o.weight)
        ref.self_attn.out_proj.bias.copy_(a.w_o.bias)
        ref.linear1.load_state_dict(enc.ffn[0].state_dict())
        ref.linear2.load_state_dict(enc.ffn[3].state_dict())
        ref.norm1.load_state_dict(enc.norm1.state_dict())
        ref.norm2.load_state_dict(enc.norm2.state_dict())
    x = torch.randn(2, 6, D)
    pad = torch.zeros(2, 6, dtype=torch.bool)
    pad[1, 4:] = True
    out = enc(x, (~pad)[:, None, None, :])
    with torch.no_grad():
        r = ref(x, src_key_padding_mask=pad)
    close(out[0], r[0], 1e-5)
    close(out[1, :4], r[1, :4], 1e-5)
    # 完整模型：形状 + 解码器因果性
    model = m.Transformer(50, 60, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0).eval()
    src = torch.randint(1, 50, (2, 7)); src[1, 5:] = 0
    tgt = torch.randint(1, 60, (2, 6))
    logits = model(src, tgt)
    assert logits.shape == (2, 6, 60)
    tgt2 = tgt.clone(); tgt2[:, 4:] = torch.randint(1, 60, (2, 2))
    close(model(src, tgt2)[:, :4], logits[:, :4])


@test("llama")
def _(m):
    c = m.Config(vocab_size=100, d_model=64, n_layers=2, n_heads=8, n_kv_heads=2, max_len=32)
    model = m.LLaMA(c).eval()
    idx = torch.randint(0, 100, (2, 10))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 10, 100) and torch.isfinite(loss)
    idx2 = idx.clone(); idx2[:, 7:] = torch.randint(0, 100, (2, 3))
    close(model(idx2)[0][:, :7], logits[:, :7])
    out = model.generate(idx[:, :3], 5, top_k=10)
    assert out.shape == (2, 8)
    # loss 与手动错位一致
    ref = F.cross_entropy(logits[:, :-1].reshape(-1, 100), idx[:, 1:].reshape(-1))
    close(loss, ref)


@test("moe")
def _(m):
    torch.manual_seed(3)
    moe = m.MoE(16, 32, n_experts=4, top_k=2)
    x = torch.randn(2, 5, 16)
    out, aux = moe(x)
    xf = x.reshape(-1, 16)
    probs = moe.router(xf).softmax(-1)
    tp, ti = probs.topk(2, -1)
    tp = tp / tp.sum(-1, keepdim=True)
    ref = torch.stack([sum(tp[n, j] * moe.experts[ti[n, j]](xf[n]) for j in range(2))
                       for n in range(xf.size(0))])
    close(out.reshape(-1, 16), ref)
    f = torch.zeros(4)
    for e in ti.flatten():
        f[e] += 1
    f /= ti.numel()
    close(aux, 4 * (f * probs.mean(0)).sum())


@test("lora")
def _(m):
    base = nn.Linear(20, 30)
    x = torch.randn(4, 20)
    ref = base(x).detach()
    lora = m.LoRALinear(base, r=4, alpha=8)
    close(lora(x), ref)
    trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    assert trainable == 4 * (20 + 30)
    with torch.no_grad():
        lora.lora_B.normal_()
    before = lora(x)
    lora.merge()
    close(lora(x), before, 1e-5)
    lora.unmerge()
    close(lora(x), before, 1e-5)
    close(base.weight @ x.T, (base.weight @ x.T))


@test("dropout")
def _(m):
    d = m.Dropout(0.3)
    x = torch.ones(200000)
    y = d(x)
    assert abs(y.mean().item() - 1) < 0.01
    assert abs((y == 0).float().mean().item() - 0.3) < 0.01
    d.eval()
    assert torch.equal(d(x), x)


@test("cross-entropy")
def _(m):
    logits = torch.randn(12, 7)
    t = torch.randint(0, 7, (12,))
    t[[2, 5]] = -100
    for ls in [0.0, 0.1]:
        for red in ["mean", "sum", "none"]:
            close(m.cross_entropy(logits, t, label_smoothing=ls, reduction=red),
                  F.cross_entropy(logits, t, label_smoothing=ls, reduction=red))


@test("bce-focal")
def _(m):
    x = torch.randn(50) * 20
    y = (torch.rand(50) > 0.5).float()
    close(m.bce_with_logits(x, y), F.binary_cross_entropy_with_logits(x, y))
    # torchvision.ops.sigmoid_focal_loss 的公式
    p = torch.sigmoid(x)
    ce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
    p_t = p * y + (1 - p) * (1 - y)
    ref = ((0.25 * y + 0.75 * (1 - y)) * ce * (1 - p_t) ** 2).mean()
    close(m.focal_loss(x, y), ref)
    lg = torch.randn(10, 5); t = torch.randint(0, 5, (10,))
    close(m.focal_loss_multiclass(lg, t, gamma=0.0), F.cross_entropy(lg, t))


@test("kl")
def _(m):
    p, q = torch.randn(6, 10), torch.randn(6, 10)
    ref = F.kl_div(F.log_softmax(q, -1), F.log_softmax(p, -1), reduction="batchmean", log_target=True)
    close(m.kl_div(p, q), ref)
    # 估计器：从 π 采样，k1、k3 的均值 ≈ 真实 KL(π‖π_ref)
    torch.manual_seed(0)
    pi = torch.softmax(torch.randn(20), 0)
    ref_p = torch.softmax(torch.randn(20), 0)
    true_kl = (pi * (pi.log() - ref_p.log())).sum()
    xs = torch.multinomial(pi, 400000, replacement=True)
    k1, k2, k3 = m.kl_estimators(pi.log()[xs], ref_p.log()[xs])
    assert abs(k1 - true_kl) < 0.02 and abs(k3 - true_kl) < 0.02, (k1, k3, true_kl)
    assert m.distill_loss(p, q, T=2.0) > 0


@test("infonce")
def _(m):
    q, k = torch.randn(8, 16), torch.randn(8, 16)
    qn, kn = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    s = qn @ kn.T / 0.07
    ref = torch.stack([-(s[i, i] - torch.logsumexp(s[i], 0)) for i in range(8)]).mean()
    close(m.info_nce(q, k), ref)
    scale = torch.tensor(math.log(1 / 0.07))
    l1 = m.clip_loss(q, k, scale)
    ref2 = (ref + torch.stack([-(s[i, i] - torch.logsumexp(s[:, i], 0)) for i in range(8)]).mean()) / 2
    close(l1, ref2)


@test("dpo")
def _(m):
    B, T, V = 3, 8, 11
    logits, labels = torch.randn(B, T, V), torch.randint(0, V, (B, T))
    mask = torch.zeros(B, T); mask[:, 4:] = 1; mask[2, 7:] = 0
    lp = m.sequence_logprob(logits, labels, mask)
    logp = logits.log_softmax(-1)
    ref = torch.tensor([sum(logp[b, t - 1, labels[b, t]].item() for t in range(1, T) if mask[b, t])
                        for b in range(B)])
    close(lp, ref)
    x = torch.randn(4)
    loss, *_ = m.dpo_loss(x, x + 1, x, x + 1)
    assert abs(loss.item() - math.log(2)) < 1e-6


@test("ppo")
def _(m):
    T = 6
    r, v = torch.randn(T), torch.randn(T + 1)
    d = torch.zeros(T)
    adv, ret = m.compute_gae(r, v, d, gamma=0.9, lam=0.8)
    deltas = r + 0.9 * v[1:] - v[:-1]
    ref = torch.tensor([sum((0.9 * 0.8) ** l * deltas[t + l].item() for l in range(T - t)) for t in range(T)])
    close(adv, ref)
    close(ret, adv + v[:-1])
    # done 截断
    d2 = torch.zeros(T); d2[2] = 1
    adv2, _ = m.compute_gae(r, v, d2, gamma=0.9, lam=0.8)
    assert abs(adv2[2].item() - (r[2] - v[2]).item()) < 1e-6
    lp = torch.randn(10)
    a = torch.randn(10)
    total, pg, vf, cf = m.ppo_loss(lp, lp, a, torch.zeros(10), torch.zeros(10), torch.zeros(10))
    close(pg, -a.mean()); assert cf.item() == 0


@test("grpo")
def _(m):
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.5, 0.2, 0.9, 0.1])
    adv = m.grpo_advantages(r, 4)
    close(adv.view(2, 4).mean(1), torch.zeros(2))
    N, T = 8, 5
    lp = torch.randn(N, T, requires_grad=True)
    mask = torch.ones(N, T); mask[0, 3:] = 0
    loss = m.grpo_loss(lp, lp.detach(), lp.detach(), adv, mask)
    loss.backward()
    # ratio=1、KL=0 时：梯度 = -adv / 长度 / N
    lens = mask.sum(1, keepdim=True)
    close(lp.grad, -(adv[:, None] * mask) / lens / N)


@test("sampling")
def _(m):
    torch.manual_seed(0)
    logits = torch.randn(4, 50)
    am = logits.argmax(-1)
    assert torch.equal(m.sample_next(logits, temperature=0), am)
    assert torch.equal(m.sample_next(logits, top_k=1), am)
    assert torch.equal(m.sample_next(logits, top_p=1e-6), am)
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    seen = {m.sample_next(probs.log(), top_p=0.8).item() for _ in range(500)}
    assert seen == {0, 1}, seen
    seen = {m.sample_next(probs.log(), top_p=0.81).item() for _ in range(800)}
    assert seen == {0, 1, 2}, seen
    seen = {m.sample_next(probs.log(), top_k=2).item() for _ in range(500)}
    assert seen == {0, 1}
    # 重复惩罚：降低已出现 token 的概率
    lg = torch.tensor([[2.0, 1.0, -1.0]])
    pen = lg.clone()
    pen[0, 0], pen[0, 2] = 2.0 / 1.5, -1.5
    out = torch.stack([m.sample_next(lg, repetition_penalty=1.5, prev_ids=torch.tensor([[0, 2]]))
                       for _ in range(3000)])
    freq0 = (out == 0).float().mean().item()
    assert abs(freq0 - pen.softmax(-1)[0, 0].item()) < 0.03


@test("beam-search")
def _(m):
    torch.manual_seed(5)
    V, BOS, EOS = 3, 99, 0
    init = torch.randn(V).log_softmax(0)
    table = torch.randn(V, V).log_softmax(-1)

    def step_fn(seqs):
        last = seqs[:, -1]
        return torch.stack([init if t == BOS else table[t] for t in last.tolist()])

    def seq_score(seq):
        s, prev = 0.0, BOS
        for t in seq:
            s += (init if prev == BOS else table[prev])[t].item()
            prev = t
        return s

    max_len = 3
    cands = []
    for L in range(1, max_len + 1):
        for seq in itertools.product(range(V), repeat=L):
            if EOS in seq[:-1]:
                continue
            if seq[-1] == EOS or L == max_len:
                cands.append((seq_score(seq), [BOS] + list(seq)))
    best = max(cands, key=lambda x: x[0])
    got = m.beam_search(step_fn, BOS, EOS, beam_size=9, max_len=max_len, length_penalty=0.0)
    assert got[1] == best[1] and abs(got[0] - best[0]) < 1e-5, (got, best)
    score, seq = m.beam_search(step_fn, BOS, EOS, beam_size=2, max_len=6)
    assert seq[0] == BOS


@test("speculative")
def _(m):
    torch.manual_seed(0)
    V, K = 6, 3
    p = torch.softmax(torch.randn(K + 1, V), -1)
    q = torch.softmax(torch.randn(K, V), -1)
    counts = torch.zeros(V)
    n = 60000
    lens = []
    for _ in range(n):
        draft = torch.stack([torch.multinomial(q[i], 1)[0] for i in range(K)])
        out = m.speculative_verify(p, q, draft)
        counts[out[0]] += 1
        lens.append(len(out))
    emp = counts / n
    assert (emp - p[0]).abs().max() < 0.01, (emp, p[0])
    assert 1 <= min(lens) and max(lens) <= K + 1


@test("adamw")
def _(m):
    torch.manual_seed(0)
    w1 = torch.randn(5, 3, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    mine = m.AdamW([w1], lr=0.01, weight_decay=0.1)
    ref = torch.optim.AdamW([w2], lr=0.01, weight_decay=0.1)
    for _ in range(20):
        x = torch.randn(8, 5)
        for w, opt in [(w1, mine), (w2, ref)]:
            opt.zero_grad()
            ((x @ w) ** 2).mean().backward()
            opt.step()
    close(w1, w2, 1e-6)


@test("lr-schedule")
def _(m):
    f = lambda s: m.lr_at(s, 1.0, 10, 110, 0.1)
    assert abs(f(0) - 0.1) < 1e-9 and abs(f(9) - 1.0) < 1e-9
    assert abs(f(10) - 1.0) < 1e-9
    assert abs(f(60) - 0.55) < 1e-9
    assert abs(f(110) - 0.1) < 1e-9
    assert all(f(s) >= f(s + 1) - 1e-12 for s in range(10, 120))


@test("train-loop")
def _(m):
    torch.manual_seed(0)
    a = nn.Linear(10, 4)
    b = nn.Linear(10, 4); b.load_state_dict(a.state_dict())
    x, y = torch.randn(8, 10) * 5, torch.randint(0, 4, (8,))
    F.cross_entropy(a(x), y).backward()
    F.cross_entropy(b(x), y).backward()
    n1 = m.clip_grad_norm(list(a.parameters()), 0.5)
    n2 = torch.nn.utils.clip_grad_norm_(b.parameters(), 0.5)
    close(n1, n2)
    for pa, pb in zip(a.parameters(), b.parameters()):
        close(pa.grad, pb.grad)
    # 梯度累积 = 大 batch
    c = nn.Linear(10, 4); d = nn.Linear(10, 4); d.load_state_dict(c.state_dict())
    F.cross_entropy(c(x), y).backward()
    for i in range(4):
        (F.cross_entropy(d(x[i * 2:(i + 1) * 2]), y[i * 2:(i + 1) * 2]) / 4).backward()
    for pc, pd in zip(c.parameters(), d.parameters()):
        close(pc.grad, pd.grad)
    # train_epoch 能跑通
    model = nn.Linear(10, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    loader = [(x[i * 2:(i + 1) * 2], y[i * 2:(i + 1) * 2]) for i in range(4)]
    w0 = model.weight.detach().clone()
    m.train_epoch(model, loader, opt, sched, accum_steps=2)
    assert not torch.equal(w0, model.weight)


@test("bpe")
def _(m):
    corpus = ("low " * 5 + "lower " * 2 + "newest " * 6 + "widest " * 3).strip()
    merges = m.train_bpe(corpus, 10)
    assert merges[:5] == [("e", "s"), ("es", "t"), ("est", "</w>"), ("l", "o"), ("lo", "w")], merges[:5]
    assert m.encode_word("lowest", merges[:5]) == ["low", "est</w>"]
    assert m.encode_word("xyz", merges) == ["x", "y", "z", "</w>"]


@test("backprop")
def _(m):
    net = m.MLP(6, 10, 4, seed=1)
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(5, 6)), rng.integers(0, 4, 5)
    loss = net.forward(x, y)
    net.backward()
    W1 = torch.tensor(net.W1, requires_grad=True); b1 = torch.tensor(net.b1, requires_grad=True)
    W2 = torch.tensor(net.W2, requires_grad=True); b2 = torch.tensor(net.b2, requires_grad=True)
    xt = torch.tensor(x)
    z = torch.relu(xt @ W1 + b1) @ W2 + b2
    lt = F.cross_entropy(z, torch.tensor(y))
    lt.backward()
    assert abs(lt.item() - loss) < 1e-9
    for g, t in [(net.dW1, W1), (net.db1, b1), (net.dW2, W2), (net.db2, b2)]:
        assert np.allclose(g, t.grad.numpy(), atol=1e-10)
    l0 = loss
    for _ in range(50):
        net.forward(x, y); net.backward(); net.step(0.1)
    assert net.forward(x, y) < l0


@test("auc")
def _(m):
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = rng.integers(5, 40)
        y = rng.integers(0, 2, n)
        if y.sum() in (0, n):
            continue
        s = rng.integers(0, 6, n).astype(float)   # 故意制造并列
        pos, neg = s[y == 1], s[y == 0]
        brute = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg])
        assert abs(m.auc(y, s) - brute) < 1e-12


ok = sum(v == "ok" for v in results.values())
for k, v in results.items():
    print(f"{k:18s} {v}")
print(f"\n{ok}/{len(results)} passed, torch {torch.__version__}")
