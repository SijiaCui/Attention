import torch


def beam_search(step_fn, bos_id, eos_id, beam_size=4, max_len=20, length_penalty=1.0):
    """
    step_fn(seqs) -> log_probs：seqs 为 (n, t) 的前缀，返回 (n, V) 下一个 token 的 log 概率
    返回 (得分, 序列)，序列含 BOS
    """
    beams = torch.tensor([[bos_id]])            # 初始只有一条：(1, 1)
    scores = torch.zeros(1)                      # 每条 beam 的累计 log-prob
    finished = []                                # [(归一化分数, 序列)]
    for _ in range(max_len):
        logp = step_fn(beams)                    # (n, V)
        V = logp.size(-1)
        cand = (scores[:, None] + logp).view(-1)            # 所有 n·V 种扩展
        k = min(2 * beam_size, cand.numel())                 # 多取一倍，防止被 EOS 占满
        top_scores, top_idx = cand.topk(k)
        new_beams, new_scores = [], []
        for s, idx in zip(top_scores.tolist(), top_idx.tolist()):
            b, tok = divmod(idx, V)
            seq = beams[b].tolist() + [tok]
            if tok == eos_id:                    # 结束的序列按长度归一化后放进 finished
                finished.append((s / (len(seq) - 1) ** length_penalty, seq))
            else:
                new_beams.append(seq)
                new_scores.append(s)
            if len(new_beams) == beam_size:
                break
        if len(finished) >= beam_size or not new_beams:
            break
        beams, scores = torch.tensor(new_beams), torch.tensor(new_scores)
    else:                                        # 到达 max_len：存活的 beam 也参与比较
        for s, seq in zip(scores.tolist(), beams.tolist()):
            finished.append((s / (len(seq) - 1) ** length_penalty, seq))
    return max(finished, key=lambda x: x[0])
