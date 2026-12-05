from collections import Counter


def get_pair_counts(vocab):
    """vocab: {(符号序列): 词频}，统计所有相邻符号对的加权频次"""
    pairs = Counter()
    for word, freq in vocab.items():
        for a, b in zip(word, word[1:]):
            pairs[a, b] += freq
    return pairs


def merge_pair(pair, vocab):
    a, b = pair
    new_vocab = {}
    for word, freq in vocab.items():
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(word[i])
                i += 1
        new_vocab[tuple(out)] = freq
    return new_vocab


def train_bpe(corpus, num_merges):
    words = Counter(corpus.split())                                # 先按空白切词并计数
    vocab = {tuple(w) + ("</w>",): f for w, f in words.items()}    # 拆成字符，词尾加 </w>
    merges = []
    for _ in range(num_merges):
        pairs = get_pair_counts(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)                           # 最高频的相邻对
        vocab = merge_pair(best, vocab)
        merges.append(best)
    return merges


def encode_word(word, merges):
    """按合并的先后顺序（rank 越小越先）贪心合并，而不是重新统计频次"""
    ranks = {pair: i for i, pair in enumerate(merges)}
    symbols = list(word) + ["</w>"]
    while len(symbols) > 1:
        rank, i = min((ranks.get(p, float("inf")), i)
                      for i, p in enumerate(zip(symbols, symbols[1:])))
        if rank == float("inf"):
            break                                                  # 没有可合并的对了
        symbols = symbols[:i] + [symbols[i] + symbols[i + 1]] + symbols[i + 2:]
    return symbols
