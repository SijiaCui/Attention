import heapq
import math
from collections import Counter, defaultdict


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        """docs: 分好词的文档列表，例如 [["tiktok", "search"], ...]"""
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.dl = [len(d) for d in docs]
        self.avgdl = sum(self.dl) / self.N
        self.index = defaultdict(list)          # 倒排表：term -> [(doc_id, tf), ...]
        for i, d in enumerate(docs):
            for t, tf in Counter(d).items():
                self.index[t].append((i, tf))
        # Lucene 的 idf：外面加 1 保证非负，出现在一半以上文档里的词不会得负分
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.index.items()}

    def term_score(self, t, doc_id, tf):
        # k1 控制 tf 饱和速度，b 控制文档长度归一化的力度
        norm = self.k1 * (1 - self.b + self.b * self.dl[doc_id] / self.avgdl)
        return self.idf[t] * tf * (self.k1 + 1) / (tf + norm)

    def search(self, query, k=10):
        scores = defaultdict(float)             # 只遍历 query 词的倒排链，不扫全库
        for t in set(query):
            for doc_id, tf in self.index.get(t, ()):
                scores[doc_id] += self.term_score(t, doc_id, tf)
        # 同分时 doc_id 小的在前，保证结果确定
        return heapq.nlargest(k, scores.items(), key=lambda x: (x[1], -x[0]))


if __name__ == "__main__":
    docs = [s.split() for s in [
        "tiktok search ranking model",
        "generative search with semantic ids",
        "dense retrieval two tower model",
        "search search search spam",
    ]]
    bm = BM25(docs)
    print(bm.search(["generative", "search"], k=3))
