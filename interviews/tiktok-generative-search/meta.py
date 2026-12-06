"""TikTok 搜索 · 端到端生成式搜索 Research Scientist（2027 校招 PhD，新加坡）面试准备。

页面由 ../build.py 读取本文件和 snippets/ 生成 index.html。
"""


def arxiv(i):
    return f"https://arxiv.org/abs/{i}"


def K(level, head, text):
    return dict(level=level, head=head, text=text)


def P(title, venue, url, note):
    return dict(title=title, venue=venue, url=url, note=note)


def Q(id, q, freq, kind, a, fu=(), code=None):
    return dict(id=id, q=q, freq=freq, kind=kind, a=list(a), fu=list(fu), code=code)


JD = dict(
    slug="tiktok-generative-search",
    company="TikTok",
    team="Search Team",
    title="端到端生成式搜索 Research Scientist",
    title_en="Research Scientist - End-to-End Generative Search Technology Based on Pre-Trained Foundation Models",
    program="Global Frontier Tech Recruitment Program · 2027 Start (PhD)",
    location="Singapore",
    code="A237848B",
    url="https://careers.tiktok.com/position/7628890438180014341/detail",
    added="2026-12-07",
    lede=("TikTok 搜索团队要用预训练基座模型重做搜索：基座模型和排序结合做个性化，"
          "基于多模态预训练做端到端生成式搜索，再用 LLM Agent 处理模糊和多轮的 query。"
          "下面把 JD 拆成 12 个模块，每个模块列出要掌握的知识、值得读的论文和可能被问到的题。"),
    tags=["生成式检索", "语义 ID", "多模态预训练", "LLM 排序", "搜索 Agent", "千亿级召回"],
)

# JD 原文要点 → 对应模块
MAP = [
    ("研究方向", [
        ("基座模型与排序算法结合，提升个性化排序", ["rank", "llm"]),
        ("基于多模态预训练的端到端生成式搜索模型", ["genret", "mm", "dense"]),
        ("用 LLM Agent 处理模糊 query 和多轮搜索，提升满意度", ["agent", "query"]),
    ]),
    ("关键挑战", [
        ("利用多模态信息做个性化排序", ["rank", "mm"]),
        ("千亿级候选池上的检索与排序", ["dense", "genret", "serve"]),
        ("理解长、复杂、有歧义的 query", ["query", "agent"]),
    ]),
    ("任职要求", [
        ("PhD；ML、DL 与 LLM 基础扎实", ["llm", "arch"]),
        ("C/C++ 或 Python 编码能力强", ["code"]),
        ("问题定义能力、顶会论文、沟通协作", ["design", "behav"]),
    ]),
]

# 面试前最值得先读的几篇（按优先级）
MUST = [
    P("OneSearch：电商端到端生成式搜索", "快手 · 2025", arxiv("2509.03236"),
      "第一个在工业搜索中全量部署的端到端生成式框架，和这个 JD 的方向几乎重合。"),
    P("OneRec：统一召回与排序的生成式推荐", "快手 · 2025", arxiv("2502.18965"),
      "encoder-decoder 生成语义 ID，再用 DPO 做偏好对齐，生成式推荐的代表作。"),
    P("TIGER：用生成式检索做推荐", "Google · NeurIPS 2023", arxiv("2305.05065"),
      "RQ-VAE 语义 ID + 自回归生成，后续工作几乎都沿用这套 ID 方案。"),
    P("Douyin Multimodal Embedding 技术报告", "抖音搜索多模态团队 · 2026", arxiv("2608.02148"),
      "抖音搜索自己的 MLLM embedding，已用于生成式搜索、图搜和 AI 搜索。"),
    P("RankMixer：工业排序模型的 scaling", "字节跳动 · 2025", arxiv("2507.15551"),
      "硬件感知的排序模型设计，MFU 从 4.5% 提到 45%，是字节排序侧的代表工作。"),
    P("Search-R1：用 RL 训练会调用搜索的 LLM", "COLM 2025", arxiv("2503.09516"),
      "搜索 Agent 的 RL 训练范式：交错推理与检索、检索结果 token 不计损失。"),
    P("SearchLLM：让 LLM 对齐搜索用户偏好", "小红书 · 2026", arxiv("2603.10473"),
      "内容平台的 AI 搜索如何设计分层奖励并用 GRPO 训练，可直接借鉴到 TikTok。"),
    P("How Does Generative Retrieval Scale to Millions of Passages?", "EMNLP 2023", arxiv("2305.11841"),
      "生成式检索在大语料上的实证研究，回答「为什么千亿规模很难」的必备论据。"),
]

MODS = [
    # ------------------------------------------------------------------ arch
    dict(
        id="arch", name="搜索系统全链路",
        desc="先把传统搜索讲清楚，才能说明生成式搜索改了什么、为什么要改。JD 开头就点明了传统搜索在海量数据、多模态内容和复杂多轮 query 上的局限。",
        know=[
            K("精通", "级联架构", "query 理解 → 多路召回（倒排、向量、个性化、时效）→ 粗排 → 精排 → 重排。候选量从全库逐级缩到万、千、百、十。代价是各级目标不一致、误差逐级累积：召回漏掉的结果后面救不回来。"),
            K("掌握", "倒排索引与 BM25", "idf、tf 饱和（k1）、文档长度归一（b）。词法匹配精确、可解释、对长尾实体友好，但解决不了同义和语义鸿沟。"),
            K("精通", "相关性、个性化与质量", "搜索有显式意图，相关性是门槛；个性化只能在相关结果里调整顺序；质量、时效、安全再作为约束或融合项。"),
            K("掌握", "Learning to Rank", "pointwise / pairwise / listwise；RankNet → LambdaRank → LambdaMART；lambda = pairwise 梯度 × |ΔNDCG|。"),
            K("精通", "评估指标", "离线：NDCG@k、MRR、Recall@k、MAP、AUC / GAUC、人工相关性评估。在线：有效点击 / 播放、无点击率、重搜率、停留时长、搜索留存（LT）。"),
            K("掌握", "点击偏差与无偏 LTR", "位置偏差、展示偏差、信任偏差；位置偏差模型 + IPS 加权、PAL 位置塔；用交错实验（interleaving）做更灵敏的在线对比。"),
        ],
        papers=[
            P("From RankNet to LambdaRank to LambdaMART: An Overview", "MSR 2010", "https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/", "LTR 经典综述，lambda 梯度的推导在这里。"),
            P("Unbiased Learning-to-Rank with Biased Feedback", "WSDM 2017", arxiv("1608.04468"), "用倾向分（IPS）从有偏点击中学排序。"),
            P("Large Language Models for Information Retrieval: A Survey", "2023", arxiv("2308.07107"), "LLM 在改写、召回、重排、阅读各环节的用法总览。"),
        ],
        qs=[
            Q("arch-pipeline", "介绍一个典型的工业搜索系统全链路：每一级的目标、模型和候选规模分别是什么？", "高频", "原理", [
                "query 理解：纠错、分词、意图与类目、实体识别、term weighting、改写，把原始 query 变成结构化信号。",
                "召回：多路并行（倒排 BM25、双塔向量、个性化、热点时效），目标是覆盖率与召回率，从全库取到万级。",
                "粗排：轻量双塔或小 DNN，万级到千级，关键是与精排排序一致。",
                "精排：大量交叉特征 + 用户行为序列 + 多任务（相关性、点击、播放时长、互动），千级到百级。",
                "重排 / 混排：考虑列表整体（多样性、去重、业务规则、多种内容形态混排）。",
                "痛点：各级目标不一致、误差逐级累积、每级模型容量被延迟卡住、系统复杂难维护。这正是 OneSearch、OneRec 这类端到端方案想解决的问题。",
            ], fu=[
                ("某个相关结果最后没展示出来，怎么定位是哪一级丢的？", "做分级漏斗分析：对一批有标注的相关结果，统计它在召回、粗排、精排各级之后的保留率；再做 oracle 实验，比如把它强行注入下一级，看最终能否排上来。"),
                ("多路召回的结果怎么合并？", "按通路配额、按分数归一化后融合，或用 RRF 之类只依赖排名的方法；去重后交给粗排统一打分。"),
            ]),
            Q("arch-search-vs-rec", "搜索和推荐在建模上的本质区别是什么？生成式范式迁移到搜索有什么额外难点？", "高频", "原理", [
                "搜索有显式 query 约束，相关性是硬门槛；推荐没有 query，主要建模兴趣和探索。",
                "搜索的个性化只能在相关集合里起作用；query 与内容的匹配特征最重要；评估要有人工相关性标注。",
                "生成式迁移的难点：生成模型倾向于输出「语义相近」的结果，而搜索要求精确满足品牌、型号、人名、时间等约束。OneSearch 为此在语义 ID 编码中显式加入关键词信息。",
                "推荐更看重多样性和惊喜，搜索对答非所问的容忍度很低。",
            ]),
            Q("arch-ndcg", "NDCG 怎么计算？为什么搜索更常用 NDCG 而不是 AUC？", "高频", "基础", [
                "DCG@k = Σ (2^rel_i − 1) / log2(i + 1)，i 从 1 开始；IDCG 是理想排序下的 DCG；NDCG = DCG / IDCG。",
                "NDCG 对位置敏感、支持多级相关性，与用户只看头部结果的行为一致；AUC 只看两两序，不区分错序发生在第 1 位还是第 100 位。",
                "注意：IDCG 应该用该 query 的全部标注结果计算，而不是只用召回到的那几条，否则漏召回不会被惩罚。",
                "AUC 在不同 query 之间不可比，排序模型离线常用 GAUC（按 query 或用户分组后加权平均）。",
            ], fu=[
                ("离线 NDCG 涨了，线上指标没涨，可能是什么原因？", "标注集分布和线上流量不一致；只评估了某一级，下游没有跟着变；位置偏差导致标注与真实偏好不一致；多样性、时效等列表级因素变差；或者 NDCG 与业务目标本身不对齐。"),
            ]),
            Q("arch-lambdamart", "讲一下 LambdaMART。为什么 lambda 梯度能优化不可导的 NDCG？", "中频", "原理", [
                "RankNet：对 rel_i > rel_j 的文档对用交叉熵，梯度 λ_ij = −σ / (1 + exp(σ(s_i − s_j)))。",
                "LambdaRank：把 λ_ij 乘上交换 i、j 后 NDCG 的变化量 |ΔNDCG_ij|，头部错序得到更大的梯度。",
                "NDCG 对分数不可导，lambda 直接定义了「梯度」；它等价于一个以 |ΔNDCG| 加权的 pairwise 损失的梯度，经验上能稳定提升 NDCG。",
                "LambdaMART = 用 GBDT（MART）每一轮拟合这些 lambda。手撕模块里有 LambdaRank 梯度的实现。",
            ]),
            Q("arch-bias", "点击日志里有哪些偏差？怎么从有偏点击中学排序？", "中频", "原理", [
                "位置偏差（越靠前越容易被看到）、展示偏差（没曝光就没有标签）、信任偏差、流行度偏差、选择偏差（训练样本只来自上一版模型的曝光）。",
                "位置偏差模型：P(点击) = P(被看到 | 位置) × P(相关)。",
                "IPS：用被看到的概率的倒数给点击加权，倾向分来自随机交换实验或 EM 估计。",
                "PAL / 位置塔：训练时把位置作为单独的一路输入，线上预测时固定为同一个位置。",
                "评估时用交错实验（interleaving）对比两个排序，比 A/B 更灵敏。",
            ]),
            Q("arch-satisfaction", "JD 多次提到「用户满意度」。在搜索里怎么定义和度量满意度？", "中频", "开放", [
                "单次 query：有效点击或有效播放（播放超过阈值）、无点击率、首个点击位置、返回后重搜或改写率。",
                "会话级：会话是否以满意的行为结束、会话长度、改写链长度。",
                "长期：搜索渗透率、搜索留存、用户 LT。",
                "人工：相关性与满意度评估、新旧结果 side-by-side 对比。",
                "可以训练一个满意度预测模型作为代理指标；同时注意「良性放弃」：AI 答案直接满足需求时点击反而会下降，不能只看点击。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ dense
    dict(
        id="dense", name="稠密检索与千亿级 ANN",
        desc="千亿级候选池是 JD 写明的关键挑战。即使走生成式路线，向量召回也是基线、兜底通路和语义 ID 的来源。",
        know=[
            K("精通", "双塔、交叉编码与晚交互", "双塔可离线算好 item 向量再建 ANN，适合召回；交叉编码器精度最高但只能处理百级候选；ColBERT 保留 token 级向量做 MaxSim，精度和成本介于两者之间。"),
            K("精通", "对比学习训练", "InfoNCE、温度 τ、batch 内负例、跨 batch 负例、难负例挖掘（BM25 结果、ANCE 动态刷新索引）、假负例过滤。"),
            K("掌握", "采样偏差修正", "batch 内负例按流行度被采到，热门 item 被过度惩罚；logQ 校正把 logit 减去 log q(item)。"),
            K("掌握", "ANN 索引", "HNSW（分层图，召回高、内存大）、IVF（粗聚类 + nprobe）、PQ / OPQ（分段量化，查表算距离）、ScaNN（各向异性量化）、DiskANN（图放 SSD）。"),
            K("掌握", "千亿规模的工程", "分片 + 压缩 + 多级索引；属性过滤 ANN；新内容分钟级入库；embedding 模型升级时全量重刷与平滑切换。"),
            K("了解", "LLM / MLLM 做 embedding", "decoder 取最后一个 token 或 mean pooling；指令式 embedding；Matryoshka 表示学习让一个向量可以截断成多种维度。"),
        ],
        papers=[
            P("Dense Passage Retrieval (DPR)", "EMNLP 2020", arxiv("2004.04906"), "双塔 + batch 内负例 + BM25 难负例的标准做法。"),
            P("ColBERT", "SIGIR 2020", arxiv("2004.12832"), "晚交互：token 级向量 + MaxSim。"),
            P("Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations", "RecSys 2019", "https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/", "YouTube 双塔召回中的 logQ 校正与流式频率估计。"),
            P("HNSW", "TPAMI", arxiv("1603.09320"), "分层可导航小世界图。"),
            P("ScaNN: Accelerating Large-Scale Inference with Anisotropic Vector Quantization", "ICML 2020", arxiv("1908.10396"), "面向内积检索的量化损失。"),
        ],
        qs=[
            Q("dense-arch", "双塔、交叉编码器和 ColBERT 有什么区别？各自适合放在哪一级？", "高频", "原理", [
                "双塔：query 和 item 分别编码，点积打分；item 向量离线算好建 ANN，适合召回；缺点是两侧没有交互，细粒度匹配弱。",
                "交叉编码器：拼接后过完整的注意力，精度最高，但每个 (query, item) 对都要一次前向，只能用于精排或重排。",
                "ColBERT：每个 token 保留一个向量，打分时每个 query token 取与文档 token 的最大相似度再求和；可以建索引，精度接近交叉编码，但存储是单向量的几十倍。",
                "工业上常见组合：双塔召回 → 交叉编码或 LLM 做相关性精排，再用蒸馏把交叉编码的能力迁移到双塔。",
            ]),
            Q("dense-infonce", "InfoNCE 里温度系数起什么作用？batch 内负例有什么问题？", "高频", "原理", [
                "τ 越小分布越尖锐，梯度集中在最难的几个负例上，区分度强但对假负例敏感、训练不稳；τ 越大越平滑。",
                "batch 内负例几乎免费，batch 越大负例越多；但负例服从数据分布，热门 item 被频繁当作负例、被过度惩罚，需要 logQ 校正。",
                "batch 里同一个 item 可能出现多次，其他位置的它会变成假负例，要按 item id 屏蔽。",
                "随机负例大多太容易，需要再混入难负例。手撕模块里有带 logQ 校正、去重屏蔽和难负例的实现。",
            ], fu=[
                ("为什么 logQ 校正是减去 log q？", "sampled softmax 要无偏地近似全量 softmax，被采样到的每个类的 logit 都要减去它的对数采样概率；不校正时模型学到的大致是 p(item|query) / q(item)，热门 item 的分数被系统性压低。"),
            ]),
            Q("dense-hardneg", "难负例怎么挖？挖得太难会出现什么问题？", "高频", "原理", [
                "来源：BM25 排名靠前但不是正例的结果；当前模型 ANN 检索的结果（ANCE 定期刷新索引）；同话题、同作者的内容；曝光未点击。",
                "问题一：假负例。搜索标注不完整，很多难负例其实是相关的。用交叉编码器打分过滤，或跳过排名最前的几条。",
                "问题二：只用难负例训练不稳，向量空间被扭曲。和随机负例按比例混合，或做课程学习，逐步加大难度。",
            ]),
            Q("dense-ann", "HNSW 和 IVF-PQ 的原理与取舍？如果是千亿条向量，你怎么选？", "高频", "原理", [
                "HNSW：多层图，上层稀疏用于快速导航，底层贪心搜索；召回高、延迟低，但要存原始向量和邻接表，内存大，构建慢，删除麻烦。",
                "IVF：k-means 把库分成很多桶，查询只搜最近的 nprobe 个桶。PQ：把向量切成 m 段，每段用 256 个码字量化成 1 字节，查询时查表求近似距离，内存极小但有精度损失。",
                "千亿规模单机放不下：先分片，每片用 IVF-PQ 或 ScaNN 这类压缩索引做第一阶段，再用全精度向量重打分；或用 DiskANN 把图放在 SSD、内存里只放 PQ 码。",
                "还要考虑属性过滤（语言、地区、安全）、新视频实时入库、多副本扛 QPS。",
            ], fu=[
                ("粗算一下：千亿条 256 维向量要多少存储？", "fp16 每条 512 字节，1e11 条约 51 TB；PQ 压到 64 字节约 6.4 TB，还要加 ID 和索引结构。这个量级决定了必须分片和压缩。"),
            ]),
            Q("dense-offline-online", "召回模型离线 Recall 提升了，线上却没有收益，可能是什么原因？", "中频", "开放", [
                "下游粗排、精排没见过新通路的结果分布，打分偏低（样本选择偏差）。",
                "新增结果和已有通路高度重叠，独占贡献小。",
                "ANN 近似带来的损失抵消了模型提升；离线评估用的是精确检索。",
                "离线评估集来自旧系统的曝光，天然偏向旧模型。",
                "排查：看新通路独占结果的占比、它们在各级的保留率、最终展示占比。",
            ]),
            Q("dense-llm-emb", "用 LLM / MLLM 做 embedding 模型，相比 BERT 类模型有什么好处和代价？", "进阶", "开放", [
                "好处：世界知识更强、能处理长文本和多语言、可以用指令区分任务；MLLM 还能把视频、图片和文字放进同一个空间。抖音搜索的 DME 就是基于 MLLM 骨干训练的。",
                "代价：推理昂贵。item 侧可以离线批量算，query 侧在线计算需要小模型或蒸馏；向量维度大，常配合 Matryoshka 截断；索引全量重刷的成本高。",
                "常见折中：大模型当 teacher 蒸馏出小双塔，或大模型只用于 item 侧（非对称双塔）。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ genret
    dict(
        id="genret", name="生成式检索与语义 ID",
        desc="JD 的研究方向 2：基于多模态预训练的端到端生成式搜索。核心是把「检索」变成「生成 item 的离散 ID」，这是最可能被深挖的模块。",
        know=[
            K("精通", "范式", "模型直接自回归生成 item 的标识，参数本身就是索引。代表工作：DSI（文档 ID）、NCI、TIGER（推荐里的语义 ID）、OneRec 和 OneSearch（工业端到端）。"),
            K("精通", "语义 ID 的构建", "层次 k-means、RQ-VAE、RQ-KMeans。每层 K 个码字、L 层，可表示 K^L 个 ID；相似 item 共享前缀，新 item 可以靠内容直接得到 ID。"),
            K("精通", "冲突与码本坍塌", "多个 item 落到同一个 ID → 追加一位序号或增加层数；大量向量挤在少数码字上 → k-means 初始化、重置死码字、均衡约束。"),
            K("掌握", "约束解码", "用前缀树限制只能生成合法 ID；beam search 得到 top-K；beam 大小同时决定返回数量和延迟。"),
            K("掌握", "训练", "索引任务（item 内容 → ID）+ 检索任务（query → ID）；用合成 query 扩充训练数据；新 item 增量训练与遗忘问题。"),
            K("掌握", "偏好对齐", "OneRec 用奖励模型挑选偏好对做 DPO；OneSearch 用分层的用户行为构建奖励系统。把业务目标注入生成模型的手段。"),
            K("了解", "最新进展", "OneSearch-V2 加入思考增强的 query 理解；GEAR（抖音广告）联合优化 tokenizer、生成器和重排器以解决坍塌与冲突。"),
        ],
        papers=[
            P("Transformer Memory as a Differentiable Search Index (DSI)", "NeurIPS 2022", arxiv("2202.06991"), "生成式检索的起点，比较了多种文档 ID 设计。"),
            P("A Neural Corpus Indexer (NCI)", "NeurIPS 2022", arxiv("2206.02743"), "前缀感知的解码器与 query 生成增强。"),
            P("TIGER: Recommender Systems with Generative Retrieval", "NeurIPS 2023", arxiv("2305.05065"), "RQ-VAE 语义 ID。"),
            P("Autoregressive Image Generation using Residual Quantization (RQ-VAE)", "CVPR 2022", arxiv("2203.01822"), "残差量化本身的出处。"),
            P("OneSearch-V2", "快手 · 2026", arxiv("2603.24422"), "思考增强的 query 理解与推理内化的自蒸馏。"),
            P("Generative End-to-end Ad Retrieval at Douyin (GEAR)", "字节跳动 · 2026", arxiv("2609.39327"), "抖音广告的端到端生成式召回，直面 ID 冲突。"),
            P("From Matching to Generation: A Survey on Generative Information Retrieval", "2024", arxiv("2404.14851"), "生成式 IR 综述。"),
        ],
        qs=[
            Q("gr-what", "什么是生成式检索？和「双塔 + ANN」相比本质区别在哪？", "高频", "原理", [
                "双塔把 query 和 item 映射到同一空间，靠向量相似度检索，索引在模型外。",
                "生成式检索用 seq2seq 或 decoder 自回归生成 item 的离散 ID，索引被「记」在参数里，检索就是一次受约束的 beam search。",
                "表达能力：每生成一位都能和 query 及已生成的前缀深度交互，比一个点积强。",
                "目标统一：直接最大化正确 ID 的似然，和 LLM 的预训练目标一致，能复用基座模型，也有机会把召回和排序合成一个模型。",
                "代价：item 增删需要改 ID 或重训；大语料上效果下降；解码延迟高；可控性和可解释性弱。",
            ]),
            Q("gr-sid", "语义 ID 怎么构建？RQ-VAE 和 RQ-KMeans 有什么区别？", "高频", "原理", [
                "先得到 item embedding（文本、多模态或协同信号）。残差量化：第 1 层把 x 量化为最近的码字 c1，残差 r1 = x − e(c1)；第 2 层量化 r1，依此类推，得到 (c1, …, cL)。",
                "RQ-VAE：encoder + 多层码本 + decoder 联合训练，损失是重建误差 + commitment loss，梯度用 straight-through 估计穿过量化；TIGER 用的是这种。",
                "RQ-KMeans：直接在 embedding 和各层残差上做 k-means，简单稳定、码本利用率高；OneRec 的技术报告就改用了 RQ-KMeans。",
                "语义 ID 的好处：相似 item 共享前缀，模型可以泛化；词表只有 L × K；新 item 靠内容就能得到 ID。",
            ], fu=[
                ("码本大小 K 和层数 L 怎么选？", "K^L 要远大于 item 数以降低冲突；L 越大解码步数越多、延迟越高；K 越大每层 softmax 越大越难学。常见是每层几百到几千、3 到 4 层，再加一位去重位。"),
                ("ID 的前缀层应该编码什么信息？", "搜索里前缀最好对应粗粒度的主题或类目，后面的层区分细节；OneSearch 在编码时显式加入关键词，让 ID 保留精确匹配需要的属性。"),
            ]),
            Q("gr-collision", "语义 ID 的冲突和码本坍塌怎么解决？用什么指标监控？", "高频", "原理", [
                "冲突：同一个 ID 下有多个 item。追加一位序号区分（TIGER 的做法）、增加层数、在冲突桶里用排序模型挑选、或者一个 item 分配多个 ID。",
                "坍塌：大部分向量挤在少数码字上。用 k-means 初始化码本、EMA 更新、把长期未使用的码字重置到数据点上、对码字使用分布加熵正则或均衡约束、对输入做归一化。",
                "监控：码本利用率、每层的熵或困惑度、冲突率、桶大小的分布。",
                "GEAR（抖音广告）把这两个问题作为核心动机，联合优化 tokenizer、生成器和重排器。",
            ]),
            Q("gr-beam", "约束 beam search 怎么保证只生成合法 ID？beam 大小如何影响效果和延迟？", "高频", "原理", [
                "把所有合法 ID 建成前缀树；每一步把当前前缀在树上不存在的子 token 的 logit 置为 −inf，再取 top-k。手撕模块有完整实现，并与穷举做了对拍。",
                "beam 大小 B 就是最多能返回的候选数，必须不小于下游需要的数量。",
                "B 越大召回越高，但每步计算和 KV cache 都随 B 线性增长。",
                "beam search 会在早期剪掉「前缀概率低、但整体很好」的序列，长尾 item 更容易被漏掉。",
                "工程上：前缀树在 GPU 上用压缩数组或哈希表实现；按层和负载动态调整 beam。",
            ], fu=[
                ("生成式检索要返回上千个候选怎么办？", "大 beam 加前缀展开：只生成前一两层，把对应桶里的 item 全部取出再打分；或与向量召回混合，生成式负责高精度的头部结果。"),
            ]),
            Q("gr-scale", "生成式检索扩展到大规模语料时的主要困难是什么？", "高频", "原理", [
                "Pradeep 等人在 880 万段落的 MS MARCO 上发现：用合成 query 表示文档是最关键的技巧；很多结构改进在同等参数量下没有优势；继续扩大语料仍是没解决的问题。",
                "工业场景还有：每天大量新视频，ID 分配、增量训练和灾难性遗忘；长尾 item 被记得不牢；解码延迟与 QPS；对齐时长、转化等业务目标；运营与安全干预难。",
                "所以工业方案大多是混合式：生成式负责一部分召回或排序，传统通路兜底。",
            ]),
            Q("gr-onerec", "OneRec 和 OneSearch 是怎么做端到端的？相比级联系统，收益来自哪里？", "高频", "原理", [
                "OneRec：encoder 编码用户行为序列，decoder（MoE 扩容）按会话生成一组视频的语义 ID；用奖励模型给采样结果打分、构造偏好对做 DPO（迭代偏好对齐）。论文报告在快手主场景观看时长提升 1.6%。",
                "OneSearch：关键词增强的层次量化编码构造语义 ID，保留精确属性；把多视角用户行为序列注入模型；用偏好感知的奖励系统做对齐。报告运营成本下降 75.40%，MFU 从 3.26% 提到 27.32%。",
                "收益来源：消除各级目标不一致和误差累积；一个大模型更容易 scaling；dense 计算让 GPU 利用率高；少了大量模型和服务，维护成本低。",
            ], fu=[
                ("端到端之后，原来精排里的大量交叉特征怎么办？", "把关键特征序列化成 token 放进输入；用原排序模型做 teacher 或奖励模型；或者保留轻量精排，做「生成式召回 + 精排」的混合架构。"),
            ]),
            Q("gr-search-hard", "同样是生成式，搜索比推荐多了哪些难点？", "进阶", "开放", [
                "相关性约束：搜索必须满足 query 里的实体和属性，生成模型容易给出「看起来相近」的结果。",
                "query 文本与 ID 空间要对齐：ID 只基于内容 embedding 时，精确匹配信息会在量化中丢失。",
                "query 极度长尾、样本稀疏；还要处理热点和时效。",
                "可解释与可干预：安全、版权、运营需要能对结果做硬性控制。",
            ]),
            Q("gr-coldstart", "新发布的视频在生成式检索里怎么被搜到？", "进阶", "开放", [
                "语义 ID 由内容 embedding 量化得到，新视频入库就能拿到 ID 并插入前缀树。",
                "但模型从没见过这个 ID 的最后几位，只能靠前缀泛化；因此要做流式或增量训练，用 doc2query 给新内容合成训练样本。",
                "保留向量召回和倒排作为兜底，并给新内容一定的探索流量。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ rank
    dict(
        id="rank", name="基座模型 × 个性化排序",
        desc="JD 的研究方向 1 和关键挑战「利用多模态信息做个性化排序」。要能讲清传统精排模型，也要能说出 LLM 进入排序的几种方式及其代价。",
        know=[
            K("精通", "精排模型", "特征交叉（DCN-V2 等）、用户行为序列（DIN 目标注意力、SIM 两阶段长序列、LONGER 端到端长序列）、多任务（MMoE、PLE）、多目标融合。"),
            K("精通", "LLM 进入排序的四种方式", "① LLM 产出特征或 embedding；② LLM 直接打分（pointwise、pairwise、listwise）；③ LLM 当 teacher 蒸馏到线上小模型；④ 生成式骨干（HSTU、HLLM、OneRec）。"),
            K("掌握", "排序模型的 scaling", "RankMixer（字节）用 token mixing 替代手工交叉模块，提高 MFU；HSTU 验证了推荐的 scaling law；TokenMixer-Large 继续加深。"),
            K("掌握", "搜索中的个性化", "长短期兴趣、搜索历史、观看历史；query、用户、内容三方交互；个性化力度随 query 歧义程度变化。"),
            K("掌握", "多模态信息进排序", "冻结的多模态 embedding 当特征、语义 ID 当可学习特征、多模态 token 直接进排序 Transformer。"),
        ],
        papers=[
            P("Deep Interest Network (DIN)", "KDD 2018", arxiv("1706.06978"), "以候选为 query 对行为序列做注意力。"),
            P("Search-based Interest Model (SIM)", "CIKM 2020", arxiv("2006.05639"), "超长行为序列的两阶段建模。"),
            P("LONGER: Scaling Up Long Sequence Modeling in Industrial Recommenders", "字节跳动 · 2025", arxiv("2505.04421"), "在字节 10 余个场景全量的长序列方案。"),
            P("Actions Speak Louder than Words (HSTU)", "Meta · ICML 2024", arxiv("2402.17152"), "生成式推荐与推荐的 scaling law。"),
            P("HLLM", "字节跳动 · 2024", arxiv("2409.12740"), "item LLM 提取内容表示，user LLM 建模序列。"),
            P("Is ChatGPT Good at Search? (RankGPT)", "EMNLP 2023", arxiv("2304.09542"), "listwise 重排与滑动窗口。"),
            P("Best Practices for Distilling LLMs into BERT for Web Search Ranking", "2024", arxiv("2411.04539"), "LLM 排序能力蒸馏到线上 BERT 的完整流程。"),
        ],
        qs=[
            Q("rank-llm-ways", "LLM 可以怎样用到排序里？各种方式的工业可行性如何？", "高频", "原理", [
                "特征注入：LLM / MLLM 产出 item 内容理解、query 理解的 embedding 或标签，作为排序特征。item 侧可离线计算，最容易落地。",
                "直接打分：LLM 对 (query, item) 打相关性分或做 listwise 排序。效果好但延迟和成本高，只适合小流量、高价值 query，或离线标注。",
                "蒸馏：LLM 给海量样本打软标签、甚至生成推理链，训练 BERT 或小模型上线。目前最主流。",
                "生成式骨干：用 Transformer 骨干直接建模用户序列并生成或打分（HSTU、HLLM、OneRec），需要重建系统，但 scaling 潜力最大。",
            ]),
            Q("rank-pw-lw", "LLM 重排的 pointwise、pairwise、listwise 有什么区别？RankGPT 怎么处理长列表？", "高频", "原理", [
                "pointwise：每个文档单独打分（如生成 yes 的概率），可并行、可校准，但没有文档之间的比较。",
                "pairwise（如 PRP）：两两比较，效果好，但调用次数是 O(n²)，用排序算法也要 O(n log n)。",
                "listwise：一次输入多个文档，输出排列；能比较，但受上下文长度限制，对输入顺序敏感。",
                "RankGPT 用滑动窗口：窗口大小 w、步长 s，从列表尾部往头部滑，类似冒泡把相关文档一步步推到前面；一轮就能得到不错的 top-k。",
            ], fu=[
                ("listwise 的位置偏差怎么缓解？", "打乱输入顺序多次排序后投票或取平均名次；检查交换顺序后结论是否一致；对输出做校准。"),
            ]),
            Q("rank-seq", "DIN 和 SIM 分别解决什么问题？现在长序列建模的趋势是什么？", "高频", "原理", [
                "DIN：用候选 item 对用户历史行为做注意力，用户兴趣表示随候选变化；权重不做 softmax 归一化，保留兴趣强度。",
                "SIM：序列长到上万时，先按类目做硬检索或用 embedding 做软检索选出相关的 top-k 行为（GSU），再做精细注意力（ESU）。",
                "趋势：端到端建模万级甚至十万级序列（字节的 LONGER 及后续的 1 万、10 万长度工作），配合 KV 缓存和低秩缓存；用语义 ID 代替 item ID 共享统计强度。",
                "搜索里可以用 query 本身（而不只是候选 item）作为检索兴趣的 key。",
            ]),
            Q("rank-mtl", "MMoE 和 PLE 的原理是什么？什么是多任务的「跷跷板」现象？", "高频", "原理", [
                "MMoE：一组共享专家，每个任务有自己的门控网络，对专家输出加权。",
                "PLE：在共享专家之外再给每个任务独享专家，并分多层逐步抽取，缓解任务间的负迁移。",
                "跷跷板：一个任务的指标涨了，另一个跌了。除了结构，还可以用梯度冲突处理（PCGrad）、损失加权（不确定性加权、GradNorm）。",
            ]),
            Q("rank-scale", "推荐和排序模型为什么以前很难 scaling？RankMixer 怎么做的？", "中频", "原理", [
                "参数主要是稀疏 embedding；手工设计的交叉模块是 CPU 时代的产物，GPU 利用率低（MFU 只有个位数）；线上延迟和成本卡得很死。",
                "RankMixer：把特征分组成 token，用多头 token mixing 代替自注意力做跨 token 交互，每个 token 用独立的 FFN，并用稀疏 MoE 扩容。",
                "结果：MFU 从 4.5% 提到 45%，线上排序模型参数扩大 70 倍而服务成本不变。",
            ]),
            Q("rank-rel-vs-p13n", "搜索里个性化和相关性冲突时怎么处理？", "中频", "开放", [
                "相关性是门槛：单独的相关性模型打分，作为硬过滤或分档约束；个性化只在相关集合里重排。",
                "个性化力度随 query 类型变化：导航型、精确 query（具体人名、片名）几乎不需要个性化；宽泛 query（「好看的电影」）个性化空间大。",
                "可以用 query 的歧义程度（意图分布的熵、历史点击的分散程度）控制个性化权重。",
                "评估时分开看相关性 badcase 率和个性化带来的收益。",
            ]),
            Q("rank-mm", "怎么把多模态内容信息更好地用进个性化排序？", "进阶", "开放", [
                "现状：冻结的多模态 embedding 当特征，与排序目标没对齐，信息利用不足。",
                "对齐：用用户行为做对比学习微调多模态 embedding，或与排序模型联合训练。",
                "离散化：把多模态 embedding 量化成语义 ID，作为可学习的 ID 特征，也能缓解冷启动。",
                "序列化：用户行为序列里的每个 item 用多模态表示（HLLM 的 item LLM + user LLM 思路）。",
                "延迟：item 侧一律离线计算并缓存。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ mm
    dict(
        id="mm", name="多模态预训练与表征",
        desc="TikTok 的内容是视频。研究方向 2 写明「基于多模态预训练」，关键挑战也要求在排序中利用多模态信息。",
        know=[
            K("精通", "对比式预训练", "CLIP 的双向 InfoNCE；SigLIP 改成逐对的 sigmoid 损失，不需要整行归一化，对 batch 大小更友好。"),
            K("精通", "MLLM 结构", "视觉编码器（ViT）+ 连接器（MLP 或 Q-Former）+ LLM；先训练连接器做对齐，再做指令微调；Qwen2.5-VL 等支持动态分辨率和视频时间编码。"),
            K("掌握", "视频表示", "帧采样、视觉 token 压缩、ASR / OCR / 标题 / 评论等多源文本、音频；离线批量计算。"),
            K("掌握", "MLLM embedding", "VLM2Vec、GME、DME（抖音搜索多模态团队）：取最后一个 token 的隐状态，对比学习微调；两阶段训练兼顾规模与细粒度。"),
            K("了解", "常见问题", "模态鸿沟（modality gap）、细粒度对齐（区域、时间）、幻觉、视觉文档检索（ColPali）。"),
        ],
        papers=[
            P("CLIP", "ICML 2021", arxiv("2103.00020"), "图文对比预训练。"),
            P("SigLIP", "ICCV 2023", arxiv("2303.15343"), "sigmoid 损失的图文预训练。"),
            P("BLIP-2", "ICML 2023", arxiv("2301.12597"), "Q-Former 连接冻结的视觉编码器与 LLM。"),
            P("Qwen2.5-VL Technical Report", "2025", arxiv("2502.13923"), "动态分辨率、视频理解。"),
            P("VLM2Vec", "ICLR 2025", arxiv("2410.05160"), "把 VLM 训练成通用多模态 embedding。"),
            P("GME: Universal Multimodal Retrieval by MLLMs", "CVPR 2025", arxiv("2412.16855"), "任意模态组合的统一检索。"),
            P("SAIL-Embedding", "抖音 · 2025", arxiv("2510.12709"), "抖音推荐侧的全模态 embedding 基座。"),
        ],
        qs=[
            Q("mm-clip", "CLIP 的训练目标是什么？SigLIP 改了什么，为什么？", "高频", "原理", [
                "CLIP：一个 batch 里 N 对图文，算 N×N 相似度矩阵，图到文、文到图两个方向各做一次交叉熵，温度可学习。",
                "SigLIP：每个图文对独立做二分类，配对的标签为 1，其余为 0，再加一个可学习偏置。",
                "好处：不需要对整行做 softmax 归一化，省去全局归一化的通信，内存更省；小 batch 下效果更好，大 batch 也能扩展。",
            ]),
            Q("mm-mllm", "主流 MLLM 的结构和训练流程是怎样的？", "高频", "原理", [
                "ViT 把图像切成 patch 得到视觉 token；连接器把它们映射到 LLM 的词向量空间：LLaVA 用 MLP，BLIP-2 的 Q-Former 用一组可学习 query 把视觉信息压成固定数量的 token。",
                "阶段 1：冻结 ViT 和 LLM，只训练连接器做图文对齐。",
                "阶段 2：指令微调，解冻 LLM 或用 LoRA。之后可能再做偏好对齐。",
                "视频：抽帧后逐帧编码，加时间位置信息，并压缩 token 数。",
            ]),
            Q("mm-video", "在视频搜索里，怎么表示一个视频？", "高频", "原理", [
                "信号：标题、描述、话题标签、ASR 文本、OCR 文字、封面与关键帧、音频、作者信息、评论，以及历史上点过它的搜索 query（query 也是一种文档表示）。",
                "建模：均匀或按镜头抽帧 → 视觉 token 压缩（池化、Q-Former、token 合并）→ 和文本一起送入 MLLM → 取 embedding。",
                "离线批量计算，热门内容可以周期性更新。",
                "用途：向量召回直接用 embedding；生成式检索把它量化成语义 ID；排序把它当特征或 token。",
            ], fu=[
                ("视频帧很多，视觉 token 怎么控制？", "降低帧率、每帧做池化、只保留关键帧、在时间维上合并相似 token；在检索任务上评估压缩比和效果的权衡。"),
            ]),
            Q("mm-mllm-emb", "MLLM 怎么训练成 embedding 模型？为什么比 CLIP 好？", "高频", "原理", [
                "输入前加任务指令，取最后一个 token 的隐状态作为 embedding（因果注意力下只有它看过全部输入），用对比学习（batch 内负例 + 难负例）微调，常配合 LoRA。",
                "相比 CLIP：能处理任意模态组合（如文字 + 图片的混合 query）、能跟随指令、文本理解和世界知识强得多，适合长而复杂的搜索 query。",
                "抖音搜索的 DME 采用两阶段：先大规模对比预训练建立统一空间，再提升细粒度区分；论文报告在抖音搜索的线上实验中 LT 提升 0.1%，并已用于生成式搜索、图搜和 AI 搜索。",
            ]),
            Q("mm-gap", "什么是模态鸿沟（modality gap）？对检索有什么影响？", "中频", "原理", [
                "对比学习后，图像 embedding 和文本 embedding 分布在超球面上两个分开的区域，跨模态相似度整体偏低。",
                "当同一个索引里混有不同模态的内容时，分数不可直接比较，会系统性地偏向某一模态。",
                "缓解：调节温度、共享投影层、同时使用模态内和跨模态负例、分模态校准分数。",
            ]),
            Q("mm-design", "如果让你为 TikTok 搜索设计一个多模态预训练，数据和目标怎么设计？", "进阶", "设计", [
                "数据：海量 query → 视频的点击和有效播放对（噪声大，用相关性模型过滤）；视频自带文本（标题、ASR、OCR）；少量人工标注的高质量相关性数据；覆盖多语言和多地区。",
                "目标：query-视频对比学习为主；视频-文本对比；生成式目标（生成标题或 query）以增强细粒度理解。",
                "难负例：同话题、同作者、同一 query 下未点击的视频。",
                "和生成式检索衔接：用这套 embedding 构建语义 ID，并在预训练中加入 query → 语义 ID 的任务。",
                "评估：离线召回与相关性、下游排序指标、线上 A/B。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ query
    dict(
        id="query", name="复杂 Query 理解",
        desc="JD 的关键挑战 3：理解长、复杂、有歧义的 query。这是 LLM 相比传统模型优势最明显、也最容易先落地的环节。",
        know=[
            K("掌握", "传统 query 处理", "纠错、分词、实体识别、term weighting、意图与类目分类、改写与扩展、时效性识别。"),
            K("精通", "LLM 改写与扩展", "query2doc（生成伪文档后拼接）、HyDE（生成假设答案再做向量检索）、多路改写后用 RRF 融合；警惕语义漂移和幻觉。"),
            K("掌握", "长 query 与复杂 query", "自然语言问句、多约束 query（「适合新手、30 分钟以内的家常菜」）→ 结构化解析、拆成子 query。"),
            K("精通", "歧义 query", "多义（「苹果」）、宽泛、不完整；处理手段：结果多样化覆盖多个意图、用个性化消歧、主动澄清。"),
            K("掌握", "多轮上下文", "指代和省略的消解，把会话历史改写成自包含的 query；判断话题是否切换。"),
            K("了解", "统一与推理", "QP-OneModel（小红书）用一个生成式 LLM 统一多个 query 处理子任务；OneSearch-V2 用显式思考增强 query 理解。"),
        ],
        papers=[
            P("Query2doc", "EMNLP 2023", arxiv("2303.07678"), "用 LLM 生成伪文档做 query 扩展。"),
            P("HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels", "ACL 2023", arxiv("2212.10496"), "先生成假设文档再检索。"),
            P("Asking Clarifying Questions in Open-Domain Information-Seeking Conversations", "SIGIR 2019", arxiv("1907.06554"), "澄清问题的任务定义与数据集 Qulac。"),
            P("QP-OneModel", "小红书 · 2026", arxiv("2602.09901"), "统一的生成式 query 理解模型。"),
        ],
        qs=[
            Q("q-rewrite", "用 LLM 做 query 改写有哪些方式？有什么风险？怎么上线？", "高频", "原理", [
                "方式：同义改写；扩展（query2doc 生成伪文档拼接到 query）；HyDE 生成假设答案后做向量检索；生成多个改写分别检索再用 RRF 融合；抽取结构化的实体和约束。",
                "风险：语义漂移（尤其是 LLM 不认识的新词、长尾实体）、幻觉、在线延迟、知识过时。",
                "上线：原 query 与改写 query 并行召回再融合；用相关性模型过滤改写结果；头部和腰部 query 离线预计算改写并缓存；在线用蒸馏的小模型。",
                "对齐：用点击和满意度反馈构造偏好数据，DPO 或 RL 训练改写模型，让它为「检索效果」而不是「文本相似」优化。",
            ]),
            Q("q-ambiguous", "歧义 query 怎么处理？什么时候应该反问用户？", "高频", "原理", [
                "先识别歧义：意图分类结果的熵、召回结果的聚类数、历史点击的分散程度。",
                "策略一：结果多样化，让前几位覆盖主要意图。策略二：结合用户历史做个性化消歧。",
                "策略三：主动澄清。适合歧义度高、结果页无法同时满足多种意图、或在对话式和 AI 搜索中只能给一个答案的情况。",
                "澄清有交互成本，要估计期望收益：澄清后满意的概率提升是否值得多一轮交互。Aliannejadi 等人指出对话式系统只能返回极少结果，所以澄清更重要。",
            ]),
            Q("q-multiturn", "多轮搜索中的 query 怎么理解？", "中频", "原理", [
                "上下文改写：把「那他的新歌呢」改写成「周杰伦 新歌」。用 seq2seq 或 LLM 改写，训练数据来自会话日志中用户自己的改写。",
                "也可以不改写文本，直接把会话历史编码进检索模型。",
                "要判断话题是否切换，避免把无关历史带进来。",
                "评估改写看检索效果，而不是看改写文本和人工改写的字面相似度。",
            ]),
            Q("q-still-useful", "有了生成式搜索，意图分类和 term weighting 这些传统模块还有用吗？", "中频", "开放", [
                "有用：作为生成模型的输入或约束（哪些词必须命中、哪些是实体）；作为路由（导航型、信息型、需要 AI 回答）；作为安全过滤和可解释信号；用于 badcase 分析。",
                "可以把它们统一进一个生成式 query 理解模型（QP-OneModel 的思路），减少维护多个模型的成本。",
            ]),
            Q("q-longtail", "LLM 在长尾、新词和热点 query 上理解出错，怎么办？", "进阶", "开放", [
                "先检索再理解：用传统检索拿到相关内容和实体信息，作为 LLM 理解 query 的上下文（RAG）。",
                "实时知识注入：热点词表、实体库定期更新。",
                "不确定性估计：低置信时回退到词法匹配和原始 query。",
                "持续学习：从点击反馈中发现理解错误，结合人工标注和主动学习迭代。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ agent
    dict(
        id="agent", name="LLM Agent 与多轮搜索",
        desc="JD 的研究方向 3 和预期价值：一个由 LLM Agent 驱动的新搜索架构。要能讲清 Agent 怎么训、怎么评、怎么控成本。",
        know=[
            K("精通", "Agent 基础", "ReAct（思考、行动、观察循环）、工具调用、规划与反思、记忆。"),
            K("精通", "RAG", "检索质量、上下文组织、引用与归因、幻觉控制；Self-RAG 让模型自己决定是否检索。"),
            K("精通", "用 RL 训练搜索 Agent", "Search-R1：推理与检索交错、检索结果 token 不计损失、结果奖励、PPO / GRPO。同类工作还有 R1-Searcher、DeepResearcher。"),
            K("掌握", "AI 搜索的奖励设计", "SearchLLM：底线约束（事实性、格式）+ 行为目标（意图匹配、丰富度、简洁），门控聚合后用 GRPO 训练；线上看有效消费率和重搜率。"),
            K("掌握", "多轮会话", "状态跟踪、何时澄清 / 检索 / 回答、个性化记忆。"),
            K("掌握", "评估与成本", "任务成功率、答案正确性（LLM-as-judge 要与人工校准）、检索调用次数、延迟和每次请求的成本。"),
        ],
        papers=[
            P("ReAct", "ICLR 2023", arxiv("2210.03629"), "推理与行动交替。"),
            P("Retrieval-Augmented Generation", "NeurIPS 2020", arxiv("2005.11401"), "RAG 的出处。"),
            P("Self-RAG", "ICLR 2024", arxiv("2310.11511"), "用反思 token 自适应检索与自评。"),
            P("R1-Searcher", "2025", arxiv("2503.05592"), "两阶段基于结果的 RL 激励检索能力。"),
            P("DeepSeek-R1", "2025", arxiv("2501.12948"), "纯 RL 激发推理能力，Search-R1 的出发点。"),
        ],
        qs=[
            Q("ag-searchr1", "讲一下 Search-R1 的训练方法。为什么要把检索结果的 token 从损失里屏蔽掉？", "高频", "原理", [
                "rollout 时模型交替生成推理和 <search> query，环境执行检索，把结果插回上下文，直到模型输出 <answer>。",
                "用 PPO 或 GRPO 训练，奖励只看最终答案是否正确（结果奖励）。",
                "检索返回的文本不是策略生成的，如果计入损失，模型会被训练去「生成」检索内容，梯度也不对应自己的决策，训练不稳定；所以只对模型自己生成的 token 计算损失。",
            ], fu=[
                ("只用结果奖励会有什么问题？", "检索次数过多或过少、奖励稀疏导致探索困难、奖励被钻空子；可以加格式奖励、检索次数惩罚，或引入过程奖励。"),
            ]),
            Q("ag-design", "如何设计一个能处理模糊、多轮查询的 LLM 搜索 Agent？", "高频", "设计", [
                "意图理解与澄清决策：检测歧义，决定直接搜、先澄清，还是拆成子任务。",
                "规划：把复杂需求拆成子 query，安排调用顺序。",
                "工具：站内搜索（视频、图文、商品）、过滤与排序、知识库、外部搜索。",
                "整合：对多次检索结果去重重排，生成答案并附上来源视频。",
                "记忆：会话状态与用户偏好。",
                "训练：先 SFT（强模型合成轨迹 + 人工修正），再 RL（满意度奖励模型 + 规则约束）。",
                "成本：轻量路由模型判断，简单 query 走传统链路，复杂 query 才进 Agent。",
                "评估：离线 LLM judge + 人工评测 + 线上 A/B（重搜率、满意度、时长）。",
            ]),
            Q("ag-reward", "搜索场景下 RL 的奖励怎么设计？怎样防止 reward hacking？", "高频", "原理", [
                "来源：用户行为（点击、有效播放、重搜、跳出），噪声大且有偏；人工偏好训练的奖励模型；与人工校准过的 LLM judge；规则（格式、引用正确、长度）。",
                "SearchLLM 的做法：把奖励分为底线层（幻觉、事实依据、格式）和行为层（意图匹配、证据利用、丰富与简洁），底线分作为门控乘到行为分上，防止模型用安全换效用。线上有效消费率提升 1.03%，重搜率下降 2.81%。",
                "防 hacking：多个奖励互相约束、KL 正则、长度惩罚、定期人工抽检奖励模型打高分的样本、对奖励模型做对抗测试。",
            ]),
            Q("ag-rag-conflict", "RAG 检索到的内容质量差或相互矛盾时怎么办？", "中频", "原理", [
                "检索后先做重排和过滤：相关性、权威性、时效性。",
                "让模型判断证据是否足够（Self-RAG 的反思 token），不够就再检索或拒答。",
                "有冲突时呈现多方观点并标注来源，而不是挑一个。",
                "训练时在上下文里混入噪声文档和冲突文档，提高鲁棒性；生成后校验引用是否真的支持结论。",
            ]),
            Q("ag-latency", "Agent 多步调用的延迟和成本怎么控制？", "中频", "原理", [
                "路由：只对复杂 query 启用 Agent。",
                "并行：互相独立的工具调用同时发出。",
                "分工：小模型做规划和路由，大模型只负责最终生成。",
                "缓存：热门 query 的子检索结果、前缀 KV 缓存。",
                "推理加速：投机解码、量化、continuous batching。",
                "体验：流式输出，先出结果再补充说明；在 RL 中惩罚多余的检索步数。",
            ]),
            Q("ag-future", "「LLM Agent 驱动的搜索架构」和传统搜索架构是什么关系？会完全替代吗？", "进阶", "开放", [
                "短期是分层与增强：传统链路高效处理绝大多数导航型和简单 query，Agent 处理复杂和长尾意图，并把传统搜索当工具调用。",
                "长期可能把 query 理解、召回、排序统一进一个生成式模型（OneSearch 的方向），Agent 直接生成语义 ID。",
                "约束：每次请求多次 LLM 调用的成本、延迟、可控性与安全、评估难度。",
                "研究机会：自适应计算（按难度分配推理预算）、Agent 与生成式检索的统一、用用户反馈做在线 RL。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ llm
    dict(
        id="llm", name="大模型基础与后训练",
        desc="任职要求写明「扎实的 ML、DL 和 LLM 基础」。这一模块的手写代码题在同仓库的大模型手撕题页面里都有，这里只列问法和要点。",
        know=[
            K("精通", "Transformer", "缩放点积注意力、多头、RoPE、Pre-LN 与 RMSNorm、SwiGLU、KV cache、GQA / MLA。"),
            K("精通", "后训练", "SFT → 偏好对齐（RLHF-PPO、DPO、GRPO）；LoRA。"),
            K("掌握", "MoE", "稀疏激活、top-k 路由、负载均衡；OneRec 的 decoder 用 MoE 扩容。"),
            K("掌握", "推理", "采样策略、beam search、投机解码、量化、前缀缓存。"),
        ],
        papers=[
            P("Attention Is All You Need", "NeurIPS 2017", arxiv("1706.03762"), "Transformer 原文。"),
            P("Direct Preference Optimization (DPO)", "NeurIPS 2023", arxiv("2305.18290"), "不需要奖励模型的偏好对齐。"),
            P("DeepSeekMath（提出 GRPO）", "2024", arxiv("2402.03300"), "组内相对优势，去掉 critic。"),
            P("LoRA", "ICLR 2022", arxiv("2106.09685"), "低秩适配。"),
        ],
        related=[
            ("缩放点积注意力", "../../llm-hand-coding/#sdpa"), ("多头注意力", "../../llm-hand-coding/#mha"),
            ("KV Cache", "../../llm-hand-coding/#kv-cache"), ("RoPE", "../../llm-hand-coding/#rope"),
            ("LoRA", "../../llm-hand-coding/#lora"), ("MoE", "../../llm-hand-coding/#moe"),
            ("DPO", "../../llm-hand-coding/#dpo"), ("PPO", "../../llm-hand-coding/#ppo"), ("GRPO", "../../llm-hand-coding/#grpo"),
        ],
        qs=[
            Q("llm-attn", "推导 self-attention，为什么要除以 √d？带 mask 时要注意什么？", "高频", "原理", [
                "Attention(Q, K, V) = softmax(QKᵀ / √d) V。",
                "假设 q、k 的分量独立、均值 0、方差 1，点积的方差是 d；不缩放时 softmax 进入饱和区，梯度接近 0。除以 √d 让方差回到 1。",
                "mask 要在 softmax 之前用 −inf（或 dtype 最小值）填充；fp16 下用 −1e9 会溢出。",
                "整行被 mask 会得到 NaN，需要特殊处理。手写代码见大模型手撕题的缩放点积注意力。",
            ]),
            Q("llm-ppo-dpo-grpo", "PPO、DPO、GRPO 有什么区别？在搜索和推荐里分别怎么用？", "高频", "原理", [
                "PPO：需要奖励模型和价值模型（critic），优化带 clip 的目标并加 KL 惩罚；效果稳定，但显存和工程负担重。",
                "DPO：把 RLHF 的目标改写成偏好对上的分类损失，不需要奖励模型和在线采样；简单，但受限于离线偏好数据的分布。",
                "GRPO：去掉 critic，同一个 prompt 采样一组回答，用组内奖励标准化作为优势；省显存，适合可验证的奖励。",
                "应用：OneRec 用奖励模型构造偏好对做 DPO；SearchLLM 用 GRPO 训练 AI 搜索答案；Search-R1 用 PPO 和 GRPO 训练检索 Agent。",
            ]),
            Q("llm-lora", "LoRA 的原理是什么？为什么有效？", "高频", "原理", [
                "把权重更新写成 W + BA，B 初始化为 0，秩 r 远小于维度；冻结原权重，只训练 A 和 B，参数量是 r(d + k)。",
                "有效的原因：微调时的权重更新本身是低秩的（任务的内在维度低）。",
                "推理时可以把 BA 合并回 W，没有额外延迟；多个任务可以共享底座、切换 LoRA。",
            ]),
            Q("llm-moe", "MoE 怎么路由？负载不均衡怎么处理？", "中频", "原理", [
                "门控网络给每个 token 选 top-k 个专家，输出按门控权重加权求和。",
                "负载均衡：辅助损失（如 Switch Transformer 的 N·Σ f_i·P_i）、容量因子与超出时丢弃 token、DeepSeek-V3 的无辅助损失方案（给每个专家加可调的偏置）。",
                "专家并行时 all-to-all 通信是主要开销。",
            ]),
            Q("llm-kv", "KV cache 占多少显存？GQA 和 MLA 怎么省？生成式检索里有什么特别之处？", "中频", "原理", [
                "显存 = 2 × 层数 × KV 头数 × 每头维度 × 序列长度 × batch × 每元素字节数。",
                "GQA 让多个 query 头共享一组 KV；MLA 把 KV 压缩成低维潜向量，再按需还原。",
                "生成式检索里语义 ID 只有 3 到 4 位，生成很短，主要开销在编码上下文（query + 用户序列）；beam 之间共享这段前缀的 KV，只需存一份。",
            ]),
            Q("llm-arch-choice", "生成式推荐和搜索用 encoder-decoder 还是 decoder-only？各有什么取舍？", "中频", "开放", [
                "encoder-decoder（TIGER 用 T5、OneRec 早期版本）：上下文用双向编码，decoder 只生成很短的 ID，计算集中在编码一次。",
                "decoder-only：与 LLM 预训练一致，可以直接复用基座权重和推理生态，scaling 和前缀缓存都更成熟。",
                "选择取决于是否要复用通用 LLM 的知识，以及上下文长度和延迟预算。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ serve
    dict(
        id="serve", name="效率与工程落地",
        desc="千亿候选、百毫秒延迟、全球流量：研究方案能不能上线，面试官一定会问。任职要求里的 C/C++ 也多半落在这里。",
        know=[
            K("掌握", "延迟预算", "搜索端到端通常在百毫秒级，各阶段分配预算，关注 P99 而不是平均。"),
            K("掌握", "LLM 推理优化", "KV cache、continuous batching、PagedAttention、投机解码、INT8 / FP8 量化、前缀缓存。"),
            K("精通", "蒸馏", "离线用大模型标注或打软分，训练线上小模型；pointwise、pairwise、listwise 蒸馏；推理链蒸馏。"),
            K("掌握", "缓存", "搜索 query 分布极度偏斜，头部 query 的改写和结果可以缓存；item 侧 embedding 全部预计算。"),
            K("掌握", "大规模训练", "数据并行、张量并行、专家并行；超大稀疏 embedding 表；流式训练与样本时效。"),
            K("了解", "MFU", "为什么统一的 dense Transformer 能把 GPU 利用率从个位数提到几十个百分点。"),
        ],
        papers=[
            P("Efficient Memory Management for LLM Serving with PagedAttention (vLLM)", "SOSP 2023", arxiv("2309.06180"), "KV cache 分页管理。"),
            P("Fast Inference from Transformers via Speculative Decoding", "ICML 2023", arxiv("2211.17192"), "投机解码。"),
            P("From Reasoning LLMs to BERT: A Two-Stage Distillation Framework for Search Relevance", "美团 · WWW 2026", arxiv("2510.11056"), "把推理大模型的相关性判断蒸馏到 BERT。"),
        ],
        related=[("投机采样", "../../llm-hand-coding/#speculative"), ("Beam Search", "../../llm-hand-coding/#beam-search")],
        qs=[
            Q("sv-deploy", "在线搜索要求百毫秒级延迟，怎么部署一个生成式检索模型？", "高频", "设计", [
                "模型小型化：蒸馏、减层、量化；语义 ID 只有 3 到 4 位，解码步数少。",
                "并行化：beam 当作 batch 并行计算，beam 之间共享上下文的 KV；前缀树约束放在 GPU 上做。",
                "缓存：头部 query 的生成结果直接缓存。",
                "服务：请求合批；与传统召回并行执行，设超时兜底；根据负载动态调整 beam。",
            ]),
            Q("sv-mfu", "为什么生成式或大模型架构能显著提高 MFU？", "高频", "原理", [
                "传统级联里是大量小模型、稀疏 embedding 查表、特征处理和跨服务通信，GPU 计算密度很低。",
                "统一的 dense Transformer 以大矩阵乘为主，算术强度高，GPU 能被喂饱。",
                "例子：OneSearch 的 MFU 从 3.26% 提到 27.32%；RankMixer 从 4.5% 提到 45%。",
            ]),
            Q("sv-distill", "怎么把 LLM 的能力蒸馏到线上小模型？要注意什么？", "中频", "原理", [
                "离线用 LLM 对海量 (query, item) 打相关性分或生成推理链，作为软标签训练小模型；损失可以是 pointwise（MSE、KL）、pairwise（margin）或 listwise。",
                "也可以蒸馏中间表示，或者像美团的两阶段框架那样蒸馏推理能力。",
                "注意：LLM 标注本身有偏差，要和人工标注混合并校准；学生模型容量有限，优先蒸馏线上最关键的样本分布。",
            ]),
            Q("sv-update", "千亿级候选、每天新增海量视频，索引和模型怎么更新？", "中频", "设计", [
                "索引分层：全量索引按天重建，增量索引实时写入，新视频分钟级可搜。",
                "embedding 模型升级要全量重刷：双写双索引，灰度后切换。",
                "生成式：新视频用内容生成语义 ID 后立即插入前缀树，模型做增量训练。",
                "过期内容定期淘汰；质量和安全过滤在入库时完成。",
            ]),
            Q("sv-beam-gpu", "为什么 beam search 在 GPU 上难以跑满？怎么优化？", "进阶", "原理", [
                "每一步都有 top-k、动态 mask 和按 beam 重排 KV cache 的不规则访存，kernel 小而多，launch 开销占比大。",
                "优化：把 logit mask 和 top-k 融合成一个 kernel；用 CUDA Graph 减少 launch；KV cache 用指针或页表重映射而不是拷贝；前缀树用压缩数组（CSR）存在显存里。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ design
    dict(
        id="design", name="系统设计与研究开放题",
        desc="Research Scientist 面试一定会有一道「如果让你做……」。JD 的加分项第一条就是问题定义和分析能力。",
        know=[
            K("精通", "答题框架", "先澄清目标和约束 → 定义指标 → 数据 → 基线 → 分阶段方案 → 离线与线上评估 → 风险和迭代计划。"),
            K("掌握", "说清取舍", "每个设计选择都给出替代方案和放弃它的理由：效果、延迟、成本、可维护性。"),
            K("掌握", "落地路径", "研究方案要能分步上线：先作为一路召回或一个特征，再逐步替代旧模块，每一步都有可衡量的收益。"),
        ],
        papers=[
            P("A Survey of Generative Search and Recommendation in the Era of LLMs", "2024", arxiv("2404.16924"), "生成式搜索与推荐的统一视角。"),
        ],
        qs=[
            Q("ds-e2e", "请设计 TikTok 的端到端生成式搜索系统。", "高频", "设计", [
                "目标与约束：相关性、满意度、播放时长、成本；千亿候选、百毫秒延迟、多语言、新内容实时可搜。",
                "item 表示：多模态 embedding → 残差量化成语义 ID，编码时加入关键词和实体信息以保证精确匹配。",
                "模型输入：query + 用户上下文（行为序列也用语义 ID 表示）+ 会话历史；decoder 生成语义 ID。",
                "训练：预训练（query-视频点击对、内容 → ID 的索引任务、合成 query）→ SFT → 偏好对齐（奖励融合相关性、播放质量、满意度，DPO 或 GRPO）。",
                "推理：约束 beam search + 轻量重排；保留传统召回作为兜底。",
                "上线路径：先作为一路召回 → 替代粗排 → 端到端。",
                "评估：离线 Recall、NDCG + 人工相关性 + 线上 A/B（重搜率、有效播放、LT）。",
                "风险：相关性 badcase、冷启动、可控性、成本。",
            ]),
            Q("ds-first-month", "如果只给你一个月在现有级联系统中引入 LLM，你优先做什么？", "高频", "开放", [
                "按「收益确定性 / 风险」排序。",
                "第一：LLM 离线标注相关性，蒸馏到精排的相关性模型。风险低，收益可量化。",
                "第二：头部和腰部 query 的 LLM 改写离线预计算并缓存，作为一路新召回。",
                "第三：用 MLLM embedding 升级向量召回。",
                "生成式召回放在后面做实验，先在小流量验证。",
                "每一步都说明怎么衡量：离线指标、人工评估、线上 A/B 的核心指标。",
            ]),
            Q("ds-gr-vs-dense", "什么情况下生成式检索不如稠密检索？你会怎么验证？", "中频", "开放", [
                "语料极大且频繁更新、精确匹配需求强、长尾 item 多、计算预算紧时，生成式往往不占优。",
                "验证：在相同计算量下对比；按 query 频次、item 新旧程度分桶分析；画出语料规模与效果的曲线；分析失败样本的类型。",
            ]),
            Q("ds-eval-ai", "如何评估生成式或 AI 搜索给出的答案质量？", "中频", "开放", [
                "维度：相关性、事实性与有据性（引用是否真的支持结论）、完整性、简洁、安全。",
                "人工评测：详细指南、多人标注并计算一致性（如 Kappa）。",
                "LLM-as-judge：与人工结果校准，控制位置偏差和长度偏差。",
                "线上：有效消费率、重搜率、点赞点踩、会话成功率。SearchLLM 的指标设计可以参考。",
            ]),
            Q("ds-scaling", "你认为搜索存在 scaling law 吗？怎么验证？", "进阶", "开放", [
                "推荐侧已有证据：HSTU、RankMixer、LONGER 都报告了随参数或序列长度增长的稳定收益。",
                "验证方法：固定数据，逐步增加模型参数或计算量，观察离线损失与 NDCG 是否与计算量呈幂律关系；再在数据维度上重复。",
                "注意：搜索 query 稀疏，数据可能先成为瓶颈；要区分 dense 参数和稀疏 embedding 参数；线上推理成本会限制可用规模。",
            ]),
            Q("ds-cascade", "级联架构各级目标不一致，除了端到端还有什么解法？", "进阶", "开放", [
                "全链路蒸馏：用精排当 teacher 训练粗排和召回，对齐排序。",
                "全链路样本：把各级被淘汰的样本也用于训练，缓解样本选择偏差。",
                "共享表示：各级共用底层 embedding。",
                "可微的 top-k 和排序，联合训练多级。",
                "把整条链路看成策略，用 RL 优化最终指标。",
            ]),
        ],
    ),
    # ------------------------------------------------------------------ code
    dict(
        id="code", name="手撕代码",
        desc="任职要求：编码能力强，熟练 C/C++ 或 Python。下面 6 道是和这个岗位直接相关的手写题，每段代码都经过测试；通用的 LeetCode 和大模型手撕题见下方链接。",
        know=[
            K("精通", "搜索专属手写题", "排序指标、BM25 与倒排、语义 ID 量化、前缀树约束解码、带 logQ 校正的对比损失、LambdaRank。"),
            K("掌握", "常考 LeetCode", "前缀树、Top-K（堆与快速选择）、合并 K 个有序链表（多路召回归并）、LRU 缓存、数据流中位数。"),
            K("掌握", "大模型手撕", "InfoNCE、Beam Search、AUC、多头注意力、KV Cache、DPO、GRPO。"),
        ],
        papers=[],
        related=[
            ("实现前缀树 · LC 208", "../../leetcode-hot100/#p208"), ("第 K 大元素 · LC 215", "../../leetcode-hot100/#p215"),
            ("前 K 个高频元素 · LC 347", "../../leetcode-hot100/#p347"), ("合并 K 个升序链表 · LC 23", "../../leetcode-hot100/#p23"),
            ("LRU 缓存 · LC 146", "../../leetcode-hot100/#p146"), ("数据流的中位数 · LC 295", "../../leetcode-hot100/#p295"),
            ("InfoNCE", "../../llm-hand-coding/#infonce"), ("Beam Search", "../../llm-hand-coding/#beam-search"),
            ("AUC", "../../llm-hand-coding/#auc"), ("采样策略", "../../llm-hand-coding/#sampling"),
        ],
        qs=[
            Q("code-ndcg", "手写 NDCG@k、MRR、Recall@k 和 AP。", "高频", "手撕", [
                "折损用 log2(位置 + 1)，位置从 1 开始；代码里下标从 0 开始，所以是 log2(i + 2)。",
                "IDCG 用该 query 的全部标注排序计算，不是只用召回到的列表。",
                "增益有两种写法：2^rel − 1（强调高相关）和 rel 本身（sklearn 的默认）；面试时先说明用哪种。",
                "IDCG 为 0 时返回 0，不要除零。",
            ], fu=[("GAUC 怎么算？", "按 query 或用户分组，组内计算 AUC，再按组的样本数或曝光数加权平均；只有一个类别的组跳过。")],
               code=dict(file="ndcg.py", cx="O(n log n)，排序 IDCG", check="与 sklearn 的 ndcg_score、average_precision_score 对拍 300 组随机数据")),
            Q("code-bm25", "手写带倒排索引的 BM25 检索。", "高频", "手撕", [
                "倒排表存 (doc_id, tf)，查询时只遍历 query 词的倒排链，不扫全库。",
                "k1 控制词频饱和，b 控制文档长度归一化；b = 0 时不做长度归一。",
                "idf 用 Lucene 的 log(1 + (N − df + 0.5) / (df + 0.5))，保证非负。",
                "这里对 query 词去重，忽略了 query 内的词频；需要时可以乘上 query 词频项。",
            ], fu=[("倒排链很长时怎么加速 top-k？", "WAND、BlockMax-WAND：利用每个词的分数上界跳过不可能进入 top-k 的文档；或者按影响力排序倒排链后提前终止。")],
               code=dict(file="bm25.py", cx="查询 O(Σ 倒排链长度 + m log k)", check="与按公式逐篇暴力计算的得分和排序完全一致（30 组随机语料）")),
            Q("code-rq", "实现 RQ-KMeans，把 item embedding 编成多层语义 ID，并处理 ID 冲突。", "高频", "手撕", [
                "每一层对上一层的残差做 k-means，下一层只量化没解释掉的部分；重建误差应逐层下降。",
                "k-means++ 初始化，空簇（死码字）挪到离自己中心最远的点，缓解码本坍塌。",
                "冲突：同一组前缀下的 item 追加一位序号，保证唯一且前缀不变。",
                "示例用了 (n, k, d) 的广播，内存是 O(nkd)；真实规模用 faiss 或分块计算。",
            ], fu=[("怎么判断码本坍塌了？", "看每层码字的使用分布：利用率（被用到的码字比例）、熵或困惑度、最大桶的大小。")],
               code=dict(file="rq-kmeans.py", cx="每层每轮 O(n·k·d)", check="层次化合成数据上第 1、2 层完全还原真实簇（ARI = 1）；单层目标函数不差于 sklearn KMeans")),
            Q("code-trie", "实现基于前缀树的约束 beam search，只生成合法的语义 ID。", "高频", "手撕", [
                "每一步把不在前缀树上的 token 置为 −inf，再在 (beam × 词表) 上整体取 top-k。",
                "合法分支数可能少于 beam，要取 min，避免选出 −inf 的路径。",
                "分数是各步对数概率之和；这里没有在合法 token 上重新归一化，保留的是模型原始的序列概率。",
                "生产实现里前缀树要放在 GPU 上并批量处理，不能逐 beam 用 Python 循环。",
            ], fu=[("为什么不在合法 token 上重新做 softmax？", "两种都可以。不重新归一化时，分数是模型给这条序列的真实概率，不同前缀之间可比；重新归一化会让「只有一个合法子节点」的分支得到概率 1，抬高稀疏分支的分数。")],
               code=dict(file="trie-beam.py", cx="每步 O(B·V)", check="beam 不小于合法 ID 数时与穷举结果完全一致；小 beam 时结果全部合法、不重复、分数等于真实序列概率")),
            Q("code-logq", "实现双塔召回的 batch 内 softmax 损失：带温度、logQ 校正、重复 item 屏蔽和难负例。", "高频", "手撕", [
                "先 L2 归一化再除以温度，logits 是 (B, B)，对角线是正例。",
                "logQ 校正：每一列减去该 item 被采到的对数概率，正例列也要减。",
                "同一个 item 在 batch 里出现多次时，非对角位置要置为 −inf，否则成了假负例。",
                "难负例不是按 q 采样来的，不做 logQ 校正，直接拼在 logits 后面。",
            ], fu=[("采样概率 q 在流式训练中怎么估计？", "Yi 等人的做法：对每个 item 记录上一次出现的步数，用指数滑动平均估计两次出现的间隔 δ，q ≈ 1 / δ；用哈希数组存储，不需要固定词表。")],
               code=dict(file="inbatch-logq.py", cx="O(B²·D)", check="与逐行写出的参考实现在 float64 下误差 < 1e-10；采样概率相同时校正不改变损失")),
            Q("code-lambda", "实现单个 query 的 LambdaRank 梯度。", "中频", "手撕", [
                "只对 rel_i > rel_j 的文档对计算；λ_ij 等于 RankNet 梯度乘以交换后的 |ΔNDCG|。",
                "|ΔNDCG_ij| = |(g_i − g_j)(1/log2(r_i + 1) − 1/log2(r_j + 1))| / IDCG，r 是当前排名。",
                "所有 lambda 之和为 0；IDCG 为 0 时直接返回全 0。",
                "用 sigmoid(−σ·diff) 代替 1 / (1 + exp(σ·diff))，避免 exp 溢出。",
            ], fu=[("LambdaMART 里怎么用这些 lambda？", "每一轮把 lambda 当作负梯度，让新的回归树去拟合它，叶子值用牛顿步（除以二阶导数之和）计算。")],
               code=dict(file="lambdarank.py", cx="O(n²)", check="与按 |ΔNDCG| 加权的 RankNet 损失的 autograd 梯度一致；梯度下降后 NDCG 达到 1")),
        ],
    ),
    # ------------------------------------------------------------------ behav
    dict(
        id="behav", name="研究经历与综合面",
        desc="JD 加分项：顶会论文或扎实的研究经历、问题定义能力、沟通协作和对技术的热情。研究经历深挖往往占一整轮。",
        know=[
            K("精通", "自我介绍", "准备 1 分钟和 3 分钟两个版本：研究主线 → 代表工作 → 与 JD 三个方向的联系。"),
            K("精通", "每个项目准备五件事", "动机（为什么值得做）、方法（关键设计与替代方案）、结果（数字与对比基线）、局限、下一步。"),
            K("掌握", "论文的三个弱点", "提前想好审稿人最可能质疑的三个点和你的回答。"),
            K("掌握", "反问清单", "团队当前生成式搜索的落地阶段；离线和线上评估体系；算力与数据规模；研究与上线的比例；新加坡团队与其他地区的分工；入职后前 3 个月的典型项目。"),
            K("掌握", "流程信息", "JD 要求在简历中写明毕业时间和可入职日期，入职需在 2027 年底之前。"),
        ],
        papers=[],
        qs=[
            Q("bh-research", "介绍你最有代表性的研究。它和这个岗位有什么关系？", "高频", "行为", [
                "用「问题 → 为什么难 → 关键想法 → 结果 → 局限」五步讲，控制在 3 分钟内。",
                "主动把研究和 JD 的三个方向之一连起来：用到了哪个模块的知识、能迁移什么。",
                "准备好被打断深挖任意一个细节：数据规模、基线选择、消融实验、失败的尝试。",
            ]),
            Q("bh-limit", "你论文里最大的局限是什么？如果重做会怎么改？", "高频", "行为", [
                "坦诚说出真实的局限（数据规模、假设、评估），不要说「没有局限」。",
                "说明局限对结论的影响有多大，以及你已经做过哪些缓解。",
                "给出具体的改进方案，最好与工业场景结合（更大规模、在线评估）。",
            ]),
            Q("bh-define", "举一个你从模糊问题中定义出研究问题的例子。", "中频", "行为", [
                "描述最初的模糊需求或现象。",
                "你如何拆解：收集了什么数据、做了什么分析、排除了哪些假设。",
                "最终定义出的问题和衡量标准，以及它为什么可解、值得解。",
            ]),
            Q("bh-team", "讲一次与合作者意见不一致的经历，最后怎么解决的？", "中频", "行为", [
                "用 STAR：情境、任务、你的行动、结果。",
                "重点讲你如何用数据或小实验推动共识，而不是谁说服了谁。",
                "结尾说明你从中学到的协作方式。",
            ]),
            Q("bh-paper", "最近读过的哪篇搜索、推荐或 LLM 论文让你印象最深？为什么？", "中频", "开放", [
                "选一篇与 JD 相关的（如 OneSearch、OneRec、Search-R1、DME），讲清它解决的问题和关键想法。",
                "给出你自己的评价：哪里做得好、哪里存疑、如果用在 TikTok 搜索会遇到什么问题。",
            ]),
            Q("bh-why", "为什么想加入 TikTok 搜索？对工作地点和入职时间有什么考虑？", "中频", "行为", [
                "结合团队方向：端到端生成式搜索、多模态、Agent，是研究兴趣和工业规模的结合点。",
                "说明对新加坡的意愿和可入职时间（与简历一致）。",
                "表达对长期方向的兴趣，而不只是当前这一个项目。",
            ]),
        ],
    ),
]
