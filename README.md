# Attention

Self-Attention 的从零实现，外加面试准备网页：大模型 / NLP 算法岗的手撕题、LeetCode 热题 100，以及按职位 JD 整理的面试题汇总。

| 目录 / 文件 | 内容 |
|---|---|
| [`attention.py`](attention.py) | 单头 Self-Attention 的 NumPy 实现，以及单头、多头 Self-Attention 的 PyTorch 实现（都支持因果掩码），附运行演示 |
| [`llm-hand-coding/`](llm-hand-coding/) | 大模型手撕题网页：35 道题，PyTorch 实现 |
| [`leetcode-hot100/`](leetcode-hot100/) | LeetCode 热题 100 网页：100 道题加 12 道补充题，Python 题解 |
| [`interviews/`](interviews/) | 按 JD 准备面试：每个职位一页，列出要深入学习的知识、论文和可能的面试题 |

## 在线访问

所有网页通过 GitHub Pages 发布，手机、平板、电脑联网即可打开：

- 入口：https://sijiacui.github.io/Attention/
- 大模型手撕题：https://sijiacui.github.io/Attention/llm-hand-coding/
- LeetCode 热题 100：https://sijiacui.github.io/Attention/leetcode-hot100/
- 按 JD 准备面试：https://sijiacui.github.io/Attention/interviews/
  - TikTok 搜索 · 端到端生成式搜索 Research Scientist：https://sijiacui.github.io/Attention/interviews/tiktok-generative-search/

Pages 从 `main` 分支的根目录发布，推送到 `main` 后约一分钟自动更新。

## attention.py

```bash
pip install numpy torch
python attention.py
```

运行后会依次打印 NumPy 单头注意力（含因果掩码版本）、PyTorch 单头注意力和 4 头因果注意力的输入输出形状、注意力权重和参数量。

## 大模型手撕题（llm-hand-coding）

LLM / NLP 算法岗面试常见的 35 道手写代码题，分为 9 类：

- 注意力：缩放点积注意力、MHA、GQA / MQA、KV Cache、FlashAttention、MLA
- 位置编码：正弦编码、RoPE、ALiBi
- 归一化：LayerNorm、RMSNorm、BatchNorm
- 模块与完整模型：激活函数、SwiGLU、Dropout、LoRA、MoE、Transformer、LLaMA
- 损失函数：交叉熵、BCE / Focal、KL 散度、InfoNCE
- 对齐：DPO、PPO + GAE、GRPO
- 解码：采样策略、Beam Search、投机采样
- 优化与训练：AdamW、学习率调度、梯度裁剪与累积
- 其他：BPE、NumPy 手推反向传播、AUC

每道题包含考点与易错点、复杂度、可直接运行的 PyTorch 代码和面试追问。所有实现都和 PyTorch 官方算子或暴力解做过数值对拍。

## LeetCode 热题 100（leetcode-hot100）

力扣「热题 100」全部 100 题，按官方题单的 17 个分类排列，另加 12 道面经中常见的补充题，例如手写快排 / 归并 / 堆排、反转链表 II。每道题包含：

- 可折叠的中英文题意和示例：题意是自行改写的简述，示例输出由题解实际运行得出，原题全文见每题的「力扣原题」链接
- 思路、关键点与易错点、复杂度
- 按力扣提交格式书写的 Python 题解

所有题解都用官方样例，加上数百组随机数据与暴力解对拍过。

## 按 JD 准备面试（interviews）

每个职位一个子目录，目录页 `interviews/index.html` 列出所有职位。每页把 JD 拆成若干知识模块，模块里有：

- 需要掌握的知识点，按「精通 / 掌握 / 了解」分级
- 延伸阅读：论文链接到 arXiv 或官方页面
- 可能的面试题：参考答案要点、面试追问，部分题附经过测试的代码

目前收录：

- [TikTok 搜索 · 端到端生成式搜索 Research Scientist](interviews/tiktok-generative-search/)（新加坡，2027 校招 PhD）：12 个模块、73 道题，覆盖生成式检索与语义 ID、稠密检索与千亿级 ANN、多模态预训练、LLM 排序、复杂 query 理解、搜索 Agent，另有 6 道搜索方向的手撕题

新增职位的方法见 [`interviews/README.md`](interviews/README.md)。

## 查看网页

除了上面的在线地址，各目录下的 `index.html` 都是生成好的单文件页面，下载后用浏览器直接打开也可以离线使用。

所有页面都支持搜索、筛选、随机抽题和掌握进度标记；两套刷题页面另有练习模式（先遮住代码）。进度只保存在当前浏览器里。

## 重新生成与测试

两套刷题目录的结构相同：题解代码放在 `snippets/`，文字内容放在 `meta.py`（LeetCode 另有 `statements.py` 存放题意），页面模板为 `template.html`，`build.py` 把它们合成 `index.html`。

```bash
# 大模型手撕题：测试需要 numpy 和 torch
cd llm-hand-coding
python build.py
cd tests && python test_all.py ../snippets

# LeetCode 热题 100：只依赖 Python 标准库
cd leetcode-hot100
python build.py
cd tests && python test_all.py ../snippets

# 按 JD 准备面试：生成所有职位页面和目录页；手撕题测试需要 numpy、torch 和 scikit-learn
cd interviews
python build.py
cd tiktok-generative-search/tests && python test_all.py ../snippets
```

在 Python 3.13、PyTorch 2.15 下，测试全部通过：大模型手撕题 35 / 35，LeetCode 112 / 112，TikTok JD 手撕题 6 / 6。
