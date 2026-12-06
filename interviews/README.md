# 按 JD 准备面试

每个职位一个子目录，打开该目录的 `index.html` 即可浏览；`index.html`（本目录）是所有职位的目录页。

在线地址：https://sijiacui.github.io/Attention/interviews/

| 目录 | 职位 |
|---|---|
| [`tiktok-generative-search/`](tiktok-generative-search/) | TikTok 搜索 · 端到端生成式搜索 Research Scientist（新加坡，2027 校招 PhD）：12 个模块、73 道题、6 道带测试的手撕题 |

## 每页包含什么

- 顶部的 JD 拆解：研究方向、关键挑战、任职要求，每条对应到要准备的模块
- 先读这几篇：面试前最值得读的论文，按优先级排列
- 每个模块：需要掌握的知识（精通 / 掌握 / 了解）、延伸阅读、可能的面试题
- 每道题：参考答案要点和面试追问；手撕题附可运行代码
- 搜索、按高频 / 设计与开放 / 手撕 / 未掌握筛选、展开全部答案、随机抽题、掌握进度（只保存在当前浏览器）

## 文件结构

- `template.html`：职位页面模板，所有职位共用
- `home.html`：目录页模板
- `build.py`：为每个含 `meta.py` 的子目录生成 `index.html`，再生成目录页
- `<职位>/meta.py`：JD 信息、JD 拆解、必读论文、各模块的知识点与题目
- `<职位>/snippets/`：手撕题代码，一题一个文件
- `<职位>/tests/test_all.py`：手撕题的对拍测试

## 新增一个职位

1. 新建子目录，例如 `bytedance-xxx/`，参照 `tiktok-generative-search/meta.py` 写好 `meta.py`（`JD`、`MAP`、`MUST`、`MODS` 四部分）
2. 需要代码的题在 `Q(..., code=dict(file=..., cx=..., check=...))` 里指定 `snippets/` 下的文件名，并在 `tests/` 里写测试
3. 运行构建：

```bash
python build.py                                              # 生成所有职位页面和目录页
cd tiktok-generative-search/tests && python test_all.py ../snippets   # 需要 numpy、torch、scikit-learn
```

推送到 `main` 后约一分钟，GitHub Pages 上的页面会自动更新。
