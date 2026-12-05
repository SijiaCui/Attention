# 大模型手撕题

LLM / NLP 算法岗面试常见的 35 道手写代码题（Attention、Transformer、归一化、Loss、对齐、解码、优化器等），打开 `index.html` 即可浏览。

- `snippets/`：每道题的 PyTorch 实现，一题一个文件
- `meta.py`：分类、考点、复杂度、追问等文字
- `template.html`：页面模板
- `build.py`：读取以上内容生成 `index.html`
- `tests/test_all.py`：与 PyTorch 官方实现或暴力解对拍

```bash
python3 build.py                              # 重新生成 index.html
cd tests && python3 test_all.py ../snippets   # 运行对拍测试（需要 torch、numpy）
```
