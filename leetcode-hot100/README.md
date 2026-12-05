# LeetCode 热题 100

力扣「热题 100」全部 100 题加 12 道常见补充题，每题包含可折叠的中英文题意与示例、思路、关键点、复杂度和 Python 题解，打开 `index.html` 即可浏览。

- `snippets/`：按分类存放的 Python 题解，文件内以 `# @@ 题号` 分隔
- `meta.py`：分类、思路、关键点、复杂度、追问
- `statements.py`：自行改写的中英文题意与自拟示例输入
- `examples.py`：运行题解，生成示例输出
- `hl.py`：Python 语法高亮
- `template.html`：页面模板
- `build.py`：读取以上内容生成 `index.html`
- `tests/test_all.py`：官方样例与暴力解随机对拍

```bash
python3 build.py                              # 重新生成 index.html
cd tests && python3 test_all.py ../snippets   # 运行对拍测试
```
