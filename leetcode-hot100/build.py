import html
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
from hl import highlight  # noqa: E402
from meta import CATS, PROBLEMS  # noqa: E402
from statements import STMT  # noqa: E402
from examples import run_examples  # noqa: E402

esc = html.escape
SHORT = {"window": "滑动窗口", "greedy": "贪心", "dp2": "多维 DP", "extra": "补充", "bsearch": "二分查找"}
DIFF = {"简单": ("e", 1), "中等": ("m", 2), "困难": ("h", 3)}

codes = {}
for f in sorted((ROOT / "snippets").glob("*.py")):
    parts = re.split(r"^# @@ (\d+)\n", f.read_text(encoding="utf8"), flags=re.M)
    for i in range(1, len(parts), 2):
        codes[int(parts[i])] = parts[i + 1].strip() + "\n"


def io_block(label_in, label_out, inp, out):
    lead = f"<b>{label_in}</b>\n" if "\n" in inp else f"<b>{label_in}</b>"
    return f'<pre class="io">{lead}{esc(inp)}\n<b>{label_out}</b>{esc(out)}</pre>'


def prob_html(n, code):
    st = STMT[n]
    exs = run_examples(n, code)
    zh = "".join(f'<div class="ex"><div class="exh">示例 {i}</div>{io_block("输入：", "输出：", e["in_zh"], e["out_zh"])}</div>'
                 for i, e in enumerate(exs, 1))
    en = "".join(f'<div class="ex"><div class="exh">Example {i}</div>{io_block("Input: ", "Output: ", e["in_en"], e["out_en"])}</div>'
                 for i, e in enumerate(exs, 1))
    return (f'<details class="prob"><summary><span class="pz">题目描述</span><span class="pe">Problem</span></summary>'
            f'<div class="pbody"><div class="lang" role="group" aria-label="题目语言">'
            f'<button type="button" data-l="zh" aria-pressed="true">中文</button>'
            f'<button type="button" data-l="en" aria-pressed="false">English</button></div>'
            f'<div class="pz"><p class="pt">{esc(st["zh"])}</p>{zh}</div>'
            f'<div class="pe" lang="en"><p class="pt">{esc(st["en"])}</p>{en}</div></div></details>')


def card(p):
    code = codes[p["n"]]
    st = STMT[p["n"]]
    n_lines = code.count("\n")
    cls, _ = DIFF[p["diff"]]
    keys = "".join(f"<li>{esc(k)}</li>" for k in p["keys"])
    qa = ""
    if p["qa"]:
        qa = f'<div class="qa">' + "".join(
            f"<details><summary>{esc(q)}</summary><p>{esc(a)}</p></details>" for q, a in p["qa"]) + "</div>"
    url = f"https://leetcode.cn/problems/{p['slug']}/"
    return f"""
<article class="card" id="p{p['n']}" data-cat="{p['cat']}" data-diff="{p['diff']}">
<header class="ch"><h3><span class="no">{p['n']}.</span>{esc(p['title'])}<span class="en" lang="en">{esc(st['en_title'])}</span></h3>
<div class="cm"><span class="df {cls}">{p['diff']}</span><a class="lc" href="{url}" target="_blank" rel="noopener">力扣原题 ↗</a><button class="mk" type="button" aria-pressed="false">标记掌握</button></div></header>
{prob_html(p['n'], code)}
<p class="lede">{esc(p['idea'])}</p>
<ul class="keys">{keys}</ul>
<p class="facts"><b>复杂度</b>{esc(p['cx'])}</p>
<div class="cb"><div class="cbar"><span class="fn">{p['n']}.py</span><span>{n_lines} 行</span><button class="tg" type="button">遮住</button><button class="cp" type="button">复制</button></div>
<pre><code>{highlight(code)}</code></pre>
<div class="cover">先自己写一遍，再 <button class="see" type="button">看答案</button></div></div>
{qa}
</article>"""


def build():
    by_cat = {k: [p for p in PROBLEMS if p["cat"] == k] for k, _, _ in CATS}
    assert len(PROBLEMS) == len({p["n"] for p in PROBLEMS}) == len(codes), (len(PROBLEMS), len(codes))
    assert set(codes) == {p["n"] for p in PROBLEMS}
    assert sum(len(v) for k, v in by_cat.items() if k != "extra") == 100
    board = "".join(
        f'<div class="grp"><div class="gl"><b>{esc(SHORT.get(k, n))}</b><span>{len(by_cat[k])} 题</span></div><div class="cells">'
        + "".join(f'<a class="cell d{DIFF[p["diff"]][1]}" href="#p{p["n"]}" title="{p["n"]}. {esc(p["title"])}（{p["diff"]}）">{p["n"]}<i></i></a>'
                  for p in by_cat[k]) + "</div></div>"
        for k, n, _ in CATS)
    nav = "".join(
        f'<li><a href="#cat-{k}"><span>{esc(SHORT.get(k, n) if k == "extra" else n)}</span><em data-navcat="{k}">0/{len(by_cat[k])}</em></a></li>'
        for k, n, _ in CATS)
    secs = "".join(
        f'<section class="sec" id="cat-{k}"><div class="cat"><h2>{esc(n)}<small>{len(by_cat[k])}</small></h2>'
        f'<p>{esc(d)}</p></div>' + "".join(card(p) for p in by_cat[k]) + "</section>"
        for k, n, d in CATS)
    cnt = {d: sum(p["diff"] == d for p in PROBLEMS) for d in DIFF}
    tpl = (ROOT / "template.html").read_text(encoding="utf8")
    page = (tpl.replace("%BOARD%", board).replace("%NAV%", nav).replace("%SECTIONS%", secs)
            .replace("%TOTAL%", str(len(PROBLEMS))).replace("%NCAT%", str(len(CATS)))
            .replace("%NEXTRA%", str(len(by_cat["extra"])))
            .replace("%NE%", str(cnt["简单"])).replace("%NM%", str(cnt["中等"])).replace("%NH%", str(cnt["困难"])))
    assert not re.findall(r"%[A-Z]+%", page)
    (ROOT / "index.html").write_text(page, encoding="utf8")
    print("ok", len(PROBLEMS), "problems", cnt, len(page) // 1024, "KB")


if __name__ == "__main__":
    build()
