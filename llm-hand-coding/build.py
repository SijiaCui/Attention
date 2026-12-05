import builtins
import html
import io
import keyword
import pathlib
import sys
import tokenize

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from meta import CARDS, CATS, ROUTE  # noqa: E402

ROOT = pathlib.Path(__file__).parent
SNIP = ROOT / "snippets"
esc = html.escape
BUILTINS = set(dir(builtins))


def highlight(code):
    lines = code.splitlines(keepends=True)
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))
    out, pos = [], 0
    prev_sig, prev_name, deco = None, None, False
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if tok.type == tokenize.ENDMARKER:
            break
        s = offs[tok.start[0] - 1] + tok.start[1]
        e = offs[tok.end[0] - 1] + tok.end[1]
        if s > pos:
            out.append(esc(code[pos:s]))
        text = code[s:e]
        name = tokenize.tok_name[tok.type]
        cls = None
        if tok.type == tokenize.COMMENT:
            cls = "c"
        elif tok.type == tokenize.STRING or name.startswith("FSTRING"):
            cls = "c" if text.startswith(('"""', "'''")) else "s"
        elif tok.type == tokenize.NUMBER:
            cls = "n"
        elif tok.type == tokenize.OP and text == "@" and prev_sig in (None, "NEWLINE", "NL", "INDENT", "DEDENT"):
            cls, deco = "d", True
        elif tok.type == tokenize.NAME:
            if deco:
                cls = "d"
            elif prev_name in ("def", "class"):
                cls = "f"
            elif keyword.iskeyword(text):
                cls = "k"
            elif text in BUILTINS or text == "self":
                cls = "b"
        if tok.type in (tokenize.NEWLINE, tokenize.NL):
            deco = False
        if tok.type not in (tokenize.COMMENT, tokenize.NL):
            prev_sig = name
        if tok.type == tokenize.NAME:
            prev_name = text
        elif tok.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE):
            prev_name = None
        out.append(f'<span class="{cls}">{esc(text)}</span>' if cls else esc(text))
        pos = e
    out.append(esc(code[pos:]))
    return "".join(out).rstrip("\n")


def pills(items):
    return '<div class="pills">' + "".join(
        f'<a href="#{i}">{esc(n)}</a>' for i, n in items) + "</div>"


def route_html():
    parts = []
    for name, items in ROUTE:
        if name == "BLOCK":
            inner = "".join(f'<div class="stn"><h3>{esc(n)}</h3>{pills(it)}</div>' for n, it in items)
            parts.append(f'<div class="block"><span class="tag">Decoder Block × N</span>{inner}</div>')
        elif name == "FORK":
            inner = "".join(f'<div class="g"><h3>{esc(n)}</h3>{pills(it)}</div>' for n, it in items)
            parts.append(f'<div class="fork">{inner}</div>')
        else:
            parts.append(f'<div class="stn"><h3>{esc(name)}</h3>{pills(items)}</div>')
    return "".join(parts)


FQ = {"高频": "hi", "中频": "mid", "进阶": "adv"}


def card_html(c):
    code = (SNIP / f"{c['id']}.py").read_text(encoding="utf8").rstrip() + "\n"
    n_lines = code.count("\n")
    pts = "".join(f"<li>{esc(p)}</li>" for p in c["points"])
    qa = "".join(f"<details><summary>{esc(q)}</summary><p>{esc(a)}</p></details>" for q, a in c["qa"])
    facts = ""
    if c.get("cx"):
        facts += f'<span><b>复杂度</b>{esc(c["cx"])}</span>'
    facts += f'<span><b>已验证</b>{esc(c["check"])}</span>'
    return f"""
<article class="card" id="{c['id']}" data-cat="{c['cat']}" data-freq="{c['freq']}">
<header class="ch"><h3>{esc(c['title'])}<span class="zh">{esc(c['zh'])}</span></h3>
<div class="cm"><span class="fq {FQ[c['freq']]}">{c['freq']}</span><button class="mk" type="button" aria-pressed="false">标记掌握</button></div></header>
<p class="lede">{esc(c['lede'])}</p>
<div class="pts"><h4>考点与易错</h4><ul>{pts}</ul></div>
<p class="facts">{facts}</p>
<div class="cb"><div class="cbar"><span class="fn">{c['id']}.py</span><span>{n_lines} 行</span><button class="tg" type="button">遮住</button><button class="cp" type="button">复制</button></div>
<pre><code>{highlight(code)}</code></pre>
<div class="cover">先自己写一遍（{n_lines} 行），再 <button class="see" type="button">看答案</button></div></div>
<div class="qa"><h4>面试追问 · {len(c['qa'])}</h4>{qa}</div>
</article>"""


def build():
    by_cat = {k: [c for c in CARDS if c["cat"] == k] for k, _, _ in CATS}
    total = len(CARDS)
    n_hi = sum(c["freq"] == "高频" for c in CARDS)
    n_adv = sum(c["freq"] == "进阶" for c in CARDS)
    lines = sum((SNIP / f"{c['id']}.py").read_text(encoding="utf8").rstrip().count("\n") + 1 for c in CARDS)
    nav = "".join(
        f'<li><a href="#cat-{k}"><span>{esc(n)}</span><em data-navcat="{k}">0/{len(by_cat[k])}</em></a></li>'
        for k, n, _ in CATS)
    secs = "".join(
        f'<section class="sec" id="cat-{k}"><div class="cat"><h2>{esc(n)}<small>{len(by_cat[k])}</small></h2>'
        f'<p>{esc(d)}</p></div>' + "".join(card_html(c) for c in by_cat[k]) + "</section>"
        for k, n, d in CATS)
    tpl = (ROOT / "template.html").read_text(encoding="utf8")
    page = (tpl.replace("%ROUTE%", route_html()).replace("%NAV%", nav).replace("%SECTIONS%", secs)
            .replace("%TOTAL%", str(total)).replace("%HI%", str(n_hi)).replace("%ADV%", str(n_adv))
            .replace("%LINES%", str(lines)).replace("%NCAT%", str(len(CATS))))
    assert len({c["id"] for c in CARDS}) == total
    route_ids = {i for _, items in ROUTE for x in items for i in ([x[0]] if isinstance(x[1], str) else [y[0] for y in x[1]])}
    missing = {c["id"] for c in CARDS} - route_ids
    assert not missing, missing
    (ROOT / "index.html").write_text(page, encoding="utf8")
    print("ok", total, "cards", lines, "lines", len(page) // 1024, "KB")


if __name__ == "__main__":
    build()
