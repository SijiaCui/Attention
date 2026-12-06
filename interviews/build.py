"""生成 interviews/ 下所有 JD 页面和目录页。

每个包含 meta.py 的子目录是一个 JD：读取它的 meta.py 和 snippets/，套用 template.html，
写出该目录下的 index.html；再用 home.html 生成 interviews/index.html。
"""
import builtins
import html
import importlib.util
import io
import keyword
import pathlib
import tokenize

ROOT = pathlib.Path(__file__).parent
esc = html.escape
BUILTINS = set(dir(builtins))
FQ = {"高频": "hi", "中频": "mid", "进阶": "adv"}
LV = {"精通": "l3", "掌握": "l2", "了解": "l1"}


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


def load_meta(d):
    spec = importlib.util.spec_from_file_location(f"meta_{d.name.replace('-', '_')}", d / "meta.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def link(url, text):
    return f'<a href="{esc(url)}" target="_blank" rel="noopener">{esc(text)}</a>'


def card_html(c, mod, no, snip):
    ans = "".join(f"<li>{esc(a)}</li>" for a in c["a"])
    code_html, label = "", "参考答案"
    if c["code"]:
        code = (snip / c["code"]["file"]).read_text(encoding="utf8").rstrip() + "\n"
        n = code.count("\n")
        label = f'考点与参考实现 <span>{n} 行</span>'
        code_html = (f'<p class="facts"><span><b>复杂度</b>{esc(c["code"]["cx"])}</span>'
                     f'<span><b>已验证</b>{esc(c["code"]["check"])}</span></p>'
                     f'<div class="cb"><div class="cbar"><span class="fn">{esc(c["code"]["file"])}</span>'
                     f'<button class="cp" type="button">复制</button></div>'
                     f'<pre><code>{highlight(code)}</code></pre></div>')
    fu = ""
    if c["fu"]:
        fu = (f'<div class="qa"><h4>追问 · {len(c["fu"])}</h4>' +
              "".join(f"<details><summary>{esc(q)}</summary><p>{esc(a)}</p></details>" for q, a in c["fu"]) + "</div>")
    return f"""
<article class="card" id="{c['id']}" data-mod="{mod}" data-freq="{c['freq']}" data-kind="{c['kind']}">
<header class="ch"><h3><span class="no">{no:02d}</span><span>{esc(c['q'])}</span></h3>
<div class="cm"><span class="fq {FQ[c['freq']]}">{c['freq']}</span><span class="kd">{c['kind']}</span><button class="mk" type="button" aria-pressed="false">标记掌握</button></div></header>
<details class="ans"><summary>{label}</summary><ul>{ans}</ul>{code_html}</details>
{fu}
</article>"""


def module_html(m, jd_lines, start, snip):
    know = "".join(f'<li><span class="lv {LV[k["level"]]}">{k["level"]}</span><b>{esc(k["head"])}</b><p>{esc(k["text"])}</p></li>'
                   for k in m["know"])
    reads = ""
    if m["papers"]:
        reads = ('<div class="reads"><h3>延伸阅读</h3><ul>' +
                 "".join(f'<li>{link(p["url"], p["title"])}<span>{esc(p["venue"])} · {esc(p["note"])}</span></li>'
                         for p in m["papers"]) + "</ul></div>")
    rel = ""
    if m.get("related"):
        rel = ('<ul class="rel" aria-label="同仓库的相关题">' +
               "".join(f'<li><a href="{esc(u)}">{esc(t)} →</a></li>' for t, u in m["related"]) + "</ul>")
    jd = "".join(f"<li>{esc(t)}</li>" for t in jd_lines)
    jd = f'<ul class="jd"><li>对应 JD</li>{jd}</ul>' if jd else ""
    cards = "".join(card_html(c, m["id"], start + i, snip) for i, c in enumerate(m["qs"]))
    return (f'<section class="sec" id="mod-{m["id"]}"><div class="cat"><h2>{esc(m["name"])}<small>{len(m["qs"])}</small></h2>'
            f'<p>{esc(m["desc"])}</p>{jd}</div>'
            f'<div class="know"><h3>需要掌握</h3><ul class="kl">{know}</ul>{reads}{rel}</div>{cards}</section>')


def build_jd(d, tpl):
    meta = load_meta(d)
    jd, mods = meta.JD, meta.MODS
    names = {m["id"]: m["name"] for m in mods}
    snip = d / "snippets"
    qs = [c for m in mods for c in m["qs"]]
    assert len({c["id"] for c in qs}) == len(qs), "题目 id 重复"
    assert all(i in names for _, lines in meta.MAP for _, ms in lines for i in ms), "MAP 引用了不存在的模块"
    jd_of = {m["id"]: [] for m in mods}
    for _, lines in meta.MAP:
        for text, ms in lines:
            for i in ms:
                jd_of[i].append(text)
    cols = "".join(
        f'<div class="col"><h2>{esc(h)}</h2>' + "".join(
            f'<div class="line"><p>{esc(t)}</p><div class="pills">' +
            "".join(f'<a href="#mod-{i}">{esc(names[i])}<em data-navmod="{i}">0/0</em></a>' for i in ms) +
            "</div></div>" for t, ms in lines) + "</div>"
        for h, lines in meta.MAP)
    must = ('<section class="must" id="must"><h2>先读这几篇</h2><p>按优先级排列。面试前至少把摘要、方法图和实验结论过一遍。</p><ol>' +
            "".join(f'<li>{link(p["url"], p["title"])}<small>{esc(p["venue"])}</small><p>{esc(p["note"])}</p></li>' for p in meta.MUST) +
            "</ol></section>")
    secs, n = [], 1
    for m in mods:
        secs.append(module_html(m, jd_of[m["id"]], n, snip))
        n += len(m["qs"])
    nav = "".join(f'<li><a href="#mod-{m["id"]}"><span>{esc(m["name"])}</span><em data-navmod="{m["id"]}">0/{len(m["qs"])}</em></a></li>' for m in mods)
    snips = [c["code"]["file"] for c in qs if c["code"]]
    for f in snips:
        assert (snip / f).exists(), f
    urls = {p["url"] for m in mods for p in m["papers"]} | {p["url"] for p in meta.MUST}
    rep = {
        "%TITLE_EN%": esc(jd["title_en"]), "%TITLE%": esc(jd["title"]), "%COMPANY%": esc(jd["company"]),
        "%TEAM%": esc(jd["team"]), "%LEDE%": esc(jd["lede"]), "%LOCATION%": esc(jd["location"]),
        "%PROGRAM%": esc(jd["program"]), "%CODE%": esc(jd["code"]), "%URL%": esc(jd["url"]),
        "%ADDED%": esc(jd["added"]), "%KEY%": f"iv-{jd['slug']}-done-v1",
        "%NQ%": str(len(qs)), "%NMOD%": str(len(mods)), "%NPAPER%": str(len(urls)),
        "%NHI%": str(sum(c["freq"] == "高频" for c in qs)),
        "%NOPEN%": str(sum(c["kind"] in ("设计", "开放") for c in qs)),
        "%NCODE%": str(sum(c["kind"] == "手撕" for c in qs)),
        "%NSNIP%": str(len(snips)), "%NMUST%": str(len(meta.MUST)),
        "%MAP%": cols, "%NAV%": nav, "%MUST%": must, "%SECTIONS%": "".join(secs),
    }
    page = tpl
    for k, v in rep.items():
        page = page.replace(k, v)
    leftover = [k for k in rep if k in page]
    assert not leftover, leftover
    (d / "index.html").write_text(page, encoding="utf8")
    print("ok", d.name, len(qs), "questions", len(mods), "modules", len(urls), "papers", len(page) // 1024, "KB")
    return dict(jd=jd, nq=len(qs), nmod=len(mods), npaper=len(urls), dir=d.name)


def build():
    tpl = (ROOT / "template.html").read_text(encoding="utf8")
    infos = [build_jd(d, tpl) for d in sorted(ROOT.iterdir()) if (d / "meta.py").exists()]
    infos.sort(key=lambda x: x["jd"]["added"], reverse=True)
    cards = "".join(f"""
<a class="jd" href="{i['dir']}/">
<div><span class="co">{esc(i['jd']['company'])} · {esc(i['jd']['location'])}</span>
<h2>{esc(i['jd']['title'])}</h2><p class="en">{esc(i['jd']['title_en'])}</p>
<ul class="tags">{''.join(f'<li>{esc(t)}</li>' for t in i['jd']['tags'])}</ul></div>
<div class="figs"><div><b>{i['nq']}</b><span>道题</span></div><div><b>{i['nmod']}</b><span>个模块</span></div></div>
<div class="go"><span>{esc(i['jd']['program'])} · 添加于 {esc(i['jd']['added'])}</span><b>打开 →</b></div>
</a>""" for i in infos)
    home = (ROOT / "home.html").read_text(encoding="utf8").replace("%CARDS%", cards)
    (ROOT / "index.html").write_text(home, encoding="utf8")
    print("ok index", len(infos), "JD")


if __name__ == "__main__":
    build()
