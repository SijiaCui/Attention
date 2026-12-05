import builtins
import html
import io
import keyword
import tokenize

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
