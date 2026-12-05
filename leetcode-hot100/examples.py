"""运行已验证的题解，生成每道题示例的输入 / 输出文本。"""
import collections
import copy
import json
from typing import List, Optional

from statements import C, L, RL, STMT, T, V


class ListNode:
    def __init__(self, val=0, next=None):
        self.val, self.next = val, next


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right


class Node:
    def __init__(self, x, next=None, random=None):
        self.val, self.next, self.random = int(x), next, random


def mk_list(vals):
    d = t = ListNode()
    for x in vals:
        t.next = ListNode(x)
        t = t.next
    return d.next


def mk_tree(level):
    if not level or level[0] is None:
        return None
    it = iter(level)
    root = TreeNode(next(it))
    q = collections.deque([root])
    while q:
        node = q.popleft()
        for side in ("left", "right"):
            try:
                v = next(it)
            except StopIteration:
                return root
            if v is not None:
                c = TreeNode(v)
                setattr(node, side, c)
                q.append(c)
    return root


def tree_level(root):
    out, q = [], collections.deque([root])
    while q:
        n = q.popleft()
        out.append(n.val if n else None)
        if n:
            q.append(n.left)
            q.append(n.right)
    while out and out[-1] is None:
        out.pop()
    return out


def find_val(root, v):
    st = [root]
    while st:
        n = st.pop()
        if n:
            if n.val == v:
                return n
            st += [n.left, n.right]
    raise ValueError(v)


def fmt(x, out=None):
    if x is None:
        return "null"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, ListNode):
        if hasattr(x, "_idx"):
            return str(x._idx)
        vals = []
        seen = set()
        while x and id(x) not in seen:
            seen.add(id(x))
            vals.append(x.val)
            x = x.next
        return fmt(vals)
    if isinstance(x, TreeNode):
        return fmt(x.val) if out == "val" else fmt(tree_level(x))
    if isinstance(x, Node):
        nodes = []
        while x:
            nodes.append(x)
            x = x.next
        idx = {id(n): i for i, n in enumerate(nodes)}
        return fmt([[n.val, idx[id(n.random)] if n.random else None] for n in nodes])
    if isinstance(x, str):
        return json.dumps(x, ensure_ascii=False)
    if isinstance(x, float):
        return repr(x)
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(fmt(e) for e in x) + "]"
    return str(x)


def conv(v, ctx):
    if isinstance(v, L):
        return mk_list(list(v))
    if isinstance(v, T):
        ctx["tree"] = mk_tree(list(v))
        return ctx["tree"]
    if isinstance(v, RL):
        nodes = [Node(val) for val, _ in v]
        for i, (_, r) in enumerate(v):
            if i + 1 < len(nodes):
                nodes[i].next = nodes[i + 1]
            nodes[i].random = nodes[r] if r is not None else None
        return nodes[0] if nodes else None
    if isinstance(v, C):
        head = mk_list(v.vals)
        nodes, c = [], head
        while c:
            nodes.append(c)
            c = c.next
        for i, n in enumerate(nodes):
            n._idx = i
        if v.pos >= 0:
            nodes[-1].next = nodes[v.pos]
        return head
    if isinstance(v, V):
        return find_val(ctx["tree"], v.v)
    if isinstance(v, list):
        return [conv(e, ctx) for e in v]
    return copy.deepcopy(v)


def show_in(k, v):
    if isinstance(v, C):
        return f"{k} = {fmt(v.vals)}, pos = {v.pos}"
    if isinstance(v, V):
        return f"{k} = {v.v}"
    return f"{k} = {fmt(list(v) if isinstance(v, list) else v)}"


def env(code):
    ns = {"List": List, "Optional": Optional, "ListNode": ListNode, "TreeNode": TreeNode, "Node": Node}
    exec(code, ns)
    return ns


def run_examples(n, code):
    st = STMT[n]
    out = []
    for ex in st["ex"]:
        if ex["kind"] == "raw":
            out.append(dict(in_zh=ex["in_zh"], in_en=ex["in_en"], out_zh=ex["out_zh"], out_en=ex["out_en"]))
            continue
        ns = env(code)
        if ex["kind"] == "design":
            names, args = ex["names"], ex["args"]
            obj = ns[names[0]](*copy.deepcopy(args[0]))
            res = [None] + [getattr(obj, m)(*copy.deepcopy(a)) for m, a in zip(names[1:], args[1:])]
            inp = fmt(names) + "\n" + fmt(args)
            o = fmt(res)
        else:
            ctx = {}
            kw = {k: conv(v, ctx) for k, v in ex["kw"].items()}
            r = getattr(ns["Solution"](), ex["m"])(**kw)
            if ex["ret"]:
                r = kw[ex["ret"]]
            inp = ", ".join(show_in(k, v) for k, v in ex["kw"].items())
            o = fmt(r, ex["out"])
        out.append(dict(in_zh=inp, in_en=inp, out_zh=o, out_en=o))
    return out


if __name__ == "__main__":
    import re
    import pathlib
    codes = {}
    for f in sorted((pathlib.Path(__file__).parent / "snippets").glob("*.py")):
        parts = re.split(r"^# @@ (\d+)\n", f.read_text(encoding="utf8"), flags=re.M)
        for i in range(1, len(parts), 2):
            codes[int(parts[i])] = parts[i + 1].strip() + "\n"
    assert set(codes) == set(STMT), set(codes) ^ set(STMT)
    for n in codes:
        for e in run_examples(n, codes[n]):
            print(f"{n:5d} | {e['in_zh'][:70]:70s} -> {e['out_zh'][:80]}")
