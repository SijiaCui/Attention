import bisect
import collections
import functools
import itertools
import math
import pathlib
import random
import re
import sys
import traceback
from typing import List, Optional

SN = pathlib.Path(sys.argv[1])
CODES = {}
for f in sorted(SN.glob("*.py")):
    parts = re.split(r"^# @@ (\d+)\n", f.read_text(encoding="utf8"), flags=re.M)
    for i in range(1, len(parts), 2):
        CODES[int(parts[i])] = parts[i + 1].strip()


class ListNode:
    def __init__(self, val=0, next=None):
        self.val, self.next = val, next


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right


class Node:
    def __init__(self, x, next=None, random=None):
        self.val, self.next, self.random = int(x), next, random


def env(n):
    ns = {"List": List, "Optional": Optional, "ListNode": ListNode, "TreeNode": TreeNode,
          "Node": Node, "rand7": lambda: random.randint(1, 7)}
    exec(CODES[n], ns)
    return ns


def S(n):
    return env(n)["Solution"]()


def mk(arr):
    d = t = ListNode()
    for x in arr:
        t.next = ListNode(x)
        t = t.next
    return d.next


def arr(h):
    out = []
    while h:
        out.append(h.val)
        h = h.next
    return out


def tree(level):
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


def level(root):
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


def rand_tree(n, lo=-10, hi=10, uniq=False):
    vals = random.sample(range(lo, hi), n) if uniq else [random.randint(lo, hi) for _ in range(n)]
    if not n:
        return None
    nodes = [TreeNode(v) for v in vals]
    for i in range(1, n):
        while True:
            p = nodes[random.randrange(i)]
            side = random.choice(("left", "right"))
            if getattr(p, side) is None:
                setattr(p, side, nodes[i])
                break
    return nodes[0]


def nodes_of(root):
    out = []
    def go(n):
        if n:
            out.append(n); go(n.left); go(n.right)
    go(root)
    return out


def inorder(root):
    return inorder(root.left) + [root.val] + inorder(root.right) if root else []


def preorder(root):
    return [root.val] + preorder(root.left) + preorder(root.right) if root else []


RESULTS = {}
TESTS = {}


def t(n):
    def deco(fn):
        TESTS[n] = fn
        return fn
    return deco


R = random.Random(42)
random.seed(42)
ri = R.randint


# ---------- 哈希 ----------
@t(1)
def _():
    assert S(1).twoSum([2, 7, 11, 15], 9) == [0, 1]
    for _ in range(300):
        nums = [ri(-20, 20) for _ in range(ri(2, 12))]
        i, j = R.sample(range(len(nums)), 2)
        target = nums[i] + nums[j]
        a, b = S(1).twoSum(nums, target)
        assert a != b and nums[a] + nums[b] == target


@t(49)
def _():
    out = S(49).groupAnagrams(["eat", "tea", "tan", "ate", "nat", "bat"])
    assert sorted(sorted(g) for g in out) == [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]]


@t(128)
def _():
    assert S(128).longestConsecutive([100, 4, 200, 1, 3, 2]) == 4
    assert S(128).longestConsecutive([]) == 0
    for _ in range(300):
        nums = [ri(-15, 15) for _ in range(ri(0, 20))]
        st, best = set(nums), 0
        for x in st:
            k = 0
            while x + k in st:
                k += 1
            best = max(best, k)
        assert S(128).longestConsecutive(nums) == best


# ---------- 双指针 ----------
@t(283)
def _():
    for _ in range(200):
        nums = [R.choice([0, 0, 1, 2, 3, -1]) for _ in range(ri(0, 12))]
        exp = [x for x in nums if x] + [0] * nums.count(0)
        S(283).moveZeroes(nums)
        assert nums == exp


@t(11)
def _():
    assert S(11).maxArea([1, 8, 6, 2, 5, 4, 8, 3, 7]) == 49
    for _ in range(300):
        h = [ri(0, 15) for _ in range(ri(2, 14))]
        exp = max((j - i) * min(h[i], h[j]) for i in range(len(h)) for j in range(i + 1, len(h)))
        assert S(11).maxArea(h) == exp


@t(15)
def _():
    for _ in range(300):
        nums = [ri(-6, 6) for _ in range(ri(0, 14))]
        exp = {tuple(sorted(c)) for c in itertools.combinations(nums, 3) if sum(c) == 0}
        got = S(15).threeSum(nums[:])
        assert len(got) == len(exp) and {tuple(sorted(x)) for x in got} == exp


@t(42)
def _():
    assert S(42).trap([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6
    for _ in range(300):
        h = [ri(0, 8) for _ in range(ri(0, 15))]
        exp = sum(max(0, min(max(h[:i + 1]), max(h[i:])) - h[i]) for i in range(len(h)))
        assert S(42).trap(h) == exp


# ---------- 滑动窗口 / 子串 ----------
@t(3)
def _():
    for s, e in [("abcabcbb", 3), ("bbbbb", 1), ("pwwkew", 3), ("", 0), ("abba", 2)]:
        assert S(3).lengthOfLongestSubstring(s) == e
    for _ in range(300):
        s = "".join(R.choice("abcd ") for _ in range(ri(0, 15)))
        exp = max([j - i for i in range(len(s) + 1) for j in range(i, len(s) + 1) if len(set(s[i:j])) == j - i] or [0])
        assert S(3).lengthOfLongestSubstring(s) == exp


@t(438)
def _():
    assert S(438).findAnagrams("cbaebabacd", "abc") == [0, 6]
    for _ in range(300):
        s = "".join(R.choice("abc") for _ in range(ri(0, 15)))
        p = "".join(R.choice("abc") for _ in range(ri(1, 4)))
        exp = [i for i in range(len(s) - len(p) + 1) if sorted(s[i:i + len(p)]) == sorted(p)]
        assert S(438).findAnagrams(s, p) == exp


@t(560)
def _():
    assert S(560).subarraySum([1, 1, 1], 2) == 2
    for _ in range(300):
        nums = [ri(-3, 3) for _ in range(ri(1, 14))]
        k = ri(-4, 4)
        exp = sum(sum(nums[i:j]) == k for i in range(len(nums)) for j in range(i + 1, len(nums) + 1))
        assert S(560).subarraySum(nums, k) == exp


@t(239)
def _():
    assert S(239).maxSlidingWindow([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
    for _ in range(300):
        nums = [ri(-5, 5) for _ in range(ri(1, 15))]
        k = ri(1, len(nums))
        assert S(239).maxSlidingWindow(nums, k) == [max(nums[i:i + k]) for i in range(len(nums) - k + 1)]


@t(76)
def _():
    assert S(76).minWindow("ADOBECODEBANC", "ABC") == "BANC"
    assert S(76).minWindow("a", "aa") == ""
    for _ in range(300):
        s = "".join(R.choice("abc") for _ in range(ri(0, 12)))
        tt = "".join(R.choice("abc") for _ in range(ri(1, 3)))
        need = collections.Counter(tt)
        ok = [s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)
              if not need - collections.Counter(s[i:j])]
        got = S(76).minWindow(s, tt)
        if not ok:
            assert got == ""
        else:
            assert len(got) == min(map(len, ok)) and not need - collections.Counter(got) and got in s


# ---------- 普通数组 ----------
@t(53)
def _():
    for _ in range(300):
        nums = [ri(-10, 10) for _ in range(ri(1, 12))]
        exp = max(sum(nums[i:j]) for i in range(len(nums)) for j in range(i + 1, len(nums) + 1))
        assert S(53).maxSubArray(nums) == exp


@t(56)
def _():
    assert S(56).merge([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
    assert S(56).merge([[1, 4], [4, 5]]) == [[1, 5]]
    for _ in range(300):
        iv = []
        for _ in range(ri(1, 8)):
            a = ri(0, 20)
            iv.append([a, a + ri(0, 5)])
        cover = set()
        for a, b in iv:
            cover.update(range(2 * a, 2 * b + 1))
        exp, pts = [], sorted(cover)
        for p in pts:
            if exp and p == exp[-1][1] + 1:
                exp[-1][1] = p
            else:
                exp.append([p, p])
        exp = [[a // 2, b // 2] for a, b in exp]
        assert S(56).merge([x[:] for x in iv]) == exp


@t(189)
def _():
    for _ in range(200):
        nums = [ri(0, 9) for _ in range(ri(1, 10))]
        k = ri(0, 25)
        exp = nums[-(k % len(nums)):] + nums[:-(k % len(nums))] if k % len(nums) else nums[:]
        S(189).rotate(nums, k)
        assert nums == exp


@t(238)
def _():
    for _ in range(200):
        nums = [ri(-3, 3) for _ in range(ri(2, 9))]
        exp = [math.prod(nums[:i] + nums[i + 1:]) for i in range(len(nums))]
        assert S(238).productExceptSelf(nums) == exp


@t(41)
def _():
    for _ in range(400):
        nums = [ri(-3, 12) for _ in range(ri(1, 12))]
        exp = next(i for i in itertools.count(1) if i not in nums)
        assert S(41).firstMissingPositive(nums[:]) == exp


# ---------- 矩阵 ----------
@t(73)
def _():
    for _ in range(200):
        m, n = ri(1, 5), ri(1, 5)
        g = [[R.choice([0, 1, 2, 3, 4]) for _ in range(n)] for _ in range(m)]
        rows = {i for i in range(m) if 0 in g[i]}
        cols = {j for j in range(n) if any(g[i][j] == 0 for i in range(m))}
        exp = [[0 if i in rows or j in cols else g[i][j] for j in range(n)] for i in range(m)]
        S(73).setZeroes(g)
        assert g == exp


@t(54)
def _():
    for _ in range(200):
        m, n = ri(1, 6), ri(1, 6)
        g = [[i * n + j for j in range(n)] for i in range(m)]
        exp, seen, d = [], set(), 0
        i = j = 0
        dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        for _ in range(m * n):
            exp.append(g[i][j]); seen.add((i, j))
            ni, nj = i + dirs[d][0], j + dirs[d][1]
            if not (0 <= ni < m and 0 <= nj < n) or (ni, nj) in seen:
                d = (d + 1) % 4
                ni, nj = i + dirs[d][0], j + dirs[d][1]
            i, j = ni, nj
        assert S(54).spiralOrder(g) == exp


@t(48)
def _():
    for n in range(1, 7):
        g = [[ri(0, 9) for _ in range(n)] for _ in range(n)]
        exp = [list(r) for r in zip(*g[::-1])]
        S(48).rotate(g)
        assert g == exp


@t(240)
def _():
    for _ in range(300):
        m, n = ri(1, 5), ri(1, 5)
        g = [[0] * n for _ in range(m)]
        for i in range(m):
            for j in range(n):
                g[i][j] = max(g[i - 1][j] if i else 0, g[i][j - 1] if j else 0) + ri(0, 3)
        x = ri(0, 20)
        assert S(240).searchMatrix(g, x) == any(x in r for r in g)


# ---------- 链表 ----------
@t(160)
def _():
    for _ in range(100):
        common = mk([ri(0, 9) for _ in range(ri(0, 4))])
        a = mk([ri(0, 9) for _ in range(ri(0, 4))])
        b = mk([ri(0, 9) for _ in range(ri(0, 4))])
        def attach(h):
            if not h:
                return common
            t_ = h
            while t_.next:
                t_ = t_.next
            t_.next = common
            return h
        ha, hb = attach(a), attach(b)
        assert S(160).getIntersectionNode(ha, hb) is common


@t(206)
def _():
    for _ in range(100):
        xs = [ri(0, 9) for _ in range(ri(0, 8))]
        assert arr(S(206).reverseList(mk(xs))) == xs[::-1]
        assert arr(S(206).reverseListRecursive(mk(xs))) == xs[::-1]


@t(234)
def _():
    for _ in range(300):
        xs = [ri(0, 2) for _ in range(ri(1, 8))]
        if R.random() < 0.4:
            xs = xs + xs[::-1][R.randint(0, 1):]
        assert S(234).isPalindrome(mk(xs)) == (xs == xs[::-1])


def cyc(xs, pos):
    h = mk(xs)
    nodes = []
    c = h
    while c:
        nodes.append(c); c = c.next
    if pos >= 0:
        nodes[-1].next = nodes[pos]
    return h, (nodes[pos] if pos >= 0 else None)


@t(141)
def _():
    for _ in range(100):
        xs = [ri(0, 9) for _ in range(ri(1, 8))]
        pos = ri(-1, len(xs) - 1)
        h, _e = cyc(xs, pos)
        assert S(141).hasCycle(h) == (pos >= 0)


@t(142)
def _():
    for _ in range(100):
        xs = [ri(0, 9) for _ in range(ri(1, 8))]
        pos = ri(-1, len(xs) - 1)
        h, e = cyc(xs, pos)
        assert S(142).detectCycle(h) is e


@t(21)
def _():
    for _ in range(100):
        a = sorted(ri(0, 9) for _ in range(ri(0, 6)))
        b = sorted(ri(0, 9) for _ in range(ri(0, 6)))
        assert arr(S(21).mergeTwoLists(mk(a), mk(b))) == sorted(a + b)


@t(2)
def _():
    for _ in range(200):
        x, y = ri(0, 10 ** ri(1, 8)), ri(0, 10 ** ri(1, 8))
        d = lambda v: [int(c) for c in str(v)[::-1]]
        assert arr(S(2).addTwoNumbers(mk(d(x)), mk(d(y)))) == d(x + y)


@t(19)
def _():
    for _ in range(100):
        xs = [ri(0, 9) for _ in range(ri(1, 8))]
        n = ri(1, len(xs))
        exp = xs[:len(xs) - n] + xs[len(xs) - n + 1:]
        assert arr(S(19).removeNthFromEnd(mk(xs), n)) == exp


@t(24)
def _():
    for _ in range(100):
        xs = list(range(ri(0, 9)))
        exp = []
        for i in range(0, len(xs), 2):
            exp += xs[i:i + 2][::-1]
        assert arr(S(24).swapPairs(mk(xs))) == exp


@t(25)
def _():
    for _ in range(200):
        xs = list(range(ri(1, 12)))
        k = ri(1, len(xs))
        exp = []
        for i in range(0, len(xs), k):
            ch = xs[i:i + k]
            exp += ch[::-1] if len(ch) == k else ch
        assert arr(S(25).reverseKGroup(mk(xs), k)) == exp


@t(138)
def _():
    for _ in range(100):
        n = ri(0, 7)
        ns = [Node(ri(0, 9)) for _ in range(n)]
        for i in range(n - 1):
            ns[i].next = ns[i + 1]
        for x in ns:
            x.random = R.choice(ns + [None])
        head = ns[0] if ns else None
        cp = S(138).copyRandomList(head)
        cs = []
        c = cp
        while c:
            cs.append(c); c = c.next
        assert len(cs) == n and not set(map(id, cs)) & set(map(id, ns))
        for o, c in zip(ns, cs):
            assert o.val == c.val
            assert (o.random is None and c.random is None) or cs.index(c.random) == ns.index(o.random)


@t(148)
def _():
    for _ in range(150):
        xs = [ri(-9, 9) for _ in range(ri(0, 15))]
        assert arr(S(148).sortList(mk(xs))) == sorted(xs)


@t(23)
def _():
    for _ in range(150):
        ls = [sorted(ri(0, 9) for _ in range(ri(0, 5))) for _ in range(ri(0, 5))]
        assert arr(S(23).mergeKLists([mk(x) for x in ls])) == sorted(sum(ls, []))


@t(146)
def _():
    for _ in range(100):
        cap = ri(1, 4)
        L = env(146)["LRUCache"](cap)
        ref = collections.OrderedDict()
        for _ in range(60):
            k = ri(0, 6)
            if R.random() < 0.5:
                exp = -1
                if k in ref:
                    ref.move_to_end(k); exp = ref[k]
                assert L.get(k) == exp
            else:
                v = ri(0, 99)
                L.put(k, v)
                ref[k] = v; ref.move_to_end(k)
                if len(ref) > cap:
                    ref.popitem(last=False)


# ---------- 二叉树 ----------
@t(94)
def _():
    for _ in range(100):
        r = rand_tree(ri(0, 12))
        assert S(94).inorderTraversal(r) == inorder(r)


@t(104)
def _():
    assert S(104).maxDepth(tree([3, 9, 20, None, None, 15, 7])) == 3
    assert S(104).maxDepth(None) == 0


@t(226)
def _():
    assert level(S(226).invertTree(tree([4, 2, 7, 1, 3, 6, 9]))) == [4, 7, 2, 9, 6, 3, 1]


@t(101)
def _():
    assert S(101).isSymmetric(tree([1, 2, 2, 3, 4, 4, 3]))
    assert not S(101).isSymmetric(tree([1, 2, 2, None, 3, None, 3]))


@t(543)
def _():
    assert S(543).diameterOfBinaryTree(tree([1, 2, 3, 4, 5])) == 3
    for _ in range(100):
        r = rand_tree(ri(1, 12))
        ns = nodes_of(r)
        adj = collections.defaultdict(list)
        for x in ns:
            for c in (x.left, x.right):
                if c:
                    adj[x].append(c); adj[c].append(x)
        best = 0
        for s in ns:
            dist = {s: 0}; q = collections.deque([s])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1; q.append(v)
            best = max(best, max(dist.values()))
        assert S(543).diameterOfBinaryTree(r) == best


@t(102)
def _():
    assert S(102).levelOrder(tree([3, 9, 20, None, None, 15, 7])) == [[3], [9, 20], [15, 7]]
    assert S(102).levelOrder(None) == []


@t(108)
def _():
    def h(n):
        return 1 + max(h(n.left), h(n.right)) if n else 0
    def bal(n):
        return not n or (abs(h(n.left) - h(n.right)) <= 1 and bal(n.left) and bal(n.right))
    for n in range(0, 20):
        nums = list(range(n))
        r = S(108).sortedArrayToBST(nums)
        assert inorder(r) == nums and bal(r)


@t(98)
def _():
    for _ in range(300):
        r = rand_tree(ri(0, 8), -4, 4)
        io = inorder(r)
        assert S(98).isValidBST(r) == all(a < b for a, b in zip(io, io[1:]))


@t(230)
def _():
    for _ in range(100):
        vals = sorted(R.sample(range(100), ri(1, 15)))
        r = S(108).sortedArrayToBST(vals) if R.random() < .5 else None
        if r is None:
            r = None
            for v in R.sample(vals, len(vals)):
                if r is None:
                    r = TreeNode(v); continue
                c = r
                while True:
                    side = "left" if v < c.val else "right"
                    if getattr(c, side) is None:
                        setattr(c, side, TreeNode(v)); break
                    c = getattr(c, side)
        k = ri(1, len(vals))
        assert S(230).kthSmallest(r, k) == vals[k - 1]


@t(199)
def _():
    for _ in range(100):
        r = rand_tree(ri(0, 12))
        exp = [lv[-1] for lv in S(102).levelOrder(r)]
        assert S(199).rightSideView(r) == exp


@t(114)
def _():
    for _ in range(100):
        r = rand_tree(ri(0, 12))
        pre = preorder(r)
        S(114).flatten(r)
        out, c = [], r
        while c:
            assert c.left is None
            out.append(c.val); c = c.right
        assert out == pre


@t(105)
def _():
    for _ in range(150):
        r = rand_tree(ri(1, 14), -50, 50, uniq=True)
        got = S(105).buildTree(preorder(r), inorder(r))
        assert level(got) == level(r)


@t(437)
def _():
    assert S(437).pathSum(tree([10, 5, -3, 3, 2, None, 11, 3, -2, None, 1]), 8) == 3
    for _ in range(200):
        r = rand_tree(ri(0, 12), -3, 3)
        tgt = ri(-3, 3)
        cnt = 0
        def down(n, s):
            nonlocal cnt
            if not n:
                return
            s += n.val
            cnt += s == tgt
            down(n.left, s); down(n.right, s)
        for x in nodes_of(r):
            down(x, 0)
        assert S(437).pathSum(r, tgt) == cnt


@t(236)
def _():
    for _ in range(200):
        r = rand_tree(ri(1, 14))
        ns = nodes_of(r)
        par = {r: None}
        for x in ns:
            for c in (x.left, x.right):
                if c:
                    par[c] = x
        p, q = R.choice(ns), R.choice(ns)
        anc = set()
        c = p
        while c:
            anc.add(c); c = par[c]
        c = q
        while c not in anc:
            c = par[c]
        assert S(236).lowestCommonAncestor(r, p, q) is c


@t(124)
def _():
    assert S(124).maxPathSum(tree([-10, 9, 20, None, None, 15, 7])) == 42
    for _ in range(200):
        r = rand_tree(ri(1, 10), -9, 9)
        ns = nodes_of(r)
        par = {r: None}
        for x in ns:
            for c in (x.left, x.right):
                if c:
                    par[c] = x
        def path(u):
            out = []
            while u:
                out.append(u); u = par[u]
            return out
        best = -10 ** 9
        for u in ns:
            for v in ns:
                pu, pv = path(u), path(v)
                common = set(pu) & set(pv)
                s = sum(x.val for x in pu if x not in common) + sum(x.val for x in pv if x not in common)
                lca = next(x for x in pu if x in common)
                best = max(best, s + lca.val)
        assert S(124).maxPathSum(r) == best


# ---------- 图论 ----------
@t(200)
def _():
    for _ in range(200):
        m, n = ri(1, 7), ri(1, 7)
        g = [[R.choice("01") for _ in range(n)] for _ in range(m)]
        par = {}
        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for i in range(m):
            for j in range(n):
                if g[i][j] == "1":
                    par[(i, j)] = (i, j)
        for i in range(m):
            for j in range(n):
                if g[i][j] == "1":
                    for a, b in ((i + 1, j), (i, j + 1)):
                        if a < m and b < n and g[a][b] == "1":
                            par[find((i, j))] = find((a, b))
        exp = len({find(x) for x in par})
        assert S(200).numIslands(g) == exp


@t(994)
def _():
    assert S(994).orangesRotting([[2, 1, 1], [1, 1, 0], [0, 1, 1]]) == 4
    assert S(994).orangesRotting([[2, 1, 1], [0, 1, 1], [1, 0, 1]]) == -1
    assert S(994).orangesRotting([[0, 2]]) == 0
    for _ in range(200):
        m, n = ri(1, 5), ri(1, 5)
        g = [[R.choice([0, 1, 1, 2]) for _ in range(n)] for _ in range(m)]
        h = [r[:] for r in g]
        t_ = 0
        while True:
            new = [r[:] for r in h]
            ch = False
            for i in range(m):
                for j in range(n):
                    if h[i][j] == 1 and any(0 <= a < m and 0 <= b < n and h[a][b] == 2
                                            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))):
                        new[i][j] = 2; ch = True
            if not ch:
                break
            h = new; t_ += 1
        exp = -1 if any(1 in r for r in h) else t_
        assert S(994).orangesRotting(g) == exp


@t(207)
def _():
    for _ in range(200):
        n = ri(1, 7)
        pre = [[ri(0, n - 1), ri(0, n - 1)] for _ in range(ri(0, 9))]
        pre = [p for p in pre if p[0] != p[1]]
        g = collections.defaultdict(list)
        for a, b in pre:
            g[b].append(a)
        color = [0] * n
        def has_cycle(u):
            color[u] = 1
            for v in g[u]:
                if color[v] == 1 or (color[v] == 0 and has_cycle(v)):
                    return True
            color[u] = 2
            return False
        exp = not any(color[u] == 0 and has_cycle(u) for u in range(n))
        assert S(207).canFinish(n, pre) == exp


@t(208)
def _():
    for _ in range(50):
        T = env(208)["Trie"]()
        words = set()
        for _ in range(40):
            w = "".join(R.choice("ab") for _ in range(ri(1, 4)))
            op = ri(0, 2)
            if op == 0:
                T.insert(w); words.add(w)
            elif op == 1:
                assert T.search(w) == (w in words)
            else:
                assert T.startsWith(w) == any(x.startswith(w) for x in words)


# ---------- 回溯 ----------
@t(46)
def _():
    for n in range(1, 6):
        nums = list(range(n))
        got = S(46).permute(nums)
        assert sorted(map(tuple, got)) == sorted(itertools.permutations(nums))


@t(78)
def _():
    for n in range(0, 7):
        nums = list(range(n))
        got = S(78).subsets(nums)
        exp = [c for k in range(n + 1) for c in itertools.combinations(nums, k)]
        assert sorted(map(tuple, got)) == sorted(exp)


@t(17)
def _():
    assert sorted(S(17).letterCombinations("23")) == sorted(["ad", "ae", "af", "bd", "be", "bf", "cd", "ce", "cf"])
    assert S(17).letterCombinations("") == []


@t(39)
def _():
    for _ in range(100):
        cand = R.sample(range(2, 10), ri(1, 4))
        target = ri(1, 15)
        exp = set()
        for k in range(1, target // min(cand) + 1):
            for c in itertools.combinations_with_replacement(sorted(cand), k):
                if sum(c) == target:
                    exp.add(c)
        got = S(39).combinationSum(cand[:], target)
        assert len(got) == len(exp) and {tuple(sorted(x)) for x in got} == exp


@t(22)
def _():
    def valid(s):
        b = 0
        for ch in s:
            b += 1 if ch == "(" else -1
            if b < 0:
                return False
        return b == 0
    for n in range(1, 7):
        exp = sorted("".join(p) for p in itertools.product("()", repeat=2 * n) if valid(p))
        assert sorted(S(22).generateParenthesis(n)) == exp


@t(79)
def _():
    b = [["A", "B", "C", "E"], ["S", "F", "C", "S"], ["A", "D", "E", "E"]]
    assert S(79).exist([r[:] for r in b], "ABCCED")
    assert S(79).exist([r[:] for r in b], "SEE")
    assert not S(79).exist([r[:] for r in b], "ABCB")
    for _ in range(200):
        m, n = ri(1, 3), ri(1, 3)
        bd = [[R.choice("ab") for _ in range(n)] for _ in range(m)]
        w = "".join(R.choice("ab") for _ in range(ri(1, 5)))
        cells = [(i, j) for i in range(m) for j in range(n)]
        exp = False
        for k in [len(w)]:
            for path in itertools.permutations(cells, k) if k <= len(cells) else []:
                if all(bd[i][j] == w[x] for x, (i, j) in enumerate(path)) and \
                   all(abs(a[0] - b_[0]) + abs(a[1] - b_[1]) == 1 for a, b_ in zip(path, path[1:])):
                    exp = True
                    break
        assert S(79).exist([r[:] for r in bd], w) == exp


@t(131)
def _():
    for _ in range(100):
        s = "".join(R.choice("ab") for _ in range(ri(1, 8)))
        exp = set()
        for mask in range(1 << (len(s) - 1)):
            parts, cur = [], s[0]
            for i in range(1, len(s)):
                if mask >> (i - 1) & 1:
                    parts.append(cur); cur = s[i]
                else:
                    cur += s[i]
            parts.append(cur)
            if all(p == p[::-1] for p in parts):
                exp.add(tuple(parts))
        got = S(131).partition(s)
        assert len(got) == len(exp) and set(map(tuple, got)) == exp


@t(51)
def _():
    counts = [1, 0, 0, 2, 10, 4, 40, 92]
    for n in range(1, 9):
        sols = S(51).solveNQueens(n)
        assert len(sols) == counts[n - 1]
        for b in sols:
            qs = [(r, row.index("Q")) for r, row in enumerate(b)]
            assert len({c for _, c in qs}) == n and len({r - c for r, c in qs}) == n and len({r + c for r, c in qs}) == n


# ---------- 二分查找 ----------
@t(35)
def _():
    for _ in range(300):
        nums = sorted(R.sample(range(30), ri(1, 10)))
        x = ri(-2, 32)
        assert S(35).searchInsert(nums, x) == bisect.bisect_left(nums, x)


@t(74)
def _():
    for _ in range(300):
        m, n = ri(1, 4), ri(1, 4)
        flat = sorted(R.sample(range(40), m * n))
        g = [flat[i * n:(i + 1) * n] for i in range(m)]
        x = ri(-1, 41)
        assert S(74).searchMatrix(g, x) == (x in flat)


@t(34)
def _():
    for _ in range(300):
        nums = sorted(ri(0, 6) for _ in range(ri(0, 10)))
        x = ri(-1, 7)
        exp = [nums.index(x), len(nums) - 1 - nums[::-1].index(x)] if x in nums else [-1, -1]
        assert S(34).searchRange(nums, x) == exp


@t(33)
def _():
    for _ in range(400):
        base = sorted(R.sample(range(50), ri(1, 12)))
        k = ri(0, len(base) - 1)
        nums = base[k:] + base[:k]
        x = R.choice(nums + [ri(-5, 55)])
        exp = nums.index(x) if x in nums else -1
        assert S(33).search(nums, x) == exp


@t(153)
def _():
    for _ in range(300):
        base = sorted(R.sample(range(50), ri(1, 12)))
        k = ri(0, len(base) - 1)
        assert S(153).findMin(base[k:] + base[:k]) == base[0]


@t(4)
def _():
    for _ in range(500):
        a = sorted(ri(-10, 10) for _ in range(ri(0, 8)))
        b = sorted(ri(-10, 10) for _ in range(ri(0 if a else 1, 8)))
        c = sorted(a + b)
        n = len(c)
        exp = c[n // 2] if n % 2 else (c[n // 2 - 1] + c[n // 2]) / 2
        assert S(4).findMedianSortedArrays(a, b) == exp


# ---------- 栈 ----------
@t(20)
def _():
    for _ in range(300):
        s = "".join(R.choice("()[]{}") for _ in range(ri(0, 10)))
        r = s
        while any(p in r for p in ("()", "[]", "{}")):
            for p in ("()", "[]", "{}"):
                r = r.replace(p, "")
        assert S(20).isValid(s) == (r == "")


@t(155)
def _():
    for _ in range(50):
        M = env(155)["MinStack"]()
        ref = []
        for _ in range(50):
            if ref and R.random() < 0.4:
                M.pop(); ref.pop()
            else:
                v = ri(-9, 9); M.push(v); ref.append(v)
            if ref:
                assert M.top() == ref[-1] and M.getMin() == min(ref)


@t(394)
def _():
    for s, e in [("3[a]2[bc]", "aaabcbc"), ("3[a2[c]]", "accaccacc"), ("2[abc]3[cd]ef", "abcabccdcdcdef"),
                 ("abc3[cd]xyz", "abccdcdcdxyz"), ("10[a]", "a" * 10)]:
        assert S(394).decodeString(s) == e


@t(739)
def _():
    for _ in range(300):
        tt = [ri(30, 40) for _ in range(ri(1, 12))]
        exp = [next((j - i for j in range(i + 1, len(tt)) if tt[j] > tt[i]), 0) for i in range(len(tt))]
        assert S(739).dailyTemperatures(tt) == exp


@t(84)
def _():
    assert S(84).largestRectangleArea([2, 1, 5, 6, 2, 3]) == 10
    for _ in range(300):
        h = [ri(0, 8) for _ in range(ri(1, 12))]
        exp = max(min(h[i:j]) * (j - i) for i in range(len(h)) for j in range(i + 1, len(h) + 1))
        assert S(84).largestRectangleArea(h) == exp


# ---------- 堆 ----------
@t(215)
def _():
    for _ in range(300):
        nums = [ri(-5, 5) for _ in range(ri(1, 14))]
        k = ri(1, len(nums))
        exp = sorted(nums, reverse=True)[k - 1]
        assert S(215).findKthLargest(nums[:], k) == exp
        assert S(215).findKthLargestHeap(nums[:], k) == exp
    big = [7] * 20000
    assert S(215).findKthLargest(big, 5000) == 7


@t(347)
def _():
    assert sorted(S(347).topKFrequent([1, 1, 1, 2, 2, 3], 2)) == [1, 2]
    for _ in range(300):
        nums = [ri(0, 6) for _ in range(ri(1, 20))]
        cnt = collections.Counter(nums)
        k = ri(1, len(cnt))
        got = S(347).topKFrequent(nums, k)
        assert len(got) == k == len(set(got))
        rest = [c for x, c in cnt.items() if x not in got]
        assert not rest or min(cnt[x] for x in got) >= max(rest)


@t(295)
def _():
    for _ in range(50):
        M = env(295)["MedianFinder"]()
        xs = []
        for _ in range(30):
            v = ri(-20, 20); M.addNum(v); xs.append(v)
            c = sorted(xs); n = len(c)
            exp = c[n // 2] if n % 2 else (c[n // 2 - 1] + c[n // 2]) / 2
            assert M.findMedian() == exp


# ---------- 贪心 ----------
@t(121)
def _():
    for _ in range(300):
        p = [ri(0, 20) for _ in range(ri(1, 12))]
        exp = max([0] + [p[j] - p[i] for i in range(len(p)) for j in range(i + 1, len(p))])
        assert S(121).maxProfit(p) == exp


@t(55)
def _():
    for _ in range(300):
        nums = [ri(0, 3) for _ in range(ri(1, 12))]
        ok = [False] * len(nums); ok[0] = True
        for i in range(len(nums)):
            if ok[i]:
                for j in range(i + 1, min(len(nums), i + nums[i] + 1)):
                    ok[j] = True
        assert S(55).canJump(nums) == ok[-1]


@t(45)
def _():
    for _ in range(300):
        nums = [ri(1, 4) for _ in range(ri(1, 14))]
        dist = [0] + [10 ** 9] * (len(nums) - 1)
        for i in range(len(nums)):
            for j in range(i + 1, min(len(nums), i + nums[i] + 1)):
                dist[j] = min(dist[j], dist[i] + 1)
        assert S(45).jump(nums) == dist[-1]


@t(763)
def _():
    assert S(763).partitionLabels("ababcbacadefegdehijhklij") == [9, 7, 8]
    assert S(763).partitionLabels("eccbbbbdec") == [10]
    for _ in range(200):
        s = "".join(R.choice("abcdef") for _ in range(ri(1, 14)))
        best = None
        for mask in range(1 << (len(s) - 1)):
            parts, cur = [], s[0]
            for i in range(1, len(s)):
                if mask >> (i - 1) & 1:
                    parts.append(cur); cur = s[i]
                else:
                    cur += s[i]
            parts.append(cur)
            if all(not set(parts[i]) & set(parts[j]) for i in range(len(parts)) for j in range(i + 1, len(parts))):
                if best is None or len(parts) > len(best):
                    best = parts
        assert S(763).partitionLabels(s) == [len(p) for p in best]


# ---------- 动态规划 ----------
@t(70)
def _():
    a, b = 1, 1
    for n in range(1, 30):
        assert S(70).climbStairs(n) == b
        a, b = b, a + b


@t(118)
def _():
    assert S(118).generate(5) == [[1], [1, 1], [1, 2, 1], [1, 3, 3, 1], [1, 4, 6, 4, 1]]
    assert S(118).generate(1) == [[1]]


@t(198)
def _():
    for _ in range(300):
        nums = [ri(0, 20) for _ in range(ri(1, 10))]
        n = len(nums)
        exp = max(sum(nums[i] for i in range(n) if m >> i & 1)
                  for m in range(1 << n) if not m & (m >> 1))
        assert S(198).rob(nums) == exp


@t(279)
def _():
    dist = {0: 0}
    q = collections.deque([0])
    while q:
        u = q.popleft()
        j = 1
        while u + j * j <= 300:
            if u + j * j not in dist:
                dist[u + j * j] = dist[u] + 1; q.append(u + j * j)
            j += 1
    for n in range(1, 301):
        assert S(279).numSquares(n) == dist[n]


@t(322)
def _():
    assert S(322).coinChange([1, 2, 5], 11) == 3 and S(322).coinChange([2], 3) == -1 and S(322).coinChange([1], 0) == 0
    for _ in range(200):
        coins = R.sample(range(1, 12), ri(1, 3))
        amt = ri(0, 40)
        dist = {0: 0}; q = collections.deque([0])
        while q:
            u = q.popleft()
            for c in coins:
                if u + c <= amt and u + c not in dist:
                    dist[u + c] = dist[u] + 1; q.append(u + c)
        assert S(322).coinChange(coins, amt) == dist.get(amt, -1)


@t(139)
def _():
    assert S(139).wordBreak("leetcode", ["leet", "code"])
    assert not S(139).wordBreak("catsandog", ["cats", "dog", "sand", "and", "cat"])
    for _ in range(300):
        words = list({"".join(R.choice("ab") for _ in range(ri(1, 3))) for _ in range(ri(1, 4))})
        s = "".join(R.choice("ab") for _ in range(ri(1, 10)))
        @functools.lru_cache(None)
        def f(i):
            return i == len(s) or any(s.startswith(w, i) and f(i + len(w)) for w in words)
        assert S(139).wordBreak(s, words) == f(0)


@t(300)
def _():
    for _ in range(300):
        nums = [ri(-5, 5) for _ in range(ri(1, 10))]
        exp = max(len(c) for k in range(1, len(nums) + 1) for c in itertools.combinations(nums, k)
                  if all(a < b for a, b in zip(c, c[1:])))
        assert S(300).lengthOfLIS(nums) == exp == S(300).lengthOfLIS_dp(nums)


@t(152)
def _():
    for _ in range(300):
        nums = [ri(-4, 4) for _ in range(ri(1, 10))]
        exp = max(math.prod(nums[i:j]) for i in range(len(nums)) for j in range(i + 1, len(nums) + 1))
        assert S(152).maxProduct(nums) == exp


@t(416)
def _():
    for _ in range(300):
        nums = [ri(1, 12) for _ in range(ri(1, 10))]
        tot = sum(nums)
        exp = tot % 2 == 0 and any(sum(c) == tot // 2 for k in range(len(nums) + 1) for c in itertools.combinations(nums, k))
        assert S(416).canPartition(nums) == exp


@t(32)
def _():
    def valid(s):
        b = 0
        for ch in s:
            b += 1 if ch == "(" else -1
            if b < 0:
                return False
        return b == 0
    for _ in range(300):
        s = "".join(R.choice("()") for _ in range(ri(0, 14)))
        exp = max([j - i for i in range(len(s)) for j in range(i + 2, len(s) + 1, 2) if valid(s[i:j])] or [0])
        assert S(32).longestValidParentheses(s) == exp


# ---------- 多维 DP ----------
@t(62)
def _():
    for m in range(1, 9):
        for n in range(1, 9):
            assert S(62).uniquePaths(m, n) == math.comb(m + n - 2, m - 1)


@t(64)
def _():
    for _ in range(200):
        m, n = ri(1, 5), ri(1, 5)
        g = [[ri(0, 9) for _ in range(n)] for _ in range(m)]
        @functools.lru_cache(None)
        def f(i, j):
            if i == m - 1 and j == n - 1:
                return g[i][j]
            opts = []
            if i + 1 < m:
                opts.append(f(i + 1, j))
            if j + 1 < n:
                opts.append(f(i, j + 1))
            return g[i][j] + min(opts)
        assert S(64).minPathSum(g) == f(0, 0)


@t(5)
def _():
    for _ in range(300):
        s = "".join(R.choice("ab") for _ in range(ri(1, 12)))
        got = S(5).longestPalindrome(s)
        best = max(j - i for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s[i:j] == s[i:j][::-1])
        assert got == got[::-1] and got in s and len(got) == best


@t(1143)
def _():
    for _ in range(300):
        a = "".join(R.choice("abc") for _ in range(ri(1, 8)))
        b = "".join(R.choice("abc") for _ in range(ri(1, 8)))
        @functools.lru_cache(None)
        def f(i, j):
            if i == len(a) or j == len(b):
                return 0
            return 1 + f(i + 1, j + 1) if a[i] == b[j] else max(f(i + 1, j), f(i, j + 1))
        assert S(1143).longestCommonSubsequence(a, b) == f(0, 0)


@t(72)
def _():
    assert S(72).minDistance("horse", "ros") == 3 and S(72).minDistance("intention", "execution") == 5
    for _ in range(300):
        a = "".join(R.choice("abc") for _ in range(ri(0, 7)))
        b = "".join(R.choice("abc") for _ in range(ri(0, 7)))
        dist = {a: 0}; q = collections.deque([a])
        while b not in dist:
            u = q.popleft()
            nb = set()
            for i in range(len(u) + 1):
                for ch in "abc":
                    nb.add(u[:i] + ch + u[i:])
                    if i < len(u):
                        nb.add(u[:i] + ch + u[i + 1:])
                if i < len(u):
                    nb.add(u[:i] + u[i + 1:])
            for v in nb:
                if v not in dist and len(v) <= 8:
                    dist[v] = dist[u] + 1; q.append(v)
        assert S(72).minDistance(a, b) == dist[b]


# ---------- 技巧 ----------
@t(136)
def _():
    for _ in range(100):
        xs = R.sample(range(-50, 50), ri(1, 8))
        single = xs[0]
        nums = xs[1:] * 2 + [single]
        R.shuffle(nums)
        assert S(136).singleNumber(nums) == single


@t(169)
def _():
    for _ in range(200):
        n = ri(1, 15)
        maj = ri(0, 5)
        nums = [maj] * (n // 2 + 1) + [ri(0, 5) for _ in range(n - n // 2 - 1)]
        R.shuffle(nums)
        exp = collections.Counter(nums).most_common(1)[0][0]
        assert S(169).majorityElement(nums) == exp


@t(75)
def _():
    for _ in range(200):
        nums = [ri(0, 2) for _ in range(ri(0, 15))]
        exp = sorted(nums)
        S(75).sortColors(nums)
        assert nums == exp


@t(31)
def _():
    for _ in range(200):
        nums = [ri(1, 4) for _ in range(ri(1, 6))]
        perms = sorted(set(itertools.permutations(nums)))
        i = perms.index(tuple(nums))
        exp = list(perms[(i + 1) % len(perms)])
        S(31).nextPermutation(nums)
        assert nums == exp


@t(287)
def _():
    for _ in range(300):
        n = ri(1, 10)
        dup = ri(1, n)
        others = [x for x in range(1, n + 1) if x != dup]
        removed = set(R.sample(others, ri(0, len(others))))
        nums = [x for x in range(1, n + 1) if x not in removed] + [dup] * len(removed) + [dup]
        assert len(nums) == n + 1
        R.shuffle(nums)
        assert S(287).findDuplicate(nums) == dup


# ---------- 补充 ----------
@t(912)
def _():
    s = S(912)
    for _ in range(300):
        nums = [ri(-20, 20) for _ in range(ri(0, 30))]
        exp = sorted(nums)
        assert s.sortArray(nums[:]) == exp
        assert s.merge_sort(nums[:]) == exp
        assert s.heap_sort(nums[:]) == exp
    assert s.sortArray([3] * 50000) == [3] * 50000
    assert s.sortArray(list(range(50000))) == list(range(50000))


@t(88)
def _():
    for _ in range(200):
        a = sorted(ri(0, 9) for _ in range(ri(0, 6)))
        b = sorted(ri(0, 9) for _ in range(ri(0, 6)))
        nums1 = a + [0] * len(b)
        S(88).merge(nums1, len(a), b, len(b))
        assert nums1 == sorted(a + b)


@t(92)
def _():
    for _ in range(200):
        xs = list(range(ri(1, 10)))
        l = ri(1, len(xs)); r = ri(l, len(xs))
        exp = xs[:l - 1] + xs[l - 1:r][::-1] + xs[r:]
        assert arr(S(92).reverseBetween(mk(xs), l, r)) == exp


@t(143)
def _():
    for _ in range(100):
        xs = list(range(ri(1, 10)))
        exp, i, j = [], 0, len(xs) - 1
        while i <= j:
            exp.append(xs[i])
            if i != j:
                exp.append(xs[j])
            i, j = i + 1, j - 1
        h = mk(xs)
        S(143).reorderList(h)
        assert arr(h) == exp


@t(82)
def _():
    for _ in range(200):
        xs = sorted(ri(0, 6) for _ in range(ri(0, 10)))
        c = collections.Counter(xs)
        assert arr(S(82).deleteDuplicates(mk(xs))) == [x for x in xs if c[x] == 1]


@t(103)
def _():
    assert S(103).zigzagLevelOrder(tree([3, 9, 20, None, None, 15, 7])) == [[3], [20, 9], [15, 7]]
    for _ in range(100):
        r = rand_tree(ri(0, 12))
        lv = S(102).levelOrder(r)
        assert S(103).zigzagLevelOrder(r) == [x[::-1] if i % 2 else x for i, x in enumerate(lv)]


@t(415)
def _():
    for _ in range(300):
        a, b = ri(0, 10 ** ri(1, 12)), ri(0, 10 ** ri(1, 12))
        assert S(415).addStrings(str(a), str(b)) == str(a + b)


@t(69)
def _():
    for x in list(range(0, 2000)) + [2 ** 31 - 1]:
        assert S(69).mySqrt(x) == math.isqrt(x)


@t(232)
def _():
    for _ in range(50):
        Q = env(232)["MyQueue"]()
        ref = collections.deque()
        for _ in range(60):
            op = ri(0, 3)
            if op == 0 or not ref:
                v = ri(0, 9); Q.push(v); ref.append(v)
            elif op == 1:
                assert Q.pop() == ref.popleft()
            elif op == 2:
                assert Q.peek() == ref[0]
            assert Q.empty() == (not ref)


@t(93)
def _():
    assert sorted(S(93).restoreIpAddresses("25525511135")) == ["255.255.11.135", "255.255.111.35"]
    assert S(93).restoreIpAddresses("0000") == ["0.0.0.0"]
    for _ in range(200):
        s = "".join(R.choice("0125") for _ in range(ri(1, 12)))
        exp = set()
        for cuts in itertools.combinations(range(1, len(s)), 3):
            parts = [s[i:j] for i, j in zip((0,) + cuts, cuts + (len(s),))]
            if all(p and (p == "0" or p[0] != "0") and int(p) <= 255 for p in parts):
                exp.add(".".join(parts))
        assert sorted(S(93).restoreIpAddresses(s)) == sorted(exp)


@t(718)
def _():
    for _ in range(300):
        a = [ri(0, 3) for _ in range(ri(1, 8))]
        b = [ri(0, 3) for _ in range(ri(1, 8))]
        exp = max([j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1)
                   if any(b[k:k + j - i] == a[i:j] for k in range(len(b)))] or [0])
        assert S(718).findLength(a, b) == exp


@t(470)
def _():
    s = S(470)
    cnt = collections.Counter(s.rand10() for _ in range(100000))
    assert set(cnt) == set(range(1, 11)) and all(abs(c / 100000 - 0.1) < 0.006 for c in cnt.values())


missing = set(CODES) - set(TESTS)
extra = set(TESTS) - set(CODES)
for n in sorted(TESTS):
    try:
        TESTS[n]()
        RESULTS[n] = "ok"
    except Exception:
        RESULTS[n] = "FAIL\n" + traceback.format_exc()
bad = {k: v for k, v in RESULTS.items() if v != "ok"}
for k, v in bad.items():
    print(k, v)
print(f"{len(RESULTS) - len(bad)}/{len(RESULTS)} passed; snippets {len(CODES)}; untested {sorted(missing)}; no-code {sorted(extra)}")
