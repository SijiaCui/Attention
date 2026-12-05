# @@ 46
class Solution:
    def permute(self, nums: List[int]) -> List[List[int]]:
        res, path = [], []
        used = [False] * len(nums)

        def dfs():
            if len(path) == len(nums):
                res.append(path[:])            # 存一份拷贝，path 之后还会变
                return
            for i, x in enumerate(nums):
                if used[i]:
                    continue
                used[i] = True                 # 做选择
                path.append(x)
                dfs()
                path.pop()                     # 撤销选择
                used[i] = False

        dfs()
        return res

# @@ 78
class Solution:
    def subsets(self, nums: List[int]) -> List[List[int]]:
        res, path = [], []

        def dfs(start):
            res.append(path[:])                # 递归树上的每个节点都是一个子集
            for i in range(start, len(nums)):
                path.append(nums[i])
                dfs(i + 1)                     # 只往后选，避免 [1,2] 和 [2,1] 重复
                path.pop()

        dfs(0)
        return res

# @@ 17
class Solution:
    def letterCombinations(self, digits: str) -> List[str]:
        if not digits:
            return []
        phone = {"2": "abc", "3": "def", "4": "ghi", "5": "jkl",
                 "6": "mno", "7": "pqrs", "8": "tuv", "9": "wxyz"}
        res, path = [], []

        def dfs(i):
            if i == len(digits):
                res.append("".join(path))
                return
            for ch in phone[digits[i]]:
                path.append(ch)
                dfs(i + 1)
                path.pop()

        dfs(0)
        return res

# @@ 39
class Solution:
    def combinationSum(self, candidates: List[int], target: int) -> List[List[int]]:
        candidates.sort()
        res, path = [], []

        def dfs(start, remain):
            if remain == 0:
                res.append(path[:])
                return
            for i in range(start, len(candidates)):
                if candidates[i] > remain:
                    break                      # 已排序，后面的更大，直接剪枝
                path.append(candidates[i])
                dfs(i, remain - candidates[i]) # 传 i 而不是 i+1：同一个数可以重复选
                path.pop()

        dfs(0, target)
        return res

# @@ 22
class Solution:
    def generateParenthesis(self, n: int) -> List[str]:
        res, path = [], []

        def dfs(open_, close):
            if len(path) == 2 * n:
                res.append("".join(path))
                return
            if open_ < n:                      # 左括号还没用完就可以放
                path.append("(")
                dfs(open_ + 1, close)
                path.pop()
            if close < open_:                  # 右括号的数量不能超过左括号
                path.append(")")
                dfs(open_, close + 1)
                path.pop()

        dfs(0, 0)
        return res

# @@ 79
class Solution:
    def exist(self, board: List[List[str]], word: str) -> bool:
        m, n = len(board), len(board[0])

        def dfs(i, j, k):                      # 从 (i, j) 出发能否匹配 word[k:]
            if board[i][j] != word[k]:
                return False
            if k == len(word) - 1:
                return True
            board[i][j] = "#"                  # 原地标记已访问，省掉 visited 数组
            for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= x < m and 0 <= y < n and dfs(x, y, k + 1):
                    board[i][j] = word[k]
                    return True
            board[i][j] = word[k]              # 回溯：恢复现场
            return False

        return any(dfs(i, j, 0) for i in range(m) for j in range(n))

# @@ 131
class Solution:
    def partition(self, s: str) -> List[List[str]]:
        n = len(s)
        # pal[i][j]：s[i..j] 是否回文。先用 DP 预处理，回溯时 O(1) 判断
        pal = [[True] * n for _ in range(n)]
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, n):
                pal[i][j] = s[i] == s[j] and pal[i + 1][j - 1]
        res, path = [], []

        def dfs(i):
            if i == n:
                res.append(path[:])
                return
            for j in range(i, n):              # 枚举第一刀切在哪里
                if pal[i][j]:
                    path.append(s[i:j + 1])
                    dfs(j + 1)
                    path.pop()

        dfs(0)
        return res

# @@ 51
class Solution:
    def solveNQueens(self, n: int) -> List[List[str]]:
        res, queens = [], []                   # queens[r] 是第 r 行皇后所在的列
        cols, diag1, diag2 = set(), set(), set()

        def dfs(r):
            if r == n:
                res.append(["." * c + "Q" + "." * (n - c - 1) for c in queens])
                return
            for c in range(n):
                # 同一条主对角线 r-c 相同，同一条副对角线 r+c 相同
                if c in cols or r - c in diag1 or r + c in diag2:
                    continue
                cols.add(c); diag1.add(r - c); diag2.add(r + c)
                queens.append(c)
                dfs(r + 1)
                queens.pop()
                cols.remove(c); diag1.remove(r - c); diag2.remove(r + c)

        dfs(0)
        return res
