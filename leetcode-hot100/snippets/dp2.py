# @@ 62
class Solution:
    def uniquePaths(self, m: int, n: int) -> int:
        dp = [1] * n                           # 滚动数组：dp[j] = 上方 + 左方
        for _ in range(1, m):
            for j in range(1, n):
                dp[j] += dp[j - 1]
        return dp[-1]

# @@ 64
class Solution:
    def minPathSum(self, grid: List[List[int]]) -> int:
        m, n = len(grid), len(grid[0])
        dp = [float("inf")] * n
        dp[0] = 0
        for i in range(m):
            dp[0] += grid[i][0]                # 第一列只能从上面下来
            for j in range(1, n):
                dp[j] = min(dp[j], dp[j - 1]) + grid[i][j]     # 从上方或左方过来
        return dp[-1]

# @@ 5
class Solution:
    def longestPalindrome(self, s: str) -> str:
        def expand(l, r):                      # 从中心向两边扩展，返回回文的左右端点
            while l >= 0 and r < len(s) and s[l] == s[r]:
                l, r = l - 1, r + 1
            return l + 1, r - 1

        start, end = 0, 0
        for i in range(len(s)):
            for l, r in (expand(i, i), expand(i, i + 1)):   # 奇数长度、偶数长度两种中心
                if r - l > end - start:
                    start, end = l, r
        return s[start:end + 1]

# @@ 1143
class Solution:
    def longestCommonSubsequence(self, text1: str, text2: str) -> int:
        m, n = len(text1), len(text2)
        # dp[i][j]：text1[:i] 与 text2[:j] 的最长公共子序列长度
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if text1[i - 1] == text2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n]

# @@ 72
class Solution:
    def minDistance(self, word1: str, word2: str) -> int:
        m, n = len(word1), len(word2)
        # dp[i][j]：把 word1[:i] 变成 word2[:j] 的最少操作数
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i                       # 全部删除
        for j in range(n + 1):
            dp[0][j] = j                       # 全部插入
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if word1[i - 1] == word2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:                          # 删除、插入、替换，取最小
                    dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
        return dp[m][n]
