# @@ 70
class Solution:
    def climbStairs(self, n: int) -> int:
        a, b = 1, 1                            # f(0) = f(1) = 1
        for _ in range(n - 1):
            a, b = b, a + b                    # f(i) = f(i-1) + f(i-2)
        return b

# @@ 118
class Solution:
    def generate(self, numRows: int) -> List[List[int]]:
        res = [[1]]
        for _ in range(numRows - 1):
            prev = res[-1]                     # 每个数等于上一行左上方与右上方之和
            res.append([1] + [prev[j] + prev[j + 1] for j in range(len(prev) - 1)] + [1])
        return res

# @@ 198
class Solution:
    def rob(self, nums: List[int]) -> int:
        prev, cur = 0, 0                       # dp[i-2]、dp[i-1]
        for x in nums:
            prev, cur = cur, max(cur, prev + x)    # 不偷 i，或者偷 i 再加上 dp[i-2]
        return cur

# @@ 279
class Solution:
    def numSquares(self, n: int) -> int:
        squares = [j * j for j in range(1, int(n ** 0.5) + 1)]
        dp = [0] + [n] * n                     # dp[i]：和为 i 的最少完全平方数个数
        for i in range(1, n + 1):
            for s in squares:                  # 完全背包：每个平方数可以用多次
                if s > i:
                    break
                if dp[i - s] + 1 < dp[i]:
                    dp[i] = dp[i - s] + 1
        return dp[n]

# @@ 322
class Solution:
    def coinChange(self, coins: List[int], amount: int) -> int:
        INF = amount + 1
        dp = [0] + [INF] * amount              # dp[i]：凑出金额 i 的最少硬币数
        for i in range(1, amount + 1):
            for c in coins:                    # 完全背包：每种硬币可以用无限次
                if c <= i and dp[i - c] + 1 < dp[i]:
                    dp[i] = dp[i - c] + 1
        return dp[amount] if dp[amount] != INF else -1

# @@ 139
class Solution:
    def wordBreak(self, s: str, wordDict: List[str]) -> bool:
        words = set(wordDict)
        max_len = max(map(len, words))
        dp = [True] + [False] * len(s)         # dp[i]：s[:i] 能否被拆分
        for i in range(1, len(s) + 1):
            for j in range(max(0, i - max_len), i):    # 最后一个词不会比最长单词更长
                if dp[j] and s[j:i] in words:
                    dp[i] = True
                    break
        return dp[len(s)]

# @@ 300
import bisect


class Solution:
    def lengthOfLIS(self, nums: List[int]) -> int:
        tails = []                             # tails[k]：长度为 k+1 的递增子序列的最小结尾
        for x in nums:
            i = bisect.bisect_left(tails, x)   # 严格递增用 bisect_left
            if i == len(tails):
                tails.append(x)
            else:
                tails[i] = x                   # 结尾越小，后面越容易接
        return len(tails)

    def lengthOfLIS_dp(self, nums: List[int]) -> int:      # O(n²) 的基础 DP
        dp = [1] * len(nums)                   # dp[i]：以 nums[i] 结尾的 LIS 长度
        for i in range(len(nums)):
            for j in range(i):
                if nums[j] < nums[i]:
                    dp[i] = max(dp[i], dp[j] + 1)
        return max(dp)

# @@ 152
class Solution:
    def maxProduct(self, nums: List[int]) -> int:
        hi = lo = best = nums[0]               # 以当前位置结尾的最大、最小乘积
        for x in nums[1:]:
            if x < 0:
                hi, lo = lo, hi                # 乘负数，最大和最小互换
            hi = max(x, hi * x)
            lo = min(x, lo * x)
            best = max(best, hi)
        return best

# @@ 416
class Solution:
    def canPartition(self, nums: List[int]) -> bool:
        total = sum(nums)
        if total % 2:
            return False
        target = total // 2
        dp = [True] + [False] * target         # dp[j]：能否选出和恰好为 j 的子集
        for x in nums:
            for j in range(target, x - 1, -1): # 0-1 背包：倒序遍历，保证每个数只用一次
                dp[j] = dp[j] or dp[j - x]
        return dp[target]

# @@ 32
class Solution:
    def longestValidParentheses(self, s: str) -> int:
        stack = [-1]                           # 栈底始终是「最后一个没匹配上的位置」
        best = 0
        for i, ch in enumerate(s):
            if ch == "(":
                stack.append(i)
            else:
                stack.pop()
                if not stack:
                    stack.append(i)            # 这个 ) 匹配不上，成为新的分界点
                else:
                    best = max(best, i - stack[-1])
        return best
