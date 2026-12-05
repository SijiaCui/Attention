# @@ 560
from collections import defaultdict


class Solution:
    def subarraySum(self, nums: List[int], k: int) -> int:
        cnt = defaultdict(int)
        cnt[0] = 1                             # 空前缀：前缀和为 0 出现一次
        pre = ans = 0
        for x in nums:
            pre += x
            ans += cnt[pre - k]                # 以当前位置结尾、和为 k 的子数组个数
            cnt[pre] += 1
        return ans

# @@ 239
from collections import deque


class Solution:
    def maxSlidingWindow(self, nums: List[int], k: int) -> List[int]:
        q = deque()                            # 存下标，对应的值从队首到队尾单调递减
        res = []
        for i, x in enumerate(nums):
            while q and nums[q[-1]] <= x:
                q.pop()                        # 比 x 小的元素以后不可能再当最大值
            q.append(i)
            if q[0] <= i - k:
                q.popleft()                    # 队首已经滑出窗口
            if i >= k - 1:
                res.append(nums[q[0]])
        return res

# @@ 76
from collections import Counter


class Solution:
    def minWindow(self, s: str, t: str) -> str:
        need = Counter(t)                      # 还欠的字符数，可以为负（多出来的）
        missing = len(t)                       # 还差多少个字符没覆盖
        left = start = 0
        best = float("inf")
        for right, ch in enumerate(s):
            if need[ch] > 0:
                missing -= 1
            need[ch] -= 1
            while missing == 0:                # 已经覆盖：尽量收缩左边界
                if right - left + 1 < best:
                    best, start = right - left + 1, left
                need[s[left]] += 1
                if need[s[left]] > 0:
                    missing += 1
                left += 1
        return "" if best == float("inf") else s[start:start + best]
