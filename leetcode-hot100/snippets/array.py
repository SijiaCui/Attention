# @@ 53
class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        cur = best = nums[0]
        for x in nums[1:]:
            cur = max(x, cur + x)              # 以 x 结尾：接在前面后面，或者从 x 重新开始
            best = max(best, cur)
        return best

# @@ 56
class Solution:
    def merge(self, intervals: List[List[int]]) -> List[List[int]]:
        intervals.sort(key=lambda x: x[0])     # 按左端点排序
        res = []
        for s, e in intervals:
            if res and s <= res[-1][1]:        # 和上一个区间重叠，合并
                res[-1][1] = max(res[-1][1], e)
            else:
                res.append([s, e])
        return res

# @@ 189
class Solution:
    def rotate(self, nums: List[int], k: int) -> None:
        n = len(nums)
        k %= n                                 # k 可能大于 n

        def reverse(i, j):
            while i < j:
                nums[i], nums[j] = nums[j], nums[i]
                i, j = i + 1, j - 1

        reverse(0, n - 1)                      # 整体翻转
        reverse(0, k - 1)                      # 再分别翻转前 k 个和后 n-k 个
        reverse(k, n - 1)

# @@ 238
class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        n = len(nums)
        ans = [1] * n
        for i in range(1, n):                  # ans[i] 先存左边所有数的乘积
            ans[i] = ans[i - 1] * nums[i - 1]
        right = 1
        for i in range(n - 1, -1, -1):         # 再乘上右边所有数的乘积
            ans[i] *= right
            right *= nums[i]
        return ans

# @@ 41
class Solution:
    def firstMissingPositive(self, nums: List[int]) -> int:
        n = len(nums)
        for i in range(n):
            # 原地哈希：把值 v 换到下标 v-1；目标位置已经是 v 时停下，防止死循环
            while 1 <= nums[i] <= n and nums[nums[i] - 1] != nums[i]:
                j = nums[i] - 1
                nums[i], nums[j] = nums[j], nums[i]
        for i in range(n):
            if nums[i] != i + 1:
                return i + 1
        return n + 1
