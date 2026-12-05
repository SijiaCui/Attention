# @@ 283
class Solution:
    def moveZeroes(self, nums: List[int]) -> None:
        slow = 0                               # [0, slow) 是已经排好的非零元素
        for fast in range(len(nums)):
            if nums[fast] != 0:
                nums[slow], nums[fast] = nums[fast], nums[slow]
                slow += 1

# @@ 11
class Solution:
    def maxArea(self, height: List[int]) -> int:
        l, r, best = 0, len(height) - 1, 0
        while l < r:
            best = max(best, (r - l) * min(height[l], height[r]))
            if height[l] < height[r]:          # 移动短板；移动长板面积只会变小
                l += 1
            else:
                r -= 1
        return best

# @@ 15
class Solution:
    def threeSum(self, nums: List[int]) -> List[List[int]]:
        nums.sort()
        n, res = len(nums), []
        for i in range(n - 2):
            if nums[i] > 0:
                break                          # 最小的数都大于 0，和不可能为 0
            if i > 0 and nums[i] == nums[i - 1]:
                continue                       # 第一个数去重
            l, r = i + 1, n - 1
            while l < r:
                s = nums[i] + nums[l] + nums[r]
                if s < 0:
                    l += 1
                elif s > 0:
                    r -= 1
                else:
                    res.append([nums[i], nums[l], nums[r]])
                    l += 1
                    r -= 1
                    while l < r and nums[l] == nums[l - 1]:
                        l += 1                 # 第二个数去重
                    while l < r and nums[r] == nums[r + 1]:
                        r -= 1                 # 第三个数去重
        return res

# @@ 42
class Solution:
    def trap(self, height: List[int]) -> int:
        l, r = 0, len(height) - 1
        lmax = rmax = ans = 0
        while l < r:
            lmax = max(lmax, height[l])
            rmax = max(rmax, height[r])
            if lmax < rmax:                    # 左边的最高柱更矮，它决定 l 处的水位
                ans += lmax - height[l]
                l += 1
            else:
                ans += rmax - height[r]
                r -= 1
        return ans
