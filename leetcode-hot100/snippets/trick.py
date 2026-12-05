# @@ 136
class Solution:
    def singleNumber(self, nums: List[int]) -> int:
        res = 0
        for x in nums:
            res ^= x                           # a ^ a = 0，a ^ 0 = a：成对的全部抵消
        return res

# @@ 169
class Solution:
    def majorityElement(self, nums: List[int]) -> int:
        cand, count = None, 0                  # Boyer-Moore 投票
        for x in nums:
            if count == 0:
                cand = x
            count += 1 if x == cand else -1    # 不同的数两两抵消，多数元素一定留到最后
        return cand

# @@ 75
class Solution:
    def sortColors(self, nums: List[int]) -> None:
        # 荷兰国旗：[0, p0) 全是 0，[p0, i) 全是 1，(p2, n-1] 全是 2
        p0, i, p2 = 0, 0, len(nums) - 1
        while i <= p2:
            if nums[i] == 0:
                nums[p0], nums[i] = nums[i], nums[p0]
                p0 += 1
                i += 1
            elif nums[i] == 2:
                nums[p2], nums[i] = nums[i], nums[p2]
                p2 -= 1                        # 换过来的数还没检查过，i 不动
            else:
                i += 1

# @@ 31
class Solution:
    def nextPermutation(self, nums: List[int]) -> None:
        n = len(nums)
        i = n - 2
        while i >= 0 and nums[i] >= nums[i + 1]:
            i -= 1                             # 1. 从右往左找第一个「下降」的位置 i
        if i >= 0:
            j = n - 1
            while nums[j] <= nums[i]:
                j -= 1                         # 2. 在右边找比 nums[i] 大的最小的数
            nums[i], nums[j] = nums[j], nums[i]
        l, r = i + 1, n - 1                    # 3. 右边原本是降序，翻转成升序
        while l < r:
            nums[l], nums[r] = nums[r], nums[l]
            l, r = l + 1, r - 1

# @@ 287
class Solution:
    def findDuplicate(self, nums: List[int]) -> int:
        # 把 i -> nums[i] 看成链表的 next，重复的数就是环的入口（同 142 题）
        slow = fast = 0
        while True:
            slow, fast = nums[slow], nums[nums[fast]]
            if slow == fast:
                break
        p = 0
        while p != slow:
            p, slow = nums[p], nums[slow]
        return p
