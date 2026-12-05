# @@ 35
class Solution:
    def searchInsert(self, nums: List[int], target: int) -> int:
        lo, hi = 0, len(nums)                  # 左闭右开 [lo, hi)
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        return lo                              # 第一个 >= target 的位置，即 lower_bound

# @@ 74
class Solution:
    def searchMatrix(self, matrix: List[List[int]], target: int) -> bool:
        m, n = len(matrix), len(matrix[0])
        lo, hi = 0, m * n - 1                  # 看成一个长度为 m·n 的有序数组
        while lo <= hi:
            mid = (lo + hi) // 2
            v = matrix[mid // n][mid % n]      # 一维下标换算回二维
            if v == target:
                return True
            if v < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return False

# @@ 34
class Solution:
    def searchRange(self, nums: List[int], target: int) -> List[int]:
        def lower_bound(x):                    # 第一个 >= x 的下标
            lo, hi = 0, len(nums)
            while lo < hi:
                mid = (lo + hi) // 2
                if nums[mid] < x:
                    lo = mid + 1
                else:
                    hi = mid
            return lo

        start = lower_bound(target)
        if start == len(nums) or nums[start] != target:
            return [-1, -1]
        return [start, lower_bound(target + 1) - 1]    # 最后一个 = 第一个 >= target+1 的前一位

# @@ 33
class Solution:
    def search(self, nums: List[int], target: int) -> int:
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] == target:
                return mid
            if nums[lo] <= nums[mid]:          # 左半段 [lo, mid] 有序
                if nums[lo] <= target < nums[mid]:
                    hi = mid - 1
                else:
                    lo = mid + 1
            else:                              # 右半段 [mid, hi] 有序
                if nums[mid] < target <= nums[hi]:
                    lo = mid + 1
                else:
                    hi = mid - 1
        return -1

# @@ 153
class Solution:
    def findMin(self, nums: List[int]) -> int:
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] > nums[hi]:           # 最小值一定在 mid 右边
                lo = mid + 1
            else:                              # mid 可能就是最小值，不能跳过
                hi = mid
        return nums[lo]

# @@ 4
class Solution:
    def findMedianSortedArrays(self, nums1: List[int], nums2: List[int]) -> float:
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1        # 在短的数组上二分
        m, n = len(nums1), len(nums2)
        half = (m + n + 1) // 2                # 左半部分的元素个数
        lo, hi = 0, m
        while lo <= hi:
            i = (lo + hi) // 2                 # nums1 取前 i 个
            j = half - i                       # nums2 取前 j 个
            l1 = nums1[i - 1] if i > 0 else float("-inf")
            r1 = nums1[i] if i < m else float("inf")
            l2 = nums2[j - 1] if j > 0 else float("-inf")
            r2 = nums2[j] if j < n else float("inf")
            if l1 <= r2 and l2 <= r1:          # 合法划分：左边全部 <= 右边
                if (m + n) % 2:
                    return float(max(l1, l2))
                return (max(l1, l2) + min(r1, r2)) / 2
            if l1 > r2:
                hi = i - 1                     # nums1 取多了
            else:
                lo = i + 1
