# @@ 215
import heapq
import random


class Solution:
    def findKthLargest(self, nums: List[int], k: int) -> int:
        target = len(nums) - k                 # 第 k 大 = 升序排列后下标 n-k 的元素

        def quickselect(lo, hi):
            pivot = nums[random.randint(lo, hi)]
            # 三路划分：[lo,lt) < pivot，[lt,gt] == pivot，(gt,hi] > pivot
            lt, i, gt = lo, lo, hi
            while i <= gt:
                if nums[i] < pivot:
                    nums[lt], nums[i] = nums[i], nums[lt]
                    lt, i = lt + 1, i + 1
                elif nums[i] > pivot:
                    nums[gt], nums[i] = nums[i], nums[gt]
                    gt -= 1
                else:
                    i += 1
            if target < lt:
                return quickselect(lo, lt - 1)
            if target > gt:
                return quickselect(gt + 1, hi)
            return pivot

        return quickselect(0, len(nums) - 1)

    def findKthLargestHeap(self, nums: List[int], k: int) -> int:
        heap = nums[:k]                        # 大小为 k 的小顶堆，堆顶就是第 k 大
        heapq.heapify(heap)
        for x in nums[k:]:
            if x > heap[0]:
                heapq.heapreplace(heap, x)
        return heap[0]

# @@ 347
from collections import Counter
import heapq


class Solution:
    def topKFrequent(self, nums: List[int], k: int) -> List[int]:
        cnt = Counter(nums)
        heap = []                              # 小顶堆，只留频率最高的 k 个
        for x, c in cnt.items():
            heapq.heappush(heap, (c, x))
            if len(heap) > k:
                heapq.heappop(heap)            # 弹出当前频率最低的
        return [x for _, x in heap]

# @@ 295
import heapq


class MedianFinder:
    def __init__(self):
        self.small = []                        # 大顶堆（存相反数）：较小的一半
        self.large = []                        # 小顶堆：较大的一半

    def addNum(self, num: int) -> None:
        # 先进 small，再把 small 的最大值挪到 large，保证 small 里都 <= large 里
        heapq.heappush(self.small, -num)
        heapq.heappush(self.large, -heapq.heappop(self.small))
        if len(self.large) > len(self.small):  # 保持 small 的个数 >= large
            heapq.heappush(self.small, -heapq.heappop(self.large))

    def findMedian(self) -> float:
        if len(self.small) > len(self.large):
            return float(-self.small[0])
        return (-self.small[0] + self.large[0]) / 2
