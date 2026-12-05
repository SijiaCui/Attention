# @@ 1
class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        seen = {}                              # 值 -> 下标
        for i, x in enumerate(nums):
            if target - x in seen:             # 先查再存，避免同一个元素用两次
                return [seen[target - x], i]
            seen[x] = i
        return []

# @@ 49
from collections import defaultdict


class Solution:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        groups = defaultdict(list)
        for s in strs:
            groups["".join(sorted(s))].append(s)   # 排序后的字符串作为 key
        return list(groups.values())

# @@ 128
class Solution:
    def longestConsecutive(self, nums: List[int]) -> int:
        st = set(nums)
        best = 0
        for x in st:                           # 遍历集合而不是原数组，重复元素不会重复计算
            if x - 1 in st:
                continue                       # 只从连续序列的起点开始数
            y = x
            while y + 1 in st:
                y += 1
            best = max(best, y - x + 1)
        return best
