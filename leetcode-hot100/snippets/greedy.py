# @@ 121
class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        low, best = float("inf"), 0
        for p in prices:
            low = min(low, p)                  # 到今天为止的最低买入价
            best = max(best, p - low)          # 今天卖出能赚多少
        return best

# @@ 55
class Solution:
    def canJump(self, nums: List[int]) -> bool:
        reach = 0                              # 目前能到达的最远下标
        for i, x in enumerate(nums):
            if i > reach:
                return False                   # 连位置 i 都到不了
            reach = max(reach, i + x)
        return True

# @@ 45
class Solution:
    def jump(self, nums: List[int]) -> int:
        steps = end = reach = 0                # end：已跳 steps 步时能到的最远边界
        for i in range(len(nums) - 1):         # 不看最后一个位置，到了就不用再跳
            reach = max(reach, i + nums[i])
            if i == end:                       # 走到边界，必须再跳一步
                steps += 1
                end = reach
        return steps

# @@ 763
class Solution:
    def partitionLabels(self, s: str) -> List[int]:
        last = {ch: i for i, ch in enumerate(s)}   # 每个字母最后一次出现的位置
        res = []
        start = end = 0
        for i, ch in enumerate(s):
            end = max(end, last[ch])           # 当前片段至少要延伸到这里
            if i == end:                       # 片段里的字母都不会在后面出现了
                res.append(end - start + 1)
                start = i + 1
        return res
