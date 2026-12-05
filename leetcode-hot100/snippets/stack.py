# @@ 20
class Solution:
    def isValid(self, s: str) -> bool:
        pairs = {")": "(", "]": "[", "}": "{"}
        stack = []
        for ch in s:
            if ch in pairs:
                if not stack or stack.pop() != pairs[ch]:
                    return False
            else:
                stack.append(ch)
        return not stack                       # 最后栈必须为空

# @@ 155
class MinStack:
    def __init__(self):
        self.stack = []                        # 每个元素存 (值, 当时栈里的最小值)

    def push(self, val: int) -> None:
        cur_min = min(val, self.stack[-1][1]) if self.stack else val
        self.stack.append((val, cur_min))

    def pop(self) -> None:
        self.stack.pop()

    def top(self) -> int:
        return self.stack[-1][0]

    def getMin(self) -> int:
        return self.stack[-1][1]

# @@ 394
class Solution:
    def decodeString(self, s: str) -> str:
        stack = []                             # 存 (遇到 [ 之前的字符串, 重复次数)
        cur, num = "", 0
        for ch in s:
            if ch.isdigit():
                num = num * 10 + int(ch)       # 次数可能是多位数
            elif ch == "[":
                stack.append((cur, num))
                cur, num = "", 0
            elif ch == "]":
                prev, k = stack.pop()
                cur = prev + cur * k
            else:
                cur += ch
        return cur

# @@ 739
class Solution:
    def dailyTemperatures(self, temperatures: List[int]) -> List[int]:
        ans = [0] * len(temperatures)
        stack = []                             # 单调递减栈，存还没等到更高温度的下标
        for i, t in enumerate(temperatures):
            while stack and temperatures[stack[-1]] < t:
                j = stack.pop()                # 第 j 天终于等到了更高温度
                ans[j] = i - j
            stack.append(i)
        return ans

# @@ 84
class Solution:
    def largestRectangleArea(self, heights: List[int]) -> int:
        stack = [-1]                           # 单调递增栈，-1 是左边界哨兵
        best = 0
        for i, h in enumerate(heights + [0]):  # 末尾补 0，把栈里剩下的柱子全部结算
            while stack[-1] != -1 and heights[stack[-1]] >= h:
                height = heights[stack.pop()]
                width = i - stack[-1] - 1      # 左边界是新的栈顶，右边界是 i
                best = max(best, height * width)
            stack.append(i)
        return best
